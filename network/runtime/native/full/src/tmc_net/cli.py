import argparse
import csv
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from .schedule import TaskStore,ProjectLock,tasks,atomic_json,now


def runtime(environment):
    return importlib.import_module('tmc_net.'+environment+'_runtime')


def preflight(root, environment):
    try:
        module=runtime(environment)
        return module.preflight(root)
    except Exception as exc:
        return dict(ready=False,blockers=[f'{type(exc).__name__}: {exc}'])


def summarize(root, manifest):
    fields=['task_id','environment','phase','method','victim_seed','seed','b','epsilon','status','generated','on_time','S','Lcap','native_G','attack_attempts','nonzero_deliveries','F','B','PGD_steps','elapsed_seconds','attempt_path']
    store=TaskStore(root/'runs/pilot/tasks')
    rows=[]
    for t in manifest:
        r=store.complete(t)
        if r:
            row=dict(t,**{k:v for k,v in r.items() if k!='task'})
        else:
            starts=sorted((store.root/t['task_id']).glob('attempt-*/start.json'))
            row=dict(t,status='NOT_RUN')
            if starts:
                start=starts[-1]; attempt=start.parent
                recorded_start=json.loads(start.read_text(encoding='utf-8'))
                result_path=attempt/'result.json'
                recorded_result=json.loads(result_path.read_text(encoding='utf-8')) if result_path.is_file() else None
                if recorded_start.get('task')!=t or (recorded_result is not None and recorded_result.get('task')!=t):
                    raise ValueError('Latest attempt start/result does not match the exact requested task identity')
                status=recorded_result.get('status','STARTED_UNCOMMITTED') if recorded_result is not None else 'STARTED_UNCOMMITTED'
                if status=='COMPLETE':
                    if store.exclusion_for(attempt,t) is None:
                        raise ValueError('Completion changed during summary; retry with a consistent task boundary')
                    status='COMPLETE_EXCLUDED_STRICT_RADIUS'


                row.update(status=status,attempt_path=attempt.relative_to(root).as_posix())
        rows.append(row)
    path=root/'results/pilot_summary.csv'; path.parent.mkdir(exist_ok=True)
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); writer.writeheader(); writer.writerows(rows)
    return rows


def main(root):
    p=argparse.ArgumentParser(description='TMC LOCAL_PILOT only; 217 NOT TESTED')
    p.add_argument('command',choices=['status','smoke','resume-pilot','stop-pilot','ack-stop','export-pilot','make-server-bundle','train-victim','train-attacker','evaluate','formal-plan','calibrate'])
    p.add_argument('--environment',choices=['edge','leo'])
    p.add_argument('--task-id')
    p.add_argument('--max-tasks',type=int,default=68)
    p.add_argument('--profile',choices=['local_pilot','formal'],default='local_pilot')
    args=p.parse_args()
    if args.profile!='local_pilot': p.error('Formal execution is disabled in this local release; deployment approval and final Ours required')
    plan=json.loads((root/'configs/experiment_plan.json').read_text(encoding='utf-8'))
    manifest=tasks(plan)
    mpath=root/'runs/pilot/TASK_MANIFEST.json'
    if mpath.exists():
        if json.loads(mpath.read_text(encoding='utf-8'))!=manifest: raise RuntimeError('Frozen task manifest changed; explicit new release required')
    else: atomic_json(mpath,manifest)
    store=TaskStore(root/'runs/pilot/tasks',plan['pilot_schedule']['eval_starts_total_cap_including_failures_and_extra_controls'])
    if args.command=='stop-pilot':
        atomic_json(root/'runs/pilot/STOP_REQUEST.json',dict(requested_utc=now(),boundary='next episode',project='TMC_NETWORK_PILOT'))
        print('Cooperative stop requested at next task boundary; no process killed.'); return 0
    if args.command=='ack-stop':
        if (root/'runs/pilot/worker.lock').exists():
            print('Worker lock present; wait for the running episode to end before acknowledging stop.'); return 2
        stop=root/'runs/pilot/STOP_REQUEST.json'
        if stop.exists():
            target=stop.with_name('STOP_REQUEST.acknowledged-'+now().replace(':','').replace('.','')+'.json')
            stop.rename(target)
            print(str(target))
        else: print('No pending stop request')
        return 0
    if args.command in ('export-pilot','make-server-bundle'):
        from .export import make_exports
        print(json.dumps(make_exports(root),indent=2)); return 0
    if args.command=='formal-plan':
        prepared=root/'configs/server_formal/FORMAL_PLAN_PENDING_APPROVAL.json'
        output=json.loads(prepared.read_text(encoding='utf-8')) if prepared.is_file() else dict(combinations=plan['formal_combinations'],attacks=plan['formal_algorithms'],runs_per_environment=13250)
        output.update(status='PREPARE_ONLY',execution_authorized=False,server_test='NOT_RUN')
        print(json.dumps(output,indent=2)); return 0
    if args.command=='calibrate':
        if not args.environment: p.error('--environment required')
        from .calibration import freeze_thresholds
        print(json.dumps(freeze_thresholds(root,args.environment),indent=2)); return 0
    if args.command=='status':
        rows=summarize(root,manifest)
        gate=root/'provenance/VALIDATION_GATE.json'
        verified=gate.is_file() and json.loads(gate.read_text(encoding='utf-8')).get('status')=='LOCAL_PIPELINE_VERIFIED'
        print(json.dumps(dict(status='LOCAL_PIPELINE_VERIFIED' if verified and all(r['status']=='COMPLETE' for r in rows) else 'PARTIAL_READY',planned=len(rows),complete=sum(r['status']=='COMPLETE' for r in rows),evaluation_starts=len(store.attempts()),cap=store.cap,
                              environments={e:preflight(root,e) for e in ('edge','leo')},RTX3090_SERVER='NOT_RUN'),indent=2)); return 0
    if args.command=='smoke':
        out=root/'runs/pilot/unit-tests'; out.mkdir(parents=True,exist_ok=True)
        stamp=now().replace(':','').replace('.','')
        result=subprocess.run([sys.executable,'-m','pytest',str(root/'tests'),'-q','--junitxml='+str(out/(stamp+'.xml'))],cwd=root,capture_output=True,text=True)
        (out/(stamp+'.log')).write_text(result.stdout+result.stderr,encoding='utf-8')
        print(result.stdout+result.stderr); return result.returncode
    if args.command in ('train-victim','train-attacker'):
        if not args.environment: p.error('--environment required')
        module=runtime(args.environment)
        fn=getattr(module,args.command.replace('-','_'),None)
        if fn is None: print('PARTIAL_READY: native training entrypoint not implemented'); return 2
        with ProjectLock(root):
            target=root/'runs/pilot/training'/args.environment/(now().replace(':','').replace('.',''))
            target.mkdir(parents=True)
            receipt=fn(root,target,plan[args.environment]['local'])
            atomic_json(target/'receipt.json',receipt)
            print(json.dumps(receipt,indent=2))
        return 0
    selected=[t for t in manifest if (not args.environment or t['environment']==args.environment) and (not args.task_id or t['task_id']==args.task_id)]
    if args.command=='evaluate' and not args.task_id: p.error('evaluate requires --task-id from frozen manifest')
    if not selected: p.error('No matching frozen task')
    if args.max_tasks<1: p.error('--max-tasks must be positive')
    failures=0; completed=0
    with ProjectLock(root):
        for t in selected:
            if store.complete(t): continue
            if (root/'runs/pilot/STOP_REQUEST.json').exists():
                print('STOP_REQUEST present: preserve it or explicitly archive it before resuming.'); break
            check=preflight(root,t['environment'])
            if not check.get('ready'):
                print(json.dumps(dict(status='PARTIAL_READY',task=t['task_id'],preflight=check),indent=2)); failures+=1; break
            attempt=store.start(t)
            try:
                result=runtime(t['environment']).evaluate(root,t,attempt)
                result['attempt_path']=str(attempt.relative_to(root))
                store.finish(attempt,t,result)
                if result.get('status')!='COMPLETE': failures+=1; break
                completed+=1
            except Exception as exc:
                (attempt/'traceback.txt').write_text(traceback.format_exc(),encoding='utf-8')
                store.finish(attempt,t,dict(status='FAILED',error=f'{type(exc).__name__}: {exc}'))
                failures+=1; break
            if completed>=args.max_tasks: break
    summarize(root,manifest)
    print(json.dumps(dict(completed_this_invocation=completed,failed_or_blocked=failures,evaluation_starts=len(store.attempts()))))
    return 2 if failures else 0
