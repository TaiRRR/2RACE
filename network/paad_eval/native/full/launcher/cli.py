import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from .common import ROOT, RELEASE_ID, atomic_json, read_json, read_jsonl, write_jsonl, now, inside
from .monitor import watch
from .coordinator import same_process, process_identity

def active_run(run_id=None):
    if run_id:return inside(ROOT/'runs',run_id)
    pointer=ROOT/'runs/ACTIVE.json'
    if pointer.exists():return inside(ROOT/'runs',read_json(pointer)['run_id'])
    return ROOT/'runs/NOT_STARTED'

def native_authorization(args):
    if not args.confirm_server_run:raise RuntimeError('Actual server execution requires --confirm-server-run')
    if sys.platform!='linux':raise RuntimeError('Linux/217 NOT_RUN. Build machine must not execute native episodes')

def assert_single_worker():
    from .process_safety import assert_idle
    return assert_idle(ROOT,archive_stale=True)

def load_suite(args, readiness):
    chosen=[];blocked=[]
    want_obs=args.suite in ('all_ready','obs_rial_r04_r31')
    want_tmc=args.suite in ('all_ready','tmc_known','tmc_all')
    if want_obs:
        if readiness['obs_rial']['ready']:chosen+=list(read_jsonl(ROOT/'manifests/OBS_RIAL_FORMAL250_PLAN.jsonl'))
        else:blocked.append('OBS/RIAL resources incomplete')
    if want_tmc:
        ours=args.suite=='tmc_all'
        binding=ROOT/'manifests/FINAL_OURS_BINDING.json'
        if ours and not binding.exists():raise RuntimeError('FINAL_OURS remains unbound; tmc_known/all_ready are available independently')
        name='TMC_ALL_PLAN.jsonl' if ours else 'TMC_KNOWN_PLAN.jsonl'
        for t in read_jsonl(ROOT/'manifests'/name):
            if t['method']=='FINAL_OURS':t=dict(t,ours_release_id=read_json(binding)['release_id'])
            if readiness[t['environment']]['ready']:chosen.append(t)
        for env in ('edge','leo'):
            if not readiness[env]['ready']:blocked.append('TMC '+env+' resources incomplete')
    return chosen,blocked

def smoke_requirements(tasks):
    groups=set()
    if any(t['suite']=='obs_rial' for t in tasks):groups.add('obs_pretrain')
    for env in ('edge','leo'):
        if any(t['suite']=='tmc' and t['environment']==env for t in tasks):
            groups.update(('inherited_closeout/'+env,'compact_shape/'+env))
    p=ROOT/'runs/SERVER_SMOKE.json'
    if not p.exists():raise RuntimeError('Server smoke has not run; execute 03_SERVER_SMOKE.sh after resources are ready')
    receipt=read_json(p)
    if receipt.get('release_id')!=RELEASE_ID or receipt.get('platform')!='linux':raise RuntimeError('Smoke identity/platform mismatch')
    for group in groups:
        if not receipt.get('groups',{}).get(group,False):raise RuntimeError('Required server smoke incomplete: '+group)

def spawn(run_root, monitor=False, quiet=False, *, trial=False, extra_env=None):

    log=(run_root/'coordinator.log').open('a',encoding='utf-8')
    env=os.environ.copy();env['PYTHONNOUSERSITE']='1';env['PYTHONUNBUFFERED']='1'
    env['PYTHONPATH']=str(ROOT)+os.pathsep+str(ROOT/'src')
    if extra_env:env.update(extra_env)
    command=['nohup',sys.executable,'-m','launcher.coordinator',str(run_root)]
    if trial:command.append('--trial-one-episode')
    process=subprocess.Popen(command,cwd=ROOT,env=env,
        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    log.close()
    atomic_json(ROOT/'runs/worker.lock',dict(process_identity(process.pid),pending_exec=True,run_id=run_root.name,run_root=str(run_root),release_id=RELEASE_ID,trial_one_episode=bool(trial)))
    if monitor:watch(run_root/'progress.json',interval=5)
    elif not quiet:print('已启动。使用 bash deploy/06_STATUS.sh --watch 5 查看进度。')

def start(args,resume=False):
    from .engineering import assert_patch_complete_if_present
    assert_patch_complete_if_present(ROOT)
    if resume:
        formal=ROOT/'runs/FORMAL_ACTIVE.json'
        selected=active_run(args.run_id or (read_json(formal)['run_id'] if formal.exists() else None))
        if (selected/'run.json').exists():
            from .ordered import POLICY, ordered_start
            if read_json(selected/'run.json').get('ordering_policy')==POLICY:
                return ordered_start(args,root=ROOT)
    native_authorization(args)

    from .launch_guard import LaunchGuard
    with LaunchGuard():
        assert_single_worker()
        if resume:
            formal=ROOT/'runs/FORMAL_ACTIVE.json'
            run_root=active_run(args.run_id or (read_json(formal)['run_id'] if formal.exists() else None))
            run=read_json(run_root/'run.json')
            tasks=list(read_jsonl(run_root/'tasks.jsonl'))
            if run.get('technical_campaign'):
                raise RuntimeError('Technical campaigns resume via 03_SERVER_SMOKE.sh --resume')
            if run['suite_selection']!=args.suite and args.suite not in ('all_ready','tmc_all'):
                raise RuntimeError('Resume may only retain selection or add preregistered ready/Ours identities')
            from .resources import check
            candidates,blocked=load_suite(args,check())
            existing={t['task_id']:t for t in tasks};added=[]
            for task in candidates:
                tid=task['task_id']
                if tid in existing:
                    if existing[tid]!=task:raise RuntimeError('Frozen scientific identity changed during resume')
                else:added.append(task)
            if added:
                stamp=now().replace(':','-');history=run_root/'manifest_history';history.mkdir(exist_ok=True)
                shutil.copyfile(run_root/'tasks.jsonl',history/(stamp+'.jsonl'))
                tasks=tasks+added;write_jsonl(run_root/'tasks.jsonl',tasks)
                atomic_json(history/(stamp+'.extension.json'),dict(reason='Explicit resume: only preregistered ready identities added',added_ids=[t['task_id'] for t in added],existing_results_unchanged=True))
            run.update(suite_selection=args.suite,blocked_suites=blocked)
            atomic_json(run_root/'run.json',run)
            smoke_requirements(tasks)
            stop=run_root/'STOP_REQUEST.json'
            if stop.exists():os.replace(stop,run_root/('resumed_stop_'+now().replace(':','-')+'.json'))
        else:
            formal=ROOT/'runs/FORMAL_ACTIVE.json'
            active=active_run(read_json(formal)['run_id'] if formal.exists() else None)
            if (active/'run.json').is_file() and not read_json(active/'run.json').get('technical_campaign'):
                raise RuntimeError('Existing formal campaign retained; use 08_RESUME to avoid resetting budgets or duplicating completed identities')
            from .resources import check
            tasks,blocked=load_suite(args,check());
            if not tasks:raise RuntimeError('No ready suite: '+', '.join(blocked))
            smoke_requirements(tasks)
            from .gpu import bind
            bind()
            rid=args.run_id or ('R2_'+now().replace(':','-').replace('+','_'))
            run_root=inside(ROOT/'runs',rid);run_root.mkdir(exist_ok=False)
            write_jsonl(run_root/'tasks.jsonl',tasks)
            atomic_json(run_root/'run.json',dict(release_id=RELEASE_ID,run_id=rid,suite_selection=args.suite,
                authorization='--confirm-server-run',created_utc=now(),blocked_suites=blocked,
                final_ours='UNBOUND_300_NOT_EXECUTED',max_retry_per_identity=1))
            atomic_json(ROOT/'runs/ACTIVE.json',dict(run_id=rid))
            atomic_json(ROOT/'runs/FORMAL_ACTIVE.json',dict(run_id=rid))
        from .store import Store
        Store(run_root,tasks).snapshot(state='WAITING')
        atomic_json(ROOT/'runs/ACTIVE.json',dict(run_id=run_root.name))
        spawn(run_root,False)
    if args.monitor:watch(run_root/'progress.json',interval=5)

def stop(args):
    root=active_run(args.run_id);owner=read_json(root/'owner.json')
    if not same_process(owner):raise RuntimeError('PID/start time/command does not identify a live owner; no signal or deletion performed')
    atomic_json(root/'STOP_REQUEST.json',dict(requested_utc=now(),owner=owner,mode='episode_boundary'))
    print('已请求在当前回合和checkpoint边界温和停止；监控退出本身不停止实验。')

def preflight():
    from .resources import check
    value=dict(platform=sys.platform,linux_native='NOT_RUN',RTX3090_SERVER='NOT_RUN',release_id=RELEASE_ID,
        disk_free_bytes=shutil.disk_usage(ROOT).free,resources=check(),
        tools={x:shutil.which(x) for x in ('python3','java','javac','nvidia-smi','nohup','bash')},
        isolated_interpreters={x:(ROOT/'.venvs'/x/'bin/python').is_file() for x in ('edge','leo','obs')})
    print(json.dumps(value,ensure_ascii=False,indent=2));return value

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('preflight');sub.add_parser('install');sub.add_parser('plan')
    imp=sub.add_parser('import-resources');imp.add_argument('--model-root',type=Path);imp.add_argument('--legacy-root',type=Path);imp.add_argument('--legacy-results',type=Path)
    for name in ('start','resume'):
        s=sub.add_parser(name);s.add_argument('--suite',choices=['all_ready','obs_rial_r04_r31','tmc_known','tmc_all'],default='all_ready')
        s.add_argument('--confirm-server-run',action='store_true');s.add_argument('--monitor',action='store_true');s.add_argument('--run-id')
    s=sub.add_parser('ordered-start');s.add_argument('--confirm-server-run',action='store_true');s.add_argument('--monitor',action='store_true');s.add_argument('--run-id')
    s=sub.add_parser('status');s.add_argument('--watch',type=float);s.add_argument('--once',action='store_true');s.add_argument('--details',action='store_true');s.add_argument('--json',action='store_true');s.add_argument('--run-id')
    s=sub.add_parser('stop');s.add_argument('--run-id')
    s=sub.add_parser('export');s.add_argument('--run-id')
    s=sub.add_parser('smoke');s.add_argument('--confirm-server-run',action='store_true');s.add_argument('--resume',action='store_true');s.add_argument('--suite',choices=['all_ready','obs_rial_r04_r31','tmc_known'],default='all_ready')
    s=sub.add_parser('bind-ours');s.add_argument('--release',type=Path,required=True)
    a=p.parse_args(argv)
    if a.command in ('install','import-resources','start','resume','ordered-start','smoke','bind-ours'):
        from .engineering import assert_patch_complete_if_present
        assert_patch_complete_if_present(ROOT)
    if a.command=='preflight':preflight()
    elif a.command=='install':
        from .install import install
        install()
    elif a.command=='plan':print(json.dumps(read_json(ROOT/'TASK_COUNTS.json'),indent=2))
    elif a.command=='import-resources':
        from .resources import fetch
        receipt=fetch(model_root=a.model_root,legacy_root=a.legacy_root,legacy_results=a.legacy_results)
        print(json.dumps(receipt,indent=2))
        if receipt['errors']:raise RuntimeError('RESOURCE_INCOMPLETE; successful files and real errors retained')
    elif a.command=='start':start(a)
    elif a.command=='resume':start(a,True)
    elif a.command=='ordered-start':
        from .ordered import ordered_start
        ordered_start(a,root=ROOT)
    elif a.command=='status':watch(active_run(a.run_id)/'progress.json',None if a.once else a.watch,a.details,a.json)
    elif a.command=='stop':stop(a)
    elif a.command=='export':
        from .export import export
        print(export(active_run(a.run_id)))
    elif a.command=='smoke':
        from .smoke import smoke
        smoke(a)
    elif a.command=='bind-ours':
        from .ours import bind_ours
        print(bind_ours(a.release))

if __name__=='__main__':
    try:main()
    except Exception as exc:
        print(type(exc).__name__+': '+str(exc),file=sys.stderr);sys.exit(2)
