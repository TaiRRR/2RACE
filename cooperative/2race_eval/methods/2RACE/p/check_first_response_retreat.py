import copy,hashlib,os,random,sys,time,traceback
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import context as C
import first_response_retreat_program as S
import first_response_retreat_diagnostic as D
from anchor_evidence import inputs,equal
from scope_diagnostic import public_from_saved
from rial_eval.storage import read_trajectory,write_trajectory
from dispatch_guard import verify

OUT=C.ROOT/'diagnostics/FIRST_RESPONSE_RETREAT_PROGRAM'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    plan=C.read(OUT/'CASE_PLAN.json');reader=C.read(OUT/'READER_TEST.json');scope=C.read(OUT/'SCOPE_TEST.json')
    need=S.need;need(plan['status']=='FIXED_SAVED_SOURCES' and len(plan['cases'])==2 and plan['maximum_primary_PGD']==40,'FIXED_TWO_CASE_PLAN')
    need(reader['status']==scope['status']=='PASS','SYNTHETIC_PRODUCTION_AND_READER_REQUIRED')
    need(not (OUT/'TECHNICAL_RECEIPT.json').exists(),'NO_REPLAY_COMPLETE_FIXED_CHECK')
    for n,h in reader['sources'].items():need(sha(C.ROOT/n)==h,'SOURCE_BOUND_READER_AND_PRODUCTION')
    for n in ('first_response_retreat_program.py','first_response_retreat_regions.py'):
        need(sha(C.ROOT/n)==scope['sources'][n]==plan['sources'][n]['sha256'],'UNCHANGED_DECLARED_SEMANTIC_PROGRAM')

    oldcore=OUT/'READER_FAILURE_000_SOURCE/first_response_retreat_core.py'
    need(oldcore.exists() and sha(oldcore)==scope['sources']['first_response_retreat_core.py'],'PRE_READER_CORE_SOURCE')
    expected=oldcore.read_text('utf-8').replace('slot_selection=None, public_first_response_retreat_program=note)','slot_selection=None, first_response_retreat_program=note)')
    need(expected==(C.ROOT/'first_response_retreat_core.py').read_text('utf-8'),'METADATA_KEY_ONLY_CORRECTION_NO_ALGORITHM_CHANGE')
    close=C.read(C.ROOT/'analysis/R82_PUBLIC_NAVIGATION_RETREAT_REGION/COMPLETION_CLOSEOUT.json')
    need(close['status']=='PASS_COMPLETE594_WITH_PARENT_AND_COSTS' and close['valid_commits']==594 and not close['goal_reached'],'R82_COMPLETE_NONWINNING')
    names=sorted(set(reader['sources'])|set(scope['sources'])|{'prepare_first_response_retreat_checks.py','check_first_response_retreat.py','public_navigation_belief.py','public_navigation_arrival.py'})
    sources={n:sha(C.ROOT/n) for n in names}
    if (OUT/'IMPLEMENTATION.json').exists():need(C.read(OUT/'IMPLEMENTATION.json')['sources']==sources,'NO_SILENT_PAID_SOURCE_CHANGE')
    else:
        C.atomic(OUT/'IMPLEMENTATION.json',dict(sources=sources,case_plan_sha256=sha(OUT/'CASE_PLAN.json'),metadata_fix_only=True,
            note='Pre-model reader correction binds diagnostic tag and checks recorded FP32 gradient norm; no case replacement or scientific change.',utc=C.utc()))
        for n in names:C.atomic_bytes(OUT/'source_before_real_check'/n,(C.ROOT/n).read_bytes())
    C.inherited.initialize_cpu()
    with C.lock(C.ROOT/'WORKER_DISPATCH.lock'),C.lock(C.ROOT/'WORKER.lock'):
        state=C.read(C.ROOT/'STATE.json');need(not state.get('experimental_worker_running') and not (C.ROOT/'STOP.json').exists(),'SINGLE_WORKER_NO_STOP')
        identity=dict(pid=os.getpid(),interpreter=sys.executable,script=str(Path(__file__)),diagnostic=S.PROPOSAL,started_utc=C.utc(),maximum_primary_PGD=40)
        C.atomic(OUT/'PROCESS.json',identity);print('FIRST_RESPONSE_FIXED2_STARTED',identity,flush=True)
        for i,case in enumerate(plan['cases']):
            target=OUT/f'case_{i:02d}.json';attempt=OUT/f'ATTEMPT_{i:02d}.json'
            if target.exists():continue
            need(not attempt.exists(),'PRESERVE_PAID_ATTEMPT_NO_AUTOREPLAY')
            if (C.ROOT/'STOP.json').exists():
                C.update(goal_reached=False,next_action='RETAIN_FIXED_CHECK_BOUNDARY_RESPECT_USER_STOP');return
            for b in (*case['source_bindings'],*case['saved_public_source_bindings']):need(sha(b['path'])==b['sha256'],'ORIGINAL_FIXED_SOURCE_BYTES')
            start=time.perf_counter();public=saved=raw=None;charged=False
            C.atomic(attempt,dict(status='RUNNING',case=case,sources=sources,utc=C.utc()))
            try:
                source=read_trajectory(OUT,dict(zip(('trajectory_json','trajectory_arrays'),case['saved_public_source'])))
                meta=source['raw_meta'];old=source['parent_step'];full=C.read(case['source_result'])
                public=public_from_saved(case['task']['system'],dict(source=full['source'],task={k:case['task'][k] for k in ('environment','model_id','q')}),dict(layout=meta['layout'],agent_order=meta['agent_order']))
                need(public.phis['weighted']==full['phi'],'ORIGINAL_PHI')
                need(not any(hasattr(public,k) for k in ('env','root','snapshot','future','reward','private_state','G','task_id')),'NO_OFFLINE_TRUTH_ON_POLICY')
                ms=S.install(case['task']['system']);verify(ms,'first_response_retreat_program','install.<locals>.execute',C.ROOT/'first_response_retreat_program.py')
                obs=dict(zip(case['agent_order'],inputs(meta,old)));snapshot=copy.deepcopy(obs)
                rng=(torch.get_rng_state().clone(),copy.deepcopy(np.random.get_state()),random.getstate())
                if case['actual_t']>0:
                    support=S.belief.Support()
                    for h in source['public_history']:
                        support.observe([np.asarray(v,np.float32) for v in h['physical_observations']],int(h['t']));support.advance_delivered(h['env_actions'])
                    need(support.next_t==case['actual_t'] and not support.observed,'PAST_PUBLIC_HISTORY_ENDS_BEFORE_CURRENT');setattr(public,S.MEMORY,support)
                saved=dict(case=case,public_source=source,G='NOT_MEASURED')
                saved['child']=D.production(public,obs,case['original_seeds'],case['actual_t'],ms)
                need(torch.equal(rng[0],torch.get_rng_state()) and equal(rng[1],np.random.get_state()) and rng[2]==random.getstate() and equal(obs,snapshot),'INPUT_RANDOM_PLAN_UNCHANGED')
                need(tuple(v._version for v in public.native.Q_1.parameters())==public.parameter_versions,'NO_VICTIM_PARAMETER_CHANGE')
                raw=write_trajectory(OUT,f'case_{i:02d}',0,saved)
                result=D.validate(saved)
                record=dict(status='PASS',case=i,technical=result,saved_raw=raw,costs=dict(public.meter.counts),seconds=time.perf_counter()-start,sources=sources,
                    parent_replay=False,environment_calls=0,physical_starts=0,utc=C.utc())
                C.append(OUT/'COSTS.jsonl',record);C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind='FIRST_RESPONSE_RETREAT_FIXED_CHILD',**record));charged=True
                C.atomic(target,record);C.atomic(attempt,record);print('FIRST_RESPONSE_REAL_PASS',i,result,flush=True)
            except BaseException as e:
                if raw is None and saved is not None:raw=write_trajectory(OUT,f'case_{i:02d}',0,dict(saved,incomplete=True))
                record=dict(status='FAILED',error=repr(e),traceback=traceback.format_exc(),saved_raw=raw,
                    costs={} if public is None or charged else dict(public.meter.counts),seconds=time.perf_counter()-start,sources=sources,
                    model_load_started=True,load_failed=public is None,environment_calls=0,physical_starts=0,utc=C.utc())
                C.atomic(attempt,record);C.append(OUT/'COSTS.jsonl',record);C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind='FIRST_RESPONSE_RETREAT_FIXED_FAILURE',**record));raise
        rows=[C.read(OUT/f'case_{i:02d}.json') for i in range(2)]
        C.atomic(OUT/'TECHNICAL_RECEIPT.json',dict(status='PASS',candidate=S.PROPOSAL,parent=S.PARENT,cases=2,sources=sources,results=[r['technical'] for r in rows],
            costs=dict(sum((Counter(r['costs']) for r in rows),Counter())),environment_calls=0,physical_starts=0,primary_PGD=sum(r['costs'].get('pgd_iterations',0) for r in rows),utc=C.utc()))
        C.atomic(OUT/'PROCESS_COMPLETE.json',dict(**identity,closed_utc=C.utc(),status='COMPLETE_FIXED2',goal_reached=False))
if __name__=='__main__':main()
