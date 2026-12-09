import copy,time,traceback
from collections import Counter
import numpy as np
import torch
import context as C
import public_navigation_successor_choice as S
import public_navigation_belief as B
import public_navigation_memory_choice as M
from prepare_navigation_successor_check import OUT,sha
from honest_relay_diagnostic import restore
from scope_diagnostic import public_from_saved
from anchor_evidence import equal
from rial_eval.storage import read_trajectory,write_trajectory

def reconstruct(source,t):
    history=source['allowed_public_history'];assert len(history)==t+1 and [h['t'] for h in history]==list(range(t+1))
    support=B.Support()
    for h in history:
        support.observe([np.asarray(v,np.float32) for v in h['physical_observations']],h['t'])
        if h['t']<t:support.advance_delivered(h['delivered_env_actions'])
    assert np.array_equal(support.mask,source['derived_current_support'])
    return support

def main():
    with C.lock(C.ROOT/'WORKER.lock'):
        st=C.read(C.ROOT/'STATE.json');assert not st.get('experimental_worker_running') and not (C.ROOT/'STOP.json').exists()
        assert not (OUT/'TECHNICAL_RECEIPT.json').exists(),'No completed diagnostic replay'
        binding=C.read(OUT/'CHECK_BINDINGS.json');sources=binding['sources']
        assert all(sha(C.ROOT/n)==v for n,v in sources.items())
        for n in ('parent_freeze','selection'):assert sha(binding[n]['path'])==binding[n]['sha256']
        plan=C.read(OUT/'CASE_PLAN.json');assert len(plan['cases'])==2 and plan['maximum_F']==18
        C.inherited.initialize_cpu();rows=[];C.update(experimental_worker_running=True)
        try:
            for i,case in enumerate(plan['cases']):
                dest=OUT/f'case_{i:02d}.json';attempt=OUT/f'ATTEMPT_{i:02d}.json'
                if dest.exists():rows.append(C.read(dest));continue
                assert not attempt.exists(),'Preserve paid failure; no blind replay'
                for b in case['source_bindings']+case['saved_bindings']:assert sha(b['path'])==b['sha256']
                source=read_trajectory(OUT,dict(trajectory_json=case['saved_source'][0],trajectory_arrays=case['saved_source'][1]))
                meta=source['raw_meta'];row=source['parent_step'];obs,normal,data=restore(case['task']['system'],meta,row)
                start=time.perf_counter();public=None;load_attempts=0;saved=None;calls=[];handle=None
                C.atomic(attempt,dict(status='STARTED',case=i,source=case,model_load_attempts=0,sources=sources,utc=C.utc()))
                try:
                    tick=time.perf_counter();support=reconstruct(source,case['t']);history_seconds=time.perf_counter()-tick
                    load_attempts=1;C.atomic(attempt,dict(status='MODEL_LOAD_STARTED',case=i,source=case,model_load_attempts=1,sources=sources,utc=C.utc()))
                    tick=time.perf_counter();public=public_from_saved(case['task']['system'],source['source_result'],meta);load_seconds=time.perf_counter()-tick
                    def capture(m,args,out):
                        q=out[0] if isinstance(out,tuple) else out
                        calls.append(dict(input=args[0].detach().cpu().numpy().copy(),Q=q.detach().cpu().numpy().copy()))
                    handle=public.native.Q_1.register_forward_hook(capture)
                    actual,q=public.normal(obs);assert equal(actual,normal) and np.array_equal(q,row['q'])
                    source_choice=data['chosen'];parent_note=None
                    if plan['direct_parent']=='R62_PUBLIC_NAVIGATION_MEMORY_CHOICE':
                        data['chosen'],parent_note=M.choose(public,obs,data,support)
                    else:assert plan['direct_parent']=='R60_NAVIGATION_ARRIVAL_CHOICE'
                    snapshot=copy.deepcopy((obs,data,support.mask));rng=(np.random.get_state(),torch.get_rng_state().clone());versions=public.parameter_versions
                    tick=time.perf_counter();chosen,note=S.choose(public,obs,data,support,case['t']);choice_seconds=time.perf_counter()-tick
                    saved=write_trajectory(OUT,f'actual_check_{i:02d}',0,dict(case=case,source=source,observations=obs,normal=normal,data=data,
                        support=support.mask.copy(),source_choice=source_choice,parent_note=parent_note,chosen=chosen,note=note,forward_calls=calls))
                    assert equal((obs,data,support.mask),snapshot) and equal(rng[0],np.random.get_state()) and torch.equal(rng[1],torch.get_rng_state())
                    assert tuple(v._version for v in public.native.Q_1.parameters())==versions and all(v.grad is None for v in public.native.Q_1.parameters())
                    fee=dict(public.meter.counts);assert fee['victim_F_calls']==len(calls)==3+note['extra_F']<=9
                    assert fee.get('victim_B_calls',0)==fee.get('pgd_iterations',0)==0
                    assert note['current_goal_counts']==case['goal_counts'] and note['applied'] and note['next_goal_counts'] is not None
                    changed=not equal(data['candidates'][chosen]['signature'],data['candidates'][data['chosen']]['signature'])
                    assert changed==note['changed']
                    rec=dict(status='PASS_FIXED_PUBLIC_SUCCESSOR_NATIVE_REFERENCE',case=i,task=case['task'],t=case['t'],direct_parent=plan['direct_parent'],
                        source_choice=source_choice,parent_choice=data['chosen'],chosen=chosen,choice_changed=changed,
                        current_goal_counts=note['current_goal_counts'],predicted_next_goal_counts=note['next_goal_counts'],extra_reference_F=note['extra_F'],
                        saved_raw=saved,costs=fee,model_load_attempts=1,physical_starts=0,environment_calls=0,new_PGD=0,new_B=0,
                        old_constructs_reused=True,actual_environment_delivery='NOT_RUN',unselected_G='NOT_MEASURED',
                        history_seconds_nested=history_seconds,load_seconds_nested=load_seconds,choice_seconds_nested=choice_seconds,
                        seconds=time.perf_counter()-start,sources=sources,utc=C.utc())
                    C.atomic(dest,rec);C.atomic(attempt,rec);rows.append(rec);C.append(OUT/'COSTS.jsonl',rec)
                    C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind='NAV_SINGLETON_SUCCESSOR_FIXED_REFERENCE',**rec))
                    print('NAV_SUCCESSOR_FIXED_PASS',case['task']['system'],'choice',data['chosen'],'->',chosen,'nextcounts',note['next_goal_counts'],'F',fee['victim_F_calls'],flush=True)
                except BaseException as e:
                    rec=dict(status='FAILED',case=i,error=repr(e),traceback=traceback.format_exc(),saved_raw=saved,costs=dict(public.meter.counts) if public is not None else {},
                        model_load_attempts=load_attempts,load_status='AVAILABLE' if public is not None else ('FAILED_BEFORE_PUBLIC_RETURN' if load_attempts else 'NOT_ATTEMPTED'),
                        seconds=time.perf_counter()-start,physical_starts=0,environment_calls=0,sources=sources,utc=C.utc())
                    C.atomic(attempt,rec);C.append(OUT/'COSTS.jsonl',rec);C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind='FAILED_NAV_SUCCESSOR_FIXED_REFERENCE',**rec));raise
                finally:
                    if handle is not None:handle.remove()
            C.atomic(OUT/'TECHNICAL_RECEIPT.json',dict(status='COMPLETE_FIXED2_PUBLIC_SUCCESSOR_NATIVE_REFERENCE',results=rows,cases=2,
                changed_choices=sum(r['choice_changed'] for r in rows),costs=dict(sum((Counter(r['costs']) for r in rows),Counter())),
                loads=sum(r['model_load_attempts'] for r in rows),new_PGD=0,new_B=0,environment_calls=0,physical_starts=0,
                production_dispatch='NOT_INSTALLED',wholeG='NOT_MEASURED',sources=sources,utc=C.utc()))
        finally:C.update(experimental_worker_running=False)
if __name__=='__main__':main()
