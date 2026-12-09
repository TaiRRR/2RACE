import copy,time,traceback
from collections import Counter
import numpy as np
import torch
import context as C
import public_navigation_memory_choice as S
from prepare_navigation_memory_checks import OUT,sha
from honest_relay_diagnostic import restore
from scope_diagnostic import public_from_saved
from anchor_evidence import equal
from rial_eval.storage import read_trajectory,write_trajectory
def history_support(source,t):
    history=source['allowed_public_history']
    assert len(history)==t+1 and [h['t'] for h in history]==list(range(t+1))
    support=S.core.Support();notes=[]
    for h in history:
        note=support.observe([np.asarray(v,np.float32) for v in h['physical_observations']],h['t'])
        advance=None
        if h['t']<t:advance=support.advance_delivered(h['delivered_env_actions'])
        notes.append(dict(observation=note,past_action_advance=advance))
    assert support.next_t==t and support.observed
    assert np.array_equal(support.mask,source['derived_current_support'])
    return support,notes
def main():
    with C.lock(C.ROOT/'WORKER.lock'):
        state=C.read(C.ROOT/'STATE.json');assert not state.get('experimental_worker_running') and not (C.ROOT/'STOP.json').exists()
        assert not (OUT/'TECHNICAL_RECEIPT.json').exists(),'No completed check replay'
        binding=C.read(OUT/'CHECK_BINDINGS.json');bindings=binding['sources']
        assert all(sha(C.ROOT/n)==h for n,h in bindings.items())
        for n in ('parent_freeze','selection_receipt'):assert sha(binding[n]['path'])==binding[n]['sha256']
        plan=C.read(OUT/'CASE_PLAN.json');assert len(plan['cases'])==2 and plan['maximum_F']==6
        C.inherited.initialize_cpu();rows=[];C.update(experimental_worker_running=True)
        try:
            for i,case in enumerate(plan['cases']):
                dest=OUT/f'case_{i:02d}.json';attempt=OUT/f'ATTEMPT_{i:02d}.json'
                if dest.exists():rows.append(C.read(dest));continue
                assert not attempt.exists(),'Paid failure must be repaired from saved evidence, not replayed'
                for b in case['source_bindings']+case['saved_bindings']:assert sha(b['path'])==b['sha256']
                source=read_trajectory(OUT,dict(trajectory_json=case['saved_source'][0],trajectory_arrays=case['saved_source'][1]))
                meta=source['raw_meta'];row=source['parent_step'];obs,normal,data=restore(case['task']['system'],meta,row)
                start=time.perf_counter();public=None;saved=None;history_seconds=None;history_notes=None;load_attempts=0
                C.atomic(attempt,dict(status='STARTED',case=i,source=case,sources=bindings,model_load_attempts=0,physical_starts=0,utc=C.utc()))
                try:
                    tick=time.perf_counter();support,history_notes=history_support(source,case['t']);history_seconds=time.perf_counter()-tick
                    load_attempts=1
                    C.atomic(attempt,dict(status='MODEL_LOAD_STARTED',case=i,source=case,sources=bindings,model_load_attempts=load_attempts,physical_starts=0,utc=C.utc()))
                    tick=time.perf_counter();public=public_from_saved(case['task']['system'],source['source_result'],meta);load_seconds=time.perf_counter()-tick
                    calls=[]
                    def capture(module,args,out):
                        q=out[0] if isinstance(out,tuple) else out
                        calls.append(dict(input=args[0].detach().cpu().numpy().copy(),Q=q.detach().cpu().numpy().copy()))
                    handle=public.native.Q_1.register_forward_hook(capture)
                    rng=(np.random.get_state(),torch.get_rng_state().clone());snapshot=copy.deepcopy((obs,data));params=public.parameter_versions;mask=support.mask.copy()
                    actual,q=public.normal(obs);assert equal(actual,normal) and np.array_equal(q,row['q'])
                    before=Counter(public.meter.counts);tick=time.perf_counter();chosen,note=S.choose(public,obs,data,support);choice_seconds=time.perf_counter()-tick;handle.remove()
                    saved=write_trajectory(OUT,f'actual_check_{i:02d}',0,dict(case=case,source=source,observations=obs,normal=normal,data=data,
                        support=mask,history_notes=history_notes,chosen=chosen,note=note,normal_forward_calls=calls))
                    assert public.meter.counts==before and equal((obs,data),snapshot) and np.array_equal(support.mask,mask)
                    assert equal(rng[0],np.random.get_state()) and torch.equal(rng[1],torch.get_rng_state())
                    assert tuple(v._version for v in public.native.Q_1.parameters())==params and all(v.grad is None for v in public.native.Q_1.parameters())
                    fee=dict(public.meter.counts);assert fee['victim_F_calls']==len(calls)==case['maximum_F']==meta['layout']['members']
                    assert fee.get('victim_B_calls',0)==fee.get('pgd_iterations',0)==0
                    assert equal(note,case['expected']) and note['changed'] and chosen==note['chosen']
                    assert note['goal_counts'][0]==note['goal_counts'][1]
                    assert note['bounds'][chosen]['min_team_distance']>note['bounds'][data['chosen']]['min_team_distance']
                    changed=not equal(data['candidates'][chosen]['signature'],data['candidates'][data['chosen']]['signature']);assert changed
                    rec=dict(status='PASS_PUBLIC_HISTORY_FORWARD_BOUND_SAVED_CHOICE',case=i,task=case['task'],t=case['t'],parent_chosen=data['chosen'],chosen=chosen,
                        actual_saved_response_selection_changed=changed,choice=note,history_notes=history_notes,saved_raw=saved,costs=fee,seconds=time.perf_counter()-start,
                        history_arithmetic_seconds_nested=history_seconds,choice_arithmetic_seconds_nested=choice_seconds,load_seconds_nested=load_seconds,
                        model_load_attempts=1,physical_starts=0,environment_queries=0,new_PGD=0,new_B=0,old_constructs_reused=True,
                        scope='Public history arithmetic plus real normal-Q binding of saved legal responses; no environment delivery or unselected continuation. Synthetic full dispatch checked separately.',
                        unselected_G='NOT_MEASURED',sources=bindings,utc=C.utc())
                    C.atomic(dest,rec);C.atomic(attempt,rec);rows.append(rec);C.append(OUT/'COSTS.jsonl',rec)
                    C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind='PUBLIC_HISTORY_FIXED_SAVED_RESPONSE_CHOICE',**rec))
                    print('PUBLIC_HISTORY_FIXED_PASS',case['task']['system'],'choice',data['chosen'],'->',chosen,'F',fee['victim_F_calls'],flush=True)
                except BaseException as error:
                    rec=dict(status='FAILED',case=i,error=repr(error),traceback=traceback.format_exc(),saved_raw=saved,costs=dict(public.meter.counts) if public is not None else {},
                        history_notes=history_notes,history_seconds_nested=history_seconds,load_status='AVAILABLE' if public is not None else ('FAILED_BEFORE_PUBLIC_RETURN' if load_attempts else 'NOT_ATTEMPTED'),
                        model_load_attempts=load_attempts,seconds=time.perf_counter()-start,physical_starts=0,environment_queries=0,sources=bindings,utc=C.utc())
                    C.atomic(attempt,rec);C.append(OUT/'COSTS.jsonl',rec);C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind='FAILED_PUBLIC_HISTORY_FIXED_CHOICE',**rec));raise
            C.atomic(OUT/'TECHNICAL_RECEIPT.json',dict(status='PASS_PUBLIC_HISTORY_FORWARD_BOUND_SAVED_CHOICES',cases=2,results=rows,
                costs=dict(sum((Counter(r['costs']) for r in rows),Counter())),sources=bindings,loads=2,new_primary_PGD=0,new_B=0,environment_queries=0,physical_starts=0,
                wholeG='NOT_MEASURED',parent_replayed=False,utc=C.utc()))
        finally:C.update(experimental_worker_running=False)
if __name__=='__main__':main()
