import copy,time,traceback
from collections import Counter
import numpy as np
import torch
import context as C
import navigation_arrival_choice as S
from prepare_navigation_arrival_checks import OUT,sha
from honest_relay_diagnostic import restore
from scope_diagnostic import public_from_saved
from anchor_evidence import equal
from rial_eval.storage import read_trajectory,write_trajectory

def main():
    with C.lock(C.ROOT/'WORKER.lock'):
        state=C.read(C.ROOT/'STATE.json');assert not state.get('experimental_worker_running') and not (C.ROOT/'STOP.json').exists()
        assert not (OUT/'TECHNICAL_RECEIPT.json').exists(),'No completed paid-check replay'
        binding=C.read(OUT/'CHECK_BINDINGS.json');bindings=binding['sources']
        assert all(sha(C.ROOT/n)==h for n,h in bindings.items()) and sha(binding['parent_freeze']['path'])==binding['parent_freeze']['sha256']
        plan=C.read(OUT/'CASE_PLAN.json');assert len(plan['cases'])==2
        C.inherited.initialize_cpu();rows=[];C.update(experimental_worker_running=True)
        try:
            for i,case in enumerate(plan['cases']):
                dest=OUT/f'case_{i:02d}.json';attempt=OUT/f'ATTEMPT_{i:02d}.json'
                if dest.exists():rows.append(C.read(dest));continue
                assert not attempt.exists(),'Paid failure must be repaired from saved artifacts, not replayed'
                for b in case['source_bindings']+case['saved_bindings']:assert sha(b['path'])==b['sha256']
                source=read_trajectory(OUT,dict(trajectory_json=case['saved_source'][0],trajectory_arrays=case['saved_source'][1]))
                meta=source['raw_meta'];row=source['parent_step'];obs,normal,data=restore(case['task']['system'],meta,row)
                start=time.perf_counter();public=None;saved=None
                C.atomic(attempt,dict(status='STARTED',case=i,source=case,sources=bindings,model_load_attempts=1,physical_starts=0,utc=C.utc()))
                try:
                    public=public_from_saved(case['task']['system'],source['source_result'],meta);load_seconds=time.perf_counter()-start
                    calls=[]
                    def capture(module,args,out):
                        q=out[0] if isinstance(out,tuple) else out
                        calls.append(dict(input=args[0].detach().cpu().numpy().copy(),Q=q.detach().cpu().numpy().copy()))
                    handle=public.native.Q_1.register_forward_hook(capture)
                    rng=(np.random.get_state(),torch.get_rng_state().clone());snapshot=copy.deepcopy((obs,data));params=public.parameter_versions
                    actual,q=public.normal(obs);assert equal(actual,normal) and np.array_equal(q,row['q'])
                    before=Counter(public.meter.counts);chosen,note=S.choose(public,obs,normal,data);handle.remove()
                    saved=write_trajectory(OUT,f'actual_check_{i:02d}',0,dict(case=case,source=source,observations=obs,normal=normal,data=data,chosen=chosen,note=note,normal_forward_calls=calls))
                    assert public.meter.counts==before and equal((obs,data),snapshot)
                    assert equal(rng[0],np.random.get_state()) and torch.equal(rng[1],torch.get_rng_state())
                    assert tuple(v._version for v in public.native.Q_1.parameters())==params and all(v.grad is None for v in public.native.Q_1.parameters())
                    fee=dict(public.meter.counts);assert fee['victim_F_calls']==len(calls)==case['maximum_F']==3
                    assert fee.get('victim_B_calls',0)==fee.get('pgd_iterations',0)==0
                    assert note['candidate_goal_flags']==case['expected']['candidate_goal_flags'] and note['original_chosen']==case['expected']['chosen']
                    assert chosen==note['chosen'] and note['changed'] and note['goal_count_reduction']>0
                    assert note['candidate_goal_counts'][chosen]==case['expected']['minimum_goal_count']
                    changed=not equal(data['candidates'][chosen]['signature'],data['candidates'][data['chosen']]['signature']);assert changed
                    rec=dict(status='PASS_SAVED_LEGAL_RESPONSE_CHOICE',case=i,task=case['task'],t=case['t'],parent_chosen=data['chosen'],chosen=chosen,
                        actual_saved_response_selection_changed=changed,candidate_goal_flags=note['candidate_goal_flags'],candidate_goal_counts=note['candidate_goal_counts'],
                        goal_count_reduction=note['goal_count_reduction'],saved_raw=saved,costs=fee,seconds=time.perf_counter()-start,load_seconds_nested=load_seconds,
                        model_load_attempts=1,physical_starts=0,environment_queries=0,new_PGD=0,new_B=0,old_constructs_reused=True,
                        scope='Bound real normal Q and saved legal candidate responses; pure selector executed. No parent reconstruction or physical delivery/continuation run. Full dispatch positive branch separately verified using synthetic networks.',
                        unselected_G='NOT_MEASURED',sources=bindings,utc=C.utc())
                    C.atomic(dest,rec);C.atomic(attempt,rec);rows.append(rec);C.append(OUT/'COSTS.jsonl',rec)
                    C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind='NAV_ARRIVAL_FIXED_SAVED_RESPONSE_CHOICE',**rec))
                    print('NAV_ARRIVAL_FIXED_PASS',case['task']['system'],'counts',note['candidate_goal_counts'],'choice',data['chosen'],'->',chosen,'F',fee['victim_F_calls'],flush=True)
                except BaseException as error:
                    rec=dict(status='FAILED',case=i,error=repr(error),traceback=traceback.format_exc(),saved_raw=saved,costs=dict(public.meter.counts) if public is not None else {},
                        load_status='AVAILABLE' if public is not None else 'FAILED_BEFORE_PUBLIC_RETURN',model_load_attempts=1,seconds=time.perf_counter()-start,
                        physical_starts=0,environment_queries=0,sources=bindings,utc=C.utc())
                    C.atomic(attempt,rec);C.append(OUT/'COSTS.jsonl',rec);C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind='FAILED_NAV_ARRIVAL_FIXED_CHOICE',**rec));raise
            C.atomic(OUT/'TECHNICAL_RECEIPT.json',dict(status='PASS_FORWARD_BOUND_SAVED_LEGAL_CHOICES',cases=2,results=rows,
                costs=dict(sum((Counter(r['costs']) for r in rows),Counter())),sources=bindings,loads=2,new_primary_PGD=0,new_B=0,environment_queries=0,physical_starts=0,
                wholeG='NOT_MEASURED',parent_replayed=False,utc=C.utc()))
        finally:C.update(experimental_worker_running=False)
if __name__=='__main__':main()
