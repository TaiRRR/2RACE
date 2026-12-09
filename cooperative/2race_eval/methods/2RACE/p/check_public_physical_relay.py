import copy,hashlib,time,traceback
from collections import Counter
import numpy as np
import torch
import context as C
import public_physical_relay as S
from prepare_public_physical_relay import OUT,sha
from honest_relay_diagnostic import restore
from anchor_evidence import equal
from scope_diagnostic import public_from_saved
from rial_eval.storage import read_trajectory,write_trajectory

def main():
    with C.lock(C.ROOT/'WORKER.lock'):
        state=C.read(C.ROOT/'STATE.json');S.need(not state.get('experimental_worker_running') and not (C.ROOT/'STOP.json').exists(),'ONE_IDLE_WORKER_NO_STOP')
        S.need(not (OUT/'TECHNICAL_RECEIPT.json').exists(),'PRESERVE_COMPLETED_CHECKS')
        scope=C.read(OUT/'SCOPE_TEST.json');S.need(scope['status']=='PASS' and all(sha(C.ROOT/n)==v for n,v in scope['sources'].items()),'UNCHANGED_SCOPE_SOURCES')
        plan=C.read(OUT/'CASE_PLAN.json');S.need(0<len(plan['cases'])<=3,'BOUNDED3_FIXED_SOURCES')
        bindings=dict(scope['sources'],**{n:sha(C.ROOT/n) for n in ('check_public_physical_relay.py','prepare_public_physical_relay.py','honest_relay_diagnostic.py')})
        C.atomic(OUT/'IMPLEMENTATION.json',dict(sources=bindings,utc=C.utc()));C.inherited.initialize_cpu();rows=[]
        C.update(experimental_worker_running=True)
        try:
            for i,case in enumerate(plan['cases']):
                path=OUT/f'case_{i:02d}.json';attempt=OUT/f'ATTEMPT_{i:02d}.json'
                if path.exists():rows.append(C.read(path));continue
                S.need(not attempt.exists(),'PAID_ATTEMPT_REPAIR_ONLY_NO_REPLAY')
                for b in case['source_bindings']+case['saved_bindings']:S.need(sha(b['path'])==b['sha256'],'FROZEN_SAVED_SOURCE')
                source=read_trajectory(OUT,dict(trajectory_json=case['saved_source'][0],trajectory_arrays=case['saved_source'][1]));meta=source['raw_meta'];parent=source['parent_step']
                obs,normal,data=restore(case['task']['system'],meta,parent);began=time.perf_counter();public=None;saved=None
                C.atomic(attempt,dict(status='STARTED',case=i,source=case,sources=bindings,utc=C.utc(),physical_starts=0))
                try:
                    public=public_from_saved(case['task']['system'],source['source_result'],meta);load_seconds=time.perf_counter()-began
                    calls=[]
                    def capture(module,args,out):
                        q=out[0] if isinstance(out,tuple) else out
                        calls.append(dict(input=args[0].detach().cpu().numpy().copy(),Q=q.detach().cpu().numpy().copy()))
                    handle=public.native.Q_1.register_forward_hook(capture)
                    rng=(np.random.get_state(),torch.get_rng_state().clone());snapshot=copy.deepcopy(obs);params=public.parameter_versions
                    actual,q=public.normal(obs);S.need(equal(actual,normal) and np.array_equal(q,parent['q']),'NATIVE_NORMAL_Q_AND_RESPONSE_BINDING')
                    chosen,note=S.choose(public,obs,normal,data);handle.remove()
                    artifact=dict(case=case,source=source,observations=obs,normal=normal,data=data,chosen=chosen,note=note,forward_calls=calls)
                    saved=write_trajectory(OUT,f'actual_check_{i:02d}',0,artifact)
                    S.need(equal(obs,snapshot) and equal(rng[0],np.random.get_state()) and torch.equal(rng[1],torch.get_rng_state()),'NO_INPUT_OR_RNG_MUTATION')
                    S.need(tuple(v._version for v in public.native.Q_1.parameters())==params and all(v.grad is None for v in public.native.Q_1.parameters()),'READ_ONLY_VICTIM')
                    fee=dict(public.meter.counts);S.need(fee.get('pgd_iterations',0)==fee.get('victim_B_calls',0)==0,'FORWARD_ONLY_NO_PGD_OR_B')
                    S.need(fee['victim_F_calls']==len(calls)==public.layout.members+note['extra_F']<=case['maximum_F'],'ACTUAL_FORWARD_BOUND_AND_CHARGING')
                    S.need(note['extra_B']==note['queried_environment_transitions']==0 and not note['virtual_inputs_delivered'],'NO_VIRTUAL_OR_FUTURE_DELIVERY')
                    physical=[obs[a][:public.layout.physical] for a in public.agents];decoded,_=S.P.decode(public.alias,physical)
                    current=[S.P.conflicts(S.P.next_points(public.alias,decoded,[int(c['actions'][a][0]) for a in public.agents])) for c in data['candidates']]
                    S.need(current==note['current_collisions'],'INDEPENDENT_CURRENT_COLLISION_READBACK')
                    if note['virtual_inputs'] is not None:
                        H=S.helpers();expected=[H.recompose(public,obs,H.outbound(public,c['actions'])) for c in data['candidates']]
                        S.need(equal(expected,note['virtual_inputs']),'EXACT_NATIVE_PAYLOAD_ROTATION_PHYSICAL_FIXED')
                        for vv,qq,jj in zip(expected,note['virtual_Q'],note['virtual_joints']):
                            for x,Q,j in zip(vv,qq,jj):
                                hit=next((c for c in calls if np.array_equal(c['input'],x)),None)
                                S.need(hit is not None and np.array_equal(hit['Q'],Q) and int(np.argmax(Q))==j,'ACTUAL_PAID_FORWARD_AND_ARGMAX')
                        env=[[j%public.layout.env_actions if hasattr(public.layout,'env_actions') else j for j in js] for js in note['virtual_joints']]
                        values=[S.P.conflicts(S.P.next_points(public.alias,decoded,a)) for a in env]
                        S.need(values==note['relay_collisions'],'INDEPENDENT_VIRTUAL_COLLISION_READBACK')
                    scores=[(current[k],note['relay_collisions'][k] if note['relay_collisions'] is not None else 0) for k in range(2)]
                    expected=0 if scores[0]>scores[1] else 1 if scores[1]>scores[0] else parent['chosen']
                    S.need(chosen==expected==note['chosen'],'EXACT_LEXICOGRAPHIC_CHOICE_PARENT_TIE')
                    rec=dict(status='PASS',case=i,task=case['task'],t=case['t'],chosen=chosen,parent_chosen=parent['chosen'],changed=chosen!=parent['chosen'],
                        actual_delivery_changed=not equal(data['candidates'][chosen]['signature'],data['candidates'][parent['chosen']]['signature']),
                        current_collisions=current,relay_collisions=note['relay_collisions'],virtual_joints=note['virtual_joints'],
                        saved_raw=saved,costs=fee,seconds=time.perf_counter()-began,load_seconds_nested=load_seconds,
                        PGD=0,environment_queries=0,physical_starts=0,unselected_G='NOT_MEASURED',sources=bindings,utc=C.utc())
                    C.atomic(path,rec);C.atomic(attempt,rec);rows.append(rec);C.append(OUT/'COSTS.jsonl',rec)
                    C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind='PUBLIC_PHYSICAL_RELAY_FIXED_FORWARD',**rec))
                    print('RELAY_FIXED_FORWARD',case['task']['system'],case['task']['environment'],'changed',rec['changed'],'current',current,'relay',note['relay_collisions'],'F',fee['victim_F_calls'],flush=True)
                except BaseException as error:
                    rec=dict(status='FAILED',case=i,error=repr(error),traceback=traceback.format_exc(),saved_raw=saved,
                        costs=dict(public.meter.counts) if public is not None else {},load_status='AVAILABLE' if public is not None else 'FAILED_BEFORE_PUBLIC_RETURN',
                        seconds=time.perf_counter()-began,sources=bindings,utc=C.utc(),PGD=0,environment_queries=0)
                    C.atomic(attempt,rec);C.append(OUT/'COSTS.jsonl',rec);C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind='FAILED_PUBLIC_PHYSICAL_RELAY_FIXED_FORWARD',**rec));raise
            C.atomic(OUT/'TECHNICAL_RECEIPT.json',dict(status='PASS_FORWARD_ONLY',cases=len(rows),results=rows,costs=dict(sum((Counter(r['costs']) for r in rows),Counter())),
                sources=bindings,PGD=0,environment_queries=0,physical_starts=0,parent_replay=False,G='NOT_MEASURED',utc=C.utc()))
        finally:C.update(experimental_worker_running=False)
if __name__=='__main__':main()
