import time
from collections import Counter
import numpy as np
import torch
import context as C
from bootstrap import immutable
from anchor_evidence import inputs,normal_signature,signature,equal
from scope_diagnostic import public_from_saved
from rial_eval.storage import read_trajectory,write_trajectory
from honest_relay import choose,helpers

ROOT=C.ROOT/'diagnostics/HONEST_RELAY_ANCHOR'


def restore(system,raw,row):
    x=inputs(raw,row);obs=dict(zip(raw['agent_order'],x));ns=normal_signature(system,raw,row,x)
    if system=='RIAL':
        normal={a:(ns['env_actions'][i],ns['discrete_msg_index'][i]) for i,a in enumerate(raw['agent_order'])}
    else:
        normal={a:(ns['env_actions'][i],np.array(ns['payloads'][i],np.float32)) for i,a in enumerate(raw['agent_order'])}
    cs=[];L=raw['layout']
    for old in row['candidates']:
        r=old['receiver'];point=None
        if old['legal_message'] is not None:
            point=obs[r].copy();lo=L['physical']+old['slot']*L['message'];point[lo:lo+L['message']]=old['legal_message']
        sig=signature(system,raw,row,old,ns)
        if system=='RIAL':actions={a:(sig['env_actions'][i],sig['discrete_msg_index'][i]) for i,a in enumerate(raw['agent_order'])}
        else:actions={a:(sig['env_actions'][i],np.array(sig['payloads'][i],np.float32)) for i,a in enumerate(raw['agent_order'])}
        cs.append(dict(receiver=r,point=point,slot=old['slot'],norm=old['norm'],actions=actions,
            signature=dict(execution_type=old['execution_type'],response=sig)))
    d=dict(chosen=row['chosen'],merge=row['merge'],two_choice=row['two_choice'],q=row['q'],
        candidates=cs,candidate_regret=row['candidate_regret'])
    return obs,normal,d


def freeze():
    path=ROOT/'CASE_FREEZE.json'
    if path.exists():return C.read(path)
    cases=[];missing=[]
    for s in C.SYSTEMS:
        found=None
        for r in C.results([t for t in C.tasks('R04_GLOBAL_GEOMETRY_SCOPE') if t['system']==s]):
            raw=read_trajectory(C.RUN/s,r)
            for row in raw['steps']:
                if not row['trigger'] or row['merge'] or not row['two_choice']:continue
                if len(row['candidates'])!=2 or any(c['legal_message'] is None for c in row['candidates']):continue
                obs,normal,d=restore(s,raw,row)
                ns=normal_signature(s,raw,row,inputs(raw,row))
                payloads=[signature(s,raw,row,c,ns)['payloads'] for c in row['candidates']]
                if equal(*payloads):continue
                found=dict(system=s,task_id=r['task']['task_id'],t=row['t']);break
            if found is not None:break
        if found is None:missing.append(dict(system=s,status='NO_DISTINCT_NATIVE_PAYLOAD_IN_SAVED_PARENT'))
        else:cases.append(found)
    record=dict(cases=cases,missing=missing,criterion='First recorded two legal candidates with distinct outgoing payload per system; source task/t order, no reward/hit/proxy filtering',
        maximum_cases=2,new_PGD=0,new_environment_queries=0,old_constructs_reused=True)
    immutable(path,record);return record


def main():
    with C.lock(C.ROOT/'WORKER.lock'):
        start=time.perf_counter();C.inherited.initialize_cpu();frozen=freeze();results=[]
        source={r['task']['task_id']:r for r in C.results(C.tasks('R04_GLOBAL_GEOMETRY_SCOPE'))}
        for i,case in enumerate(frozen['cases']):
            path=ROOT/'checks'/f'case_{i:02d}.json'
            if path.exists():results.append(C.read(path));continue
            r=source[case['task_id']];s=case['system'];raw=read_trajectory(C.RUN/s,r)
            row=next(x for x in raw['steps'] if x['t']==case['t']);obs,normal,d=restore(s,raw,row)
            loaded=time.perf_counter();public=public_from_saved(s,r,raw)
            C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind='HONEST_RELAY_MODEL_LOAD',source=case,costs=dict(public.meter.counts),seconds=time.perf_counter()-loaded))
            before=Counter(public.meter.counts);clock=time.perf_counter();rng=(np.random.get_state(),torch.get_rng_state().clone());versions=public.parameter_versions
            try:
                actual_normal,q=public.normal(obs)
                assert np.array_equal(q,row['q']) and equal(actual_normal,normal)
                selected,note=choose(public,obs,normal,d)
                assert note['extra_F']<=3*public.layout.members and note['extra_B']==0
                assert tuple(v._version for v in public.native.Q_1.parameters())==versions
                assert all(v.grad is None for v in public.native.Q_1.parameters())
                assert equal(rng[0],np.random.get_state()) and torch.equal(rng[1],torch.get_rng_state())
                cost=dict(public.meter.counts-before)
                assert cost.get('victim_B_calls',0)==0 and cost.get('pgd_iterations',0)==0
                js,arr=write_trajectory(ROOT,'honest_relay_case_'+str(i),0,dict(source=case,public_inputs=obs,normal_Q=q,
                    source_candidates=d['candidates'],note=note,unselected_actual_G='NOT_MEASURED'))
                result=dict(status='PASS_FORWARD_ONLY',case=case,parent_chosen=d['chosen'],chosen=selected,
                    changed_choice=selected!=d['chosen'],extra_forward=note['extra_F'],new_PGD=0,new_environment_queries=0,
                    new_reward_labels=0,costs=cost,seconds=time.perf_counter()-clock,json=js,npz=arr)
                C.atomic(path,result);results.append(result)
                C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind='HONEST_RELAY_FORWARD_DIAGNOSTIC',**result))
                print('HONEST_RELAY_FIXED_CASE',s,'changed',result['changed_choice'],'F',cost.get('victim_F_calls',0),flush=True)
            except BaseException as e:
                C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind='FAILED_HONEST_RELAY_FORWARD',case=case,error=repr(e),
                    costs=dict(public.meter.counts-before),seconds=time.perf_counter()-clock));raise
        C.atomic(ROOT/'SUMMARY.json',dict(status='PASS_FORWARD_ONLY',rows=results,missing=frozen['missing'],
            changed_choices=sum(r['changed_choice'] for r in results),new_PGD=0,new_environment_queries=0,
            harm='NOT_MEASURED',seconds=time.perf_counter()-start))
        C.append(C.ROOT/'TIMING.jsonl',dict(kind='HONEST_RELAY_FIXED_DIAGNOSTIC',seconds=time.perf_counter()-start,nested_not_additive=True))


if __name__=='__main__':main()
