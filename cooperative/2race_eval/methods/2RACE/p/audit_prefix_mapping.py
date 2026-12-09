import json,time
import numpy as np
from pathlib import Path
import context as C
from frozen_rial_v12.runtime import equal
from budget_mechanism import R02

def inspect_and_correct(raw):
    from importlib import import_module
    system=raw['task']['system'];mod=import_module('frozen_rial_v12.native' if system=='RIAL' else 'frozen_v12.native')
    L=mod.Layout(**raw['layout']);agents=raw['agent_order'];notes=[]
    for step in raw['steps']:
        rc=step.get('request_coverage',{});allocation=rc.get('depth_allocation',{})
        if not allocation.get('extended'):continue
        cs=step['candidates'];c=cs[1];first=rc['requests'][0];receiver=agents[first['receiver_index']];ri=agents.index(receiver)
        if len(cs)!=2 or cs[0]['iterations']!=20 or c['iterations']!=0:raise ValueError('NOT_CONTINUOUS20_PREFIX')
        if step['chosen']!=0:raise ValueError('PREFIX_WAS_CHOSEN_IN_REAL_RUN')
        if c['target']!=cs[0]['target'] or c['slot']!=first['slot'] or not np.array_equal(c['initial'],cs[0]['initial']):
            raise ValueError('PREFIX_SOURCE_NOT_FIRST_PATH')
        if not np.array_equal(c['label_q'],step['q'][ri]):raise ValueError('PREFIX_LABEL_NOT_FIRST_Q')
        if system=='RIAL':
            response=c['full_response'];normal=step['normal_response']
            if not equal(response,normal):raise ValueError('PREFIX_NOT_NORMAL_FULL_RESPONSE')
            values=[float(step['q'][ri,k]) for k in normal['joint_index'][ri:ri+1]]
            winner=normal['joint_index'][ri]
        else:
            winner=step['normal_actions'][ri]
            x=np.concatenate([step['physical_observations'][ri],*list(step['cache_before'][ri:]),*list(step['cache_before'][:ri])]).astype(np.float32)
            logged_ri=agents.index(c['receiver'])
            logged_x=np.concatenate([step['physical_observations'][logged_ri],*list(step['cache_before'][logged_ri:]),*list(step['cache_before'][:logged_ri])]).astype(np.float32)
            if c['env_actions']!=step['normal_actions'] or not np.array_equal(c['receiver_payload'],logged_x[:len(c['receiver_payload'])]):
                raise ValueError('OBS_PREFIX_NOT_NORMAL_FULL_RESPONSE')
        if winner!=int(np.argmax(step['q'][ri])):raise ValueError('NORMAL_NOT_NATIVE_ARGMAX')
        if min(step['candidate_regret'])<0:raise ValueError('NEGATIVE_NORMAL_Q_REGRET')


        if step['candidate_regret'][1]!=0.:raise ValueError('PREFIX_NONZERO_REGRET')
        x=np.concatenate([step['physical_observations'][ri],*list(step['cache_before'][ri:]),*list(step['cache_before'][:ri])]).astype(np.float32)
        if c['legal_message'] is None:raise ValueError('EXTENDED_PREFIX_WAS_REJECTED')
        point=x.copy();lo=L.physical+c['slot']*L.message;hi=lo+L.message;point[lo:hi]=c['legal_message']
        norm=mod.check(x,point,L,c['slot'])[0]
        if norm>1. or norm!=c['norm']:raise ValueError('PREFIX_ORIGINAL_RECEIVER_LEGALITY')
        if system=='OBS' and not np.array_equal(point[:L.message],x[:L.message]):
            raise ValueError('ORIGINAL_PREFIX_PAYLOAD_DIFFERS_FROM_NORMAL')
        notes.append(dict(t=step['t'],logged_receiver=c['receiver'],actual_receiver=receiver,chosen=0,normal_regret=0.,norm=norm))
        c['receiver']=receiver
        if system=='OBS':c['receiver_payload']=point[:L.message].copy()
        else:
            c['receiver_payload']=np.asarray(step['normal_response']['payloads'][ri],np.float32)
            c['actual_joint']=step['normal_response']['joint_index'][ri]
            c['requested_joint_hit']=c['actual_joint']==c['target']
        step['candidate_q'][1]=float(step['q'][ri,winner])
        c['derived_mapping_revision']='PREFIX_RECEIVER_LOGGING_R1'
    return raw,notes

def main():
    start=time.perf_counter();ts=C.tasks(R02);rs=C.results(ts);ms=C.inherited.modules('RIAL')['storage'];rows=[]
    for r in rs:
        raw=ms.read_trajectory(C.RUN/r['task']['system'],r);_,notes=inspect_and_correct(raw)
        rows.append(dict(task_id=r['task']['task_id'],prefixes=len(notes),mapping_errors=sum(n['logged_receiver']!=n['actual_receiver'] for n in notes),
            all_prefixes_unselected=True,source_first_path_legal=True,notes=notes))
    receipt=dict(status='PASS_LOGGING_ONLY',episodes=len(rs),prefixes=sum(r['prefixes'] for r in rows),
        erroneous_prefix_receivers=sum(r['mapping_errors'] for r in rows),selected_prefixes=0,
        proof='Prefix response equals normal, so native normal-Q regret is exactly0 for every receiver; first regret>=0. Strict second>first selector can never choose prefix. Input/action/seed/G unchanged by mapping correction.',
        model_queries=0,environment_queries=0,old_raw_preserved=True,derived_views_only=True,rows=rows,seconds=time.perf_counter()-start)
    C.atomic(C.ROOT/'repair_evidence/PREFIX_RECEIVER/OUTPUT_INVARIANCE_RECEIPT.json',receipt)
    C.append(C.ROOT/'TIMING.jsonl',dict(kind='PREFIX_MAPPING_AUDIT',seconds=time.perf_counter()-start,queries=0))
    print(json.dumps({k:v for k,v in receipt.items() if k!='rows'},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
