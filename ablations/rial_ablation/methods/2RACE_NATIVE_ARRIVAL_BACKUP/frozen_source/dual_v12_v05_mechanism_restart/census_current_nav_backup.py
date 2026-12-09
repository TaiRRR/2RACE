import hashlib,json,time,traceback
from collections import Counter,defaultdict
import numpy as np
import context as C
import public_navigation_belief as B
import nav_native_backup_value as V
from anchor_evidence import inputs,normal_signature,signature,save_csv
from rial_eval.storage import read_trajectory

OUT=C.ROOT/'diagnostics/NATIVE_ARRIVAL_BACKUP';PARENT='R100_PAID_EFFECT_COST_CONSISTENCY'

def main():
    assert not (OUT/'CURRENT_PARENT_SAVED_CHECK.json').exists()
    assert C.read(C.ROOT/'analysis'/PARENT/'COMPLETION_CLOSEOUT.json')['valid_commits']==594
    start=time.perf_counter();cache={};sources={};counts=Counter();groups=defaultdict(Counter);first={};events=[]
    tasks=[t for t in C.tasks(PARENT) if t['environment']=='Nav'];assert len(tasks)==108
    C.atomic(OUT/'CURRENT_PARENT_SAVED_PLAN.json',dict(parent=PARENT,episodes=108,
        rule='Two finite reads of existing Nav108. Reuse normal Q only at byte-identical full FP32 input, same member and exact result.source model record. Never infer missing Q. No G or WIN used; first strict change per system in original task/time order.',
        deployment='Offline lookup is not imported by the online selector, which makes its declared bounded native calls on public derived inputs.',
        model_F=0,model_B=0,PGD=0,environment_calls=0,TRAIN=0,utc=C.utc()))
    try:
        for task in tasks:
            system=task['system'];r=C.read(C.RUN/system/'results'/(task['task_id']+'.json'));raw=read_trajectory(C.RUN/system,r)
            binding=(system,json.dumps(r['source'],sort_keys=True,separators=(',',':')));sources[task['task_id']]=binding
            for row in raw['steps']:
                for i,(x,q) in enumerate(zip(inputs(raw,row),row['q'])):
                    assert x.dtype==q.dtype==np.float32
                    key=(binding,i,x.tobytes());old=cache.get(key)
                    if old is not None:assert np.array_equal(old[0],q),'EXACT_SOURCE_INPUT_Q_CONFLICT'
                    else:cache[key]=(q.copy(),dict(task_id=task['task_id'],t=int(row['t']),member=i))
                    counts['logged_normal_Q_entries']+=1
        counts['unique_exact_Q_entries']=len(cache)
        for task in tasks:
            system=task['system'];g=groups[system];g['episodes']+=1;r=C.read(C.RUN/system/'results'/(task['task_id']+'.json'));raw=read_trajectory(C.RUN/system,r);support=B.Support();binding=sources[task['task_id']]
            for row in raw['steps']:
                t=int(row['t']);x=inputs(raw,row);physical=[v[:27] for v in x];support.observe(physical,t);g['steps']+=1;cs=row['candidates'];L=int(task['horizon'])-t
                eligible=row['trigger'] and row['two_choice'] and not row['merge'] and len(cs)==2 and all(c['legal_message'] is not None for c in cs) and L>=2
                if eligible:
                    g['eligible_pairs']+=1;normal=normal_signature(system,raw,row,x);sigs=[signature(system,raw,row,c,normal) for c in cs]
                    p=V.prepare(support,physical,[s['env_actions'] for s in sigs],L);original=int(row['chosen']);other=1-original
                    if np.any(p['goals'][other]>p['goals'][original]):g['immediate_guard']+=1
                    elif not p['sufficient']:g['ambiguous_complete_image']+=1
                    else:
                        g['complete_images_and_guard']+=1;qq=[];evidence=[]
                        for physical_next,sig in zip(p['views'],sigs):
                            msg=[np.asarray(z,np.float32) for z in sig['payloads']];branch=[]
                            for i in range(3):
                                xx=np.concatenate([physical_next[i],*msg[i:],*msg[:i]]).astype(np.float32)
                                hit=cache.get((binding,i,xx.tobytes()));branch.append(None if hit is None else hit[0])
                                evidence.append(None if hit is None else hit[1])
                            qq.append(branch)
                        if any(q is None for branch in qq for q in branch):g['NOT_MEASURED_REQUIRED_Q']+=1
                        else:
                            g['all_required_Q_already_logged']+=1;joints=[np.argmax(np.stack(branch),axis=1).astype(np.int64).tolist() for branch in qq]
                            chosen,note=V.choose(p,joints,original);g['strict_changes']+=note['changed']
                            ideal=[9*L-2*V.waiting_shape(V.distances(w),L) for w in p['successors']];ideal_choice=other if int((ideal[original]-ideal[other]).min())>0 else original
                            g['backup_change_distinct_from_same_world_ideal']+=note['changed'] and chosen!=ideal_choice
                            event=dict(task_id=task['task_id'],system=system,t=t,old=original,new=chosen,changed=note['changed'],lower=note['lower'],upper=note['upper'],ideal_choice=ideal_choice,worlds=len(p['worlds']),reason=note['reason'])
                            events.append(event)
                            if note['changed'] and chosen!=ideal_choice and system not in first:
                                first[system]=dict(task=task,actual_t=t,expected_choice=chosen,source_model=r['source'],Q_evidence=evidence,
                                    original_seeds=raw['random_plan']['search'][t],source_bindings=[dict(path=str(C.RUN/system/r[k]),sha256=hashlib.sha256((C.RUN/system/r[k]).read_bytes()).hexdigest()) for k in ('trajectory_json','trajectory_arrays')],
                                    selection='First strict backup-only change from complete saved exact-input Q; no G/WIN selection. Both real R100 constructions remain source witnesses.')
                actual=row['actual_response']['env_actions'] if system=='RIAL' else row['actual_actions'];support.advance_delivered(list(map(int,actual)))
        for g in groups.values():counts.update(g)
        save_csv(OUT/'CURRENT_PARENT_SAVED_CHOICES.csv',events)
        C.atomic(OUT/'CURRENT_PARENT_SAVED_CHECK.json',dict(status='COMPLETE_SAVED_CURRENT_NAV108',parent=PARENT,counts=dict(counts),groups={s:dict(g) for s,g in groups.items()},first=first,
            model_F=0,model_B=0,PGD=0,environment_calls=0,TRAIN=0,seconds=time.perf_counter()-start,utc=C.utc(),
            limitation='Only already observed Q at exact public derived input with identical frozen source. Missing Q unmeasured. New delivery/full G not measured; offline cache not deployed.'))
        print('CURRENT_NAV_BACKUP_SAVED',dict(counts),'first',[(s,v['actual_t']) for s,v in first.items()],flush=True)
    except BaseException as exc:
        C.atomic(OUT/'CURRENT_PARENT_SAVED_FAILURE.json',dict(error=repr(exc),traceback=traceback.format_exc(),seconds=time.perf_counter()-start,model_F=0,model_B=0,environment_calls=0,utc=C.utc()));raise

if __name__=='__main__':main()
