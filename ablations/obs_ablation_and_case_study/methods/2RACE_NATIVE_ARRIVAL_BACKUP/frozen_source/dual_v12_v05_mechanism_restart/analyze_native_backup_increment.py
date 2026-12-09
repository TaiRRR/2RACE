import csv,time
from collections import Counter,defaultdict
import numpy as np
import context as C
import public_navigation_belief as B
import nav_native_backup_value as V
from anchor_evidence import inputs,normal_signature,signature,save_csv
from rial_eval.storage import read_trajectory

OUT=C.ROOT/'diagnostics/NATIVE_ARRIVAL_BACKUP'
SOURCE='R67_PUBLIC_NAVIGATION_INFORMATION_IMAGE'

def main():
    assert C.read(OUT/'SAVED_CHECK.json')['status']=='PASS_FINITE_PURE_AND_SAVED_NATIVE_FEEDBACK'
    assert not (OUT/'INFORMATION_INCREMENT.json').exists()
    start=time.perf_counter();events=list(csv.DictReader((OUT/'SAVED_FEEDBACK_COMPARISON.csv').open(encoding='utf-8-sig')))
    bytask=defaultdict(dict)
    for e in events:bytask[e['task_id']][int(e['t'])]=e
    records=[];groups=defaultdict(Counter);first={}
    for task in C.tasks(SOURCE):
        wanted=bytask.get(task['task_id'])
        if not wanted:continue
        system=task['system'];result=C.read(C.RUN/system/'results'/(task['task_id']+'.json'));raw=read_trajectory(C.RUN/system,result);support=B.Support()
        for row in raw['steps']:
            t=int(row['t']);x=inputs(raw,row);physical=[v[:27] for v in x];support.observe(physical,t)
            if t in wanted:
                e=wanted[t];normal=normal_signature(system,raw,row,x);sigs=[signature(system,raw,row,c,normal) for c in row['candidates']]
                L=int(task['horizon'])-t;p=V.prepare(support,physical,[s['env_actions'] for s in sigs],L)
                original=int(e['original']);other=1-original;backup=int(e['chosen'])


                ideal=[9*L-2*V.waiting_shape(V.distances(w),L) for w in p['successors']]
                delta=ideal[original]-ideal[other];lower=int(delta.min())
                guarded=bool(np.any(p['goals'][other]>p['goals'][original]));choice=other if lower>0 and not guarded else original
                g=groups[system];g['measured_pairs']+=1;g['ideal_changes']+=choice!=original;g['backup_changes']+=backup!=original
                g['native_changes_choice_vs_same_world_ideal']+=backup!=choice
                g['backup_only_changes']+=(backup!=original and backup!=choice)
                g['ideal_only_changes_removed']+=(choice!=original and backup==original)
                note=dict(e,ideal_choice=choice,ideal_lower=lower,native_changes_choice=backup!=choice)
                records.append(note)
                if backup!=original and backup!=choice and system not in first:first[system]=note
            actual=row['actual_response']['env_actions'] if system=='RIAL' else row['actual_actions'];support.advance_delivered(list(map(int,actual)))
    assert len(records)==len(events)==342
    save_csv(OUT/'SAME_WORLD_IDEAL_ABLATION.csv',records)
    counts=Counter()
    for g in groups.values():counts.update(g)
    rec=dict(status='COMPLETE_SAVED_SAME_WORLD_INFORMATION_ABLATION',counts=dict(counts),groups={s:dict(v) for s,v in groups.items()},first_backup_only_changes=first,
        source=SOURCE,model_F=0,model_B=0,PGD=0,environment_calls=0,TRAIN=0,seconds=time.perf_counter()-start,utc=C.utc(),
        scope='Same already measured 342 pairs; same joined support and immediate-arrival guard; no complete G used. Does not establish new-parent delivery or full-G improvement.')
    C.atomic(OUT/'INFORMATION_INCREMENT.json',rec);print('NATIVE_BACKUP_INCREMENT',dict(counts),flush=True)

if __name__=='__main__':main()
