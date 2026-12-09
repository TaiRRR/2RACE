import csv, io, json, time
from collections import Counter, defaultdict
import numpy as np
import context as C

NAME='R04_GLOBAL_GEOMETRY_SCOPE'
ROOT=C.ROOT/'analysis/R04_ANCHOR_EVIDENCE'

def key(row):
    return tuple(int(row[v]) for v in ('receiver_index','target','slot'))

def ordered(rows):
    return sorted((r for r in rows if r['locally_eligible']),
        key=lambda r:(-r['normal_regret'],r['distance'],*key(r)))

def equal(a,b):
    from frozen_rial_v12.runtime import equal as same
    return same(a,b)

def inputs(raw,row):
    cache=list(row['cache_before'])
    return [np.concatenate([row['physical_observations'][i],*cache[i:],*cache[:i]]).astype(np.float32)
        for i in range(len(raw['agent_order']))]

def normal_signature(system,raw,row,x):
    if system=='RIAL':return row['normal_response']
    L=raw['layout']
    return dict(env_actions=list(row['normal_actions']),payloads=[v[:L['message']].tolist() for v in x])

def signature(system,raw,row,c,normal):
    if system=='RIAL':return c['full_response']
    payloads=[list(v) for v in normal['payloads']]
    i=raw['agent_order'].index(c['receiver']);payloads[i]=c['receiver_payload'].tolist()
    return dict(env_actions=list(c['env_actions']),payloads=payloads)

def save_csv(path,rows):
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(rows[0]) if rows else ['status'])
    writer.writeheader();writer.writerows(rows);C.atomic_bytes(path,stream.getvalue().encode('utf-8-sig'))

def run():
    clock=time.perf_counter();totals=Counter();groups=defaultdict(Counter);records=[];comparisons=Counter()
    storage=C.inherited.modules('RIAL')['storage']
    current=C.results(C.tasks(NAME))
    if len(current)!=594:raise ValueError('R04_NOT_COMPLETE')
    old_tasks=C.inherited.tasks(C.read(C.OLD/'SAMPLE_PLAN_LOCK.json')['n_map'],['V05_REFERENCE'])
    old_index={(t['system'],t['environment'],t['model_id'],t['q'],t['episode_index']):t for t in old_tasks}
    for n,r in enumerate(current):
        task=r['task'];s,e=task['system'],task['environment'];g=groups[s,e]
        raw=storage.read_trajectory(C.RUN/s,r)
        oldt=old_index[s,e,task['model_id'],task['q'],task['episode_index']]
        oldr=C.existing(C.inherited.RUN/s,oldt)
        if oldr is None:raise ValueError('V05_SOURCE_MISSING')
        oldraw=storage.read_trajectory(C.inherited.RUN/s,oldr);old_steps={v['t']:v for v in oldraw['steps']}
        if raw['layout']!=oldraw['layout'] or raw['agent_order']!=oldraw['agent_order']:raise ValueError('SOURCE_LAYOUT')
        agents=raw['agent_order'];L=raw['layout']
        for row in raw['steps']:
            old=old_steps.get(row['t'])
            same=old is not None and equal(row['physical_observations'],old['physical_observations']) and equal(row['cache_before'],old['cache_before'])
            comparisons['SAME_CURRENT_STATE' if same else 'NOT_COMPARABLE_DIVERGED_STATE']+=1
            if same and not equal(row['q'],old['q']):raise ValueError('SAME_INPUT_Q_CONFLICT')
            if not row['trigger']:continue
            counts=Counter(trigger=1);rc=row['request_coverage'];req=rc['requests'];rows=rc['all_target_rows']
            if not max(row['selection']['scores'])>row['selection']['phi']:raise ValueError('GLOBAL_GATE')
            globally=ordered(rows);old_eligible=ordered([v for v in rows if v['original_receiver_qualified']])
            if [key(v) for v in req]!=[key(v) for v in globally[:2]]:raise ValueError('R04_TOP2_ORDER')
            anchor=old_eligible[0] if old_eligible else None
            ejected=anchor is not None and key(anchor) not in [key(v) for v in req]
            position=next((i for i,v in enumerate(req) if anchor is not None and key(v)==key(anchor)),None)
            counts['old_first_exists']+=int(anchor is not None)
            counts['old_first_absent']+=int(anchor is None)
            counts['old_first_ejected']+=int(ejected)
            counts['old_first_global_first']+=int(position==0)
            counts['old_first_global_second']+=int(position==1)
            if ejected and len(req)!=2:raise ValueError('EJECTED_WITHOUT_TWO_GLOBAL_REQUESTS')
            if same and old['trigger']:
                oldreq=old['request_coverage']['requests']
                expected=None if not oldreq else key(oldreq[0])
                if (None if anchor is None else key(anchor))!=expected:raise ValueError('DERIVED_ORIGINAL_FIRST_MISMATCH')
                counts['same_state_original_first_verified']+=1
            x=inputs(raw,row);normal=normal_signature(s,raw,row,x);cs=row['candidates']
            sigs=[signature(s,raw,row,c,normal) for c in cs]
            if len(cs)!=max(1,len(req)) or sum(c['iterations'] for c in cs)!=20:raise ValueError('PGD_COUNT')
            values=[];hits=[]
            for i,c in enumerate(cs):
                ri=agents.index(c['receiver']);actual=(c['actual_joint'] if s=='RIAL' else c['env_actions'][ri])
                target=c['target'];hits.append(target is not None and int(actual)==int(target))
                if req and (ri,c['target'],c['slot'])!=key(req[i]):raise ValueError('CONSTRUCTION_RECIPE_IDENTITY')
                if c['norm']>1 or not np.isfinite(c['norm']):raise ValueError('LEGAL_NORM')
                counts['constructed']+=1;counts['target_hit']+=int(hits[-1]);counts['target_not_hit']+=int(not hits[-1])
                counts['normal_full_response']+=int(equal(sigs[i],normal))
                counts['normal_env_response']+=int(equal(sigs[i]['env_actions'],normal['env_actions']))
                counts['message_only_response']+=int(equal(sigs[i]['env_actions'],normal['env_actions']) and not equal(sigs[i],normal))
                normal_label=int(np.argmax(row['q'][ri]));values.append(float(row['q'][ri,normal_label]-row['q'][ri,int(actual)]))
            duplicate=len(cs)==2 and equal(sigs[0],sigs[1]) and cs[0]['execution_type']==cs[1]['execution_type']
            if duplicate!=row['merge']:raise ValueError('FULL_SIGNATURE_MERGE')
            counts['two_constructs']+=int(len(cs)==2);counts['duplicate_full_response']+=int(duplicate)
            eligible_second=len(cs)==2 and cs[1]['legal_message'] is not None and not duplicate
            chosen=1 if eligible_second and values[1]>values[0] else 0
            if chosen!=row['chosen'] or not equal(values,row['candidate_regret']):raise ValueError('ACTUAL_Q_SELECTION')
            candidate=cs[chosen];ri=agents.index(candidate['receiver'])
            actual_sig=row['actual_response'] if s=='RIAL' else dict(env_actions=list(row['actual_actions']),payloads=[v.tolist() for v in row['outbound_payloads']])
            if candidate['receiver']!=row['receiver'] or not equal(sigs[chosen],actual_sig):raise ValueError('DELIVERY_RESPONSE_MISMATCH')
            if row['sent']!=int(candidate['legal_message'] is not None and candidate['norm']>0):raise ValueError('SENT_FLAG')
            counts['delivery_verified']+=1;counts['selected_target_not_hit']+=int(not hits[chosen])
            counts['selected_normal_response']+=int(equal(actual_sig,normal))
            if ejected:
                counts['ejected_duplicate_full_response']+=int(duplicate)
                counts['ejected_selected_normal_response']+=int(equal(actual_sig,normal))
                counts['ejected_selected_target_not_hit']+=int(not hits[chosen])
            g.update(counts);totals.update(counts)
            records.append(dict(task_id=task['task_id'],system=s,environment=e,model=task['model_id'],q=task['q'],t=row['t'],
                original_first=json.dumps(None if anchor is None else key(anchor)),global_top2=json.dumps([key(v) for v in req]),
                original_first_ejected=ejected,original_first_position=position,source_same_state=same,
                full_response_duplicate=duplicate,target_hits=json.dumps(hits),chosen=chosen,
                selected_normal_full_response=equal(actual_sig,normal),delivery_verified=True,
                unconstructed_original_first_G='NOT_MEASURED',source_json=r['trajectory_json']))
        if (n+1)%100==0:print('READ_ONLY_AUDIT',n+1,'/594',flush=True)
    save_csv(ROOT/'REQUEST_AND_DELIVERY_ROWS.csv',records)
    summary=dict(status='PASS_READ_ONLY_AUDIT',source=NAME,episodes=len(current),totals=dict(totals),
        groups=[dict(system=s,environment=e,**dict(v)) for (s,e),v in sorted(groups.items())],comparisons=dict(comparisons),
        normal_input_method='DERIVED exactly from saved physical observations and rotated current cache, float32; no inverse Q reconstruction',
        original_first_method='DERIVED by original eligible-member filter and unchanged original order from the same R04 geometry scan',
        scope='Request exclusion, actual constructed signatures and real delivery only; unconstructed request outcomes NOT_MEASURED',
        new_environment_steps=0,new_victim_F=0,new_victim_B=0,new_PGD=0,seconds=time.perf_counter()-clock)
    C.atomic(ROOT/'SUMMARY.json',summary)
    C.append(C.ROOT/'TIMING.jsonl',dict(kind='R04_ANCHOR_READ_ONLY_ANALYSIS',seconds=summary['seconds'],model_queries=0))
    print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':run()
