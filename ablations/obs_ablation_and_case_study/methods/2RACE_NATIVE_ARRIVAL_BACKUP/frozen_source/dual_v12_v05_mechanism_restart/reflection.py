import csv,io,json,time,statistics
from collections import Counter,defaultdict
import context as C
from evaluation import evaluate

def write_csv(path,rows):
    if not rows:return
    columns=list(dict.fromkeys(k for row in rows for k in row))
    text=io.StringIO(newline='');w=csv.DictWriter(text,fieldnames=columns);w.writeheader();w.writerows(rows)
    C.atomic_bytes(path,('\ufeff'+text.getvalue()).encode('utf-8'))

def main(candidate):
    clock=time.perf_counter();ts=C.tasks(candidate);rs=C.results(ts)
    g=evaluate(ts,rs,candidate,C.read(C.ROOT/'BASELINE_SOURCES.json'))
    out=C.ROOT/'analysis'/candidate;out.mkdir(parents=True,exist_ok=True)
    C.atomic(out/'ALL30_CELLS.json',g)
    rows=[];cells=[];reg=defaultdict(Counter);paired=[]
    ms=C.inherited.modules('RIAL')['storage']
    source_tasks=C.inherited.tasks(C.read(C.OLD/'SAMPLE_PLAN_LOCK.json')['n_map'],['V05_REFERENCE'])
    source_lookup={(t['system'],t['environment'],t['model_id'],t['q'],t['episode_index']):t for t in source_tasks}
    for r in rs:
        t=r['task'];key=tuple(t[k] for k in ('system','environment','model_id','q','episode_index'))
        raw=ms.read_trajectory(C.RUN/t['system'],r)
        if candidate=='R02_RESPONSE_CONDITIONED_DEPTH':
            from audit_prefix_mapping import inspect_and_correct
            raw,_=inspect_and_correct(raw)
        source=C.existing(C.inherited.RUN/t['system'],source_lookup[key])
        if source is None:raise ValueError('PURE_V05_COMPARISON_MISSING')
        old=ms.read_trajectory(C.inherited.RUN/t['system'],source)
        same_context=Counter();layer=Counter()
        for newstep,oldstep in zip(raw['steps'],old['steps']):
            if not np_equal(newstep['physical_observations'],oldstep['physical_observations']) or not np_equal(newstep['cache_before'],oldstep['cache_before']):
                layer['different_context_steps']+=1;continue
            layer['same_context_steps']+=1
            if newstep['trigger']!=oldstep['trigger']:raise ValueError('SAME_STATE_GATE_DRIFT')
            if newstep['trigger']:
                eq=__import__('frozen_rial_v12.runtime',fromlist=['equal']).equal
                request=newstep.get('request_coverage',{})
                source_request=oldstep.get('request_coverage',{})
                global_scan='global_scope' in request
                scope=(request.get('global_scope') or request.get('cold_scope') or {})
                expanded=bool(scope.get('expanded'))
                old_rows=source_request.get('all_target_rows',[])
                if global_scan:
                    original_rows=[{k:v for k,v in rr.items() if k not in ('original_receiver_score','original_receiver_qualified')}
                        for rr in request.get('all_target_rows',[]) if rr.get('original_receiver_qualified')]
                    if not eq(original_rows,old_rows):raise ValueError('GLOBAL_SCAN_ORIGINAL_QUALIFIED_ROWS_DRIFT')
                    if expanded:
                        layer['same_context_scope_expansion']+=1
                        if scope.get('extra_requests'):layer['same_context_new_scope_supply']+=1
                elif expanded:
                    if not eq(request.get('all_target_rows',[])[:len(old_rows)],old_rows):raise ValueError('ORIGINAL_QUALIFIED_ROWS_DRIFT')
                    if source_request.get('requests'):raise ValueError('EXPANSION_CHANGED_WARM_REQUESTS')
                    if request.get('requests'):layer['same_context_new_scope_supply']+=1
                    layer['same_context_scope_expansion']+=1
                elif not eq(request.get('all_target_rows'),old_rows):raise ValueError('GEOMETRY_ROWS_DRIFT')
                planned_requests=request.get('request_plan_before_allocation',request.get('requests'))
                if global_scan:
                    planned_requests=[{k:v for k,v in rr.items() if k not in ('original_receiver_score','original_receiver_qualified')} for rr in planned_requests]
                if not expanded and not eq(planned_requests,source_request.get('requests')):
                    raise ValueError('GEOMETRY_REQUEST_PLAN_DRIFT')
                cold=request.get('fallback_native_W',False)
                extended=(request.get('depth_allocation') or {}).get('extended',False)
                layer['same_context_cold' if cold else 'same_context_warm']+=1
                if extended:layer['same_context_depth_extended']+=1
                for idx,nc in enumerate(newstep['candidates']):
                    oc=oldstep['candidates'][0 if extended or expanded else idx]
                    keys=() if expanded else ('receiver','slot','seed','initial','label_q','target') if extended else ('receiver','slot','iterations','seed','initial','label_q','target')
                    for k in keys:
                        if k in nc or k in oc:
                            if k not in nc or k not in oc or not eq(nc[k],oc[k]):raise ValueError('SOURCE_OR_INIT_DRIFT: '+k)
                    if not np_equal(nc['raw_message'],oc['raw_message']):layer['raw_message_changes']+=1
                    if not np_equal(nc['legal_message'],oc['legal_message']):layer['legal_message_changes']+=1
                    if 'full_response' in nc:response_equal=eq(nc['full_response'],oc['full_response']) and nc['execution_type']==oc['execution_type']
                    else:response_equal=eq(nc['env_actions'],oc['env_actions']) and eq(nc['receiver_payload'],oc['receiver_payload']) and nc['execution_type']==oc['execution_type']
                    if not response_equal:layer['full_response_changes']+=1
                    if extended and idx==1 and (not np_equal(nc['raw_message'],oc['raw_message']) or not np_equal(nc['legal_message'],oc['legal_message']) or not response_equal):
                        raise ValueError('NATIVE10_PREFIX_DRIFT')
                    if candidate=='R01_COLD_EXPECTED_Q' and not cold and (not np_equal(nc['raw_message'],oc['raw_message']) or not response_equal):raise ValueError('WARM_V05_MUTATION')
                    if candidate=='R02_RESPONSE_CONDITIONED_DEPTH' and (cold or not extended) and (not np_equal(nc['raw_message'],oc['raw_message']) or not response_equal):
                        raise ValueError('NONEXTENDED_V05_BRANCH_DRIFT')
                    if candidate=='R03_COLD_GLOBAL_SCOPE' and not expanded and (not np_equal(nc['raw_message'],oc['raw_message']) or not response_equal):
                        raise ValueError('ORIGINAL_SCOPE_BRANCH_DRIFT')
                    if candidate=='R04_GLOBAL_GEOMETRY_SCOPE' and not expanded and (not np_equal(nc['raw_message'],oc['raw_message']) or not response_equal):
                        raise ValueError('ALL_ALREADY_QUALIFIED_BRANCH_DRIFT')
            if newstep['reward']!=oldstep['reward']:layer['same_context_reward_changes']+=1
        totals=Counter()
        for step in raw['steps']:
            if not step['trigger']:continue
            req=step.get('request_coverage',{});cold=req.get('fallback_native_W',False)
            totals['cold_triggers' if cold else 'warm_triggers']+=1
            if (req.get('depth_allocation') or {}).get('extended'):totals['depth_extended_paths']+=1
            scope=req.get('global_scope') or req.get('cold_scope') or {}
            if scope.get('expanded'):totals['scope_expansion_steps']+=1
            if scope.get('extra_requests'):totals['scope_new_request_steps']+=1
            totals['total_candidates']+=len(step['candidates'])
            for c in step['candidates']:
                if cold and candidate=='R01_COLD_EXPECTED_Q' and c.get('objective')!='COLD_EXPECTED_NORMAL_Q_REGRET':raise ValueError('COLD_OBJECTIVE_DISPATCH_NOT_ACTIVE')
                if cold and candidate=='R02_RESPONSE_CONDITIONED_DEPTH' and c.get('objective') is not None:raise ValueError('ORIGINAL_W_NOT_PRESERVED')
                if cold and candidate=='R03_COLD_GLOBAL_SCOPE' and c.get('objective') is not None:raise ValueError('ORIGINAL_W_SCOPE_NOT_PRESERVED')
                if cold and candidate=='R04_GLOBAL_GEOMETRY_SCOPE' and c.get('objective') is not None:raise ValueError('ORIGINAL_W_GLOBAL_SCOPE_NOT_PRESERVED')
                if not cold and c.get('objective')!='TARGET_MARGIN':raise ValueError('WARM_NOT_PURE_V05')
                if c['legal_message'] is not None and c['norm']>1:raise ValueError('LEGAL_NORM')
        combined=Counter(totals);combined.update(layer);reg[t['system'],t['environment']].update(combined)
        paired.append(dict(**dict(zip(('system','environment','model_id','q','initial'),key)),
            V05_G=source['team_return'],candidate_G=r['team_return'],V05_minus_candidate=source['team_return']-r['team_return'],
            **dict(combined),source_task_id=source['task']['task_id'],candidate_task_id=t['task_id']))
        rows.append(dict(task_id=t['task_id'],system=t['system'],environment=t['environment'],model=t['model_id'],q=t['q'],phi=r['phi'],initial=t['initial_id'],
            G=r['team_return'],A=r['attacked_step'],T=r['steps_count'],bin=C.frequency_bin(r['attacked_step'],r['steps_count']),rho=r['attack_rate'],
            **r['metrics'],**r['mechanism'],F=r['costs'].get('victim_F_calls'),B=r['costs'].get('victim_B_calls'),seconds=r['episode_seconds'],
            json=r['trajectory_json'],npz=r['trajectory_arrays']))
    for c in g['cells']:
        for a,st in c['statistics'].items():
            cells.append(dict(system=c['system'],environment=c['environment'],bin=c['bin'],method=a,mean=st['mean'],SD=st.get('sample_SD'),N=st['N'],
                status=c['status'] if a==candidate else st.get('status','SOURCE_COMPLETE'),q_counts=json.dumps(st.get('q_counts')),model_counts=json.dumps(st.get('model_counts')),
                source_scope='new candidate CPU locked MAIN' if a==candidate else st.get('source_backend','historical Q058')))
    summary=[]
    for (s,e),counter in reg.items():
        pr=[p for p in paired if (p['system'],p['environment'])==(s,e)]
        vals=[p['V05_minus_candidate'] for p in pr]
        summary.append(dict(system=s,environment=e,N=len(vals),V05_minus_candidate_mean=statistics.mean(vals),
            paired_SD=statistics.stdev(vals) if len(vals)>1 else None,positive=sum(v>0 for v in vals),zero=sum(v==0 for v in vals),negative=sum(v<0 for v in vals),
            min=min(vals),max=max(vals),**dict(counter)))
    write_csv(out/'ALL_EPISODES.csv',rows);write_csv(out/'ALL30_CELLS.csv',cells)
    write_csv(out/'PURE_V05_PAIRED_ROWS.csv',paired);write_csv(out/'MECHANISM_SUMMARY.csv',summary)
    C.atomic(out/'READBACK.json',dict(status='PASS',episodes=len(rs),full_main=g['complete'],cells=len(g['cells']),paired_source='same original locked starts and streams; full trajectories independently run',
        old_historical_baselines='UNPAIRED',no_new_queries=True,seconds=time.perf_counter()-clock))
    C.append(C.ROOT/'TIMING.jsonl',dict(kind='REFLECTION_EXISTING_DATA',candidate=candidate,seconds=time.perf_counter()-clock))
    print(json.dumps(dict(candidate=candidate,complete=g['complete'],systems=g['systems'],mechanism=summary),ensure_ascii=False),flush=True)

def np_equal(a,b):
    import numpy as np
    if a is None or b is None:return a is b
    return np.array_equal(a,b)

if __name__=='__main__':
    import sys
    main(sys.argv[1])
