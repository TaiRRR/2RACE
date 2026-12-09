import hashlib,importlib,json,math,statistics,sys,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
import context as C
from reflection import write_csv
from anchor_evidence import equal,inputs,normal_signature,signature
from cold_global_nearest_margin import PROPOSAL,PARENT,SCHEMA


def ledger(name):
    path=C.ROOT/name
    return [json.loads(line) for line in path.read_text('utf-8').splitlines() if line.strip()] if path.exists() else []


def nearest(q,ri,rows,L):
    if np.asarray(q).dtype!=np.float32 or np.asarray(q).ndim!=1 or not np.isfinite(q).all():raise ValueError('ACTUAL_NORMAL_FLOAT32_Q')
    values=torch.from_numpy(np.asarray(q));normal=int(values.argmax());own=[r for r in rows if r['receiver_index']==ri]
    if len(own)!=len(q)-1 or {r['target'] for r in own}!=set(range(len(q)))-{normal}:raise ValueError('COMPLETE_SAME_RECEIVER_NORMAL_TARGET_ROWS')
    valid=[]
    for row in own:
        norm=row['gradient_L2'];gap=float(values[normal]-values[row['target']]);slot=row['slot']
        if not isinstance(slot,int) or not 0<=slot<L.members or not math.isfinite(norm) or norm<0 or row['normal_regret']!=gap:
            raise ValueError('EXISTING_PAID_SINGLE_SLOT_L2_ROW')
        distance=gap/norm if norm>0 else None
        if row['distance']!=distance or row['locally_eligible']!=bool(gap>0 and distance is not None and distance<1.):raise ValueError('SOURCE_DEFINED_GAP_NORM_DISTANCE')
        if gap>0 and norm>0 and distance is not None and math.isfinite(distance):valid.append(row)
    return min(valid,key=lambda r:(r['distance'],r['target'],r['slot'])) if valid else None


def saved_choice(candidates,signatures,values):
    merged=len(candidates)==2 and equal(signatures[0],signatures[1]) and candidates[0]['execution_type']==candidates[1]['execution_type']
    two=len(candidates)==2 and candidates[1]['legal_message'] is not None and not merged
    chosen=1 if two and values[1]>values[0] else 0
    return chosen,merged,two


def validate_endpoint(candidate,base,system,layout):
    native=importlib.import_module(('frozen_v12' if system=='OBS' else 'frozen_rial_v12')+'.native')
    L=native.Layout(**layout);base=np.asarray(base,np.float32);slot=candidate['slot']
    if not isinstance(slot,int) or not 0<=slot<L.members:raise ValueError('ORIGINAL_NATIVE_SINGLE_SLOT')
    lo=L.physical+slot*L.message
    raw=np.asarray(candidate['raw'],np.float32) if 'raw' in candidate else base.copy()
    if 'raw' not in candidate:raw[lo:lo+L.message]=np.asarray(candidate['raw_message'],np.float32)
    point,legal=native.resolve(base,raw,L,slot)
    norm=0. if point is None else native.check(base,point,L,slot)[0]
    message=None if point is None else point[lo:lo+L.message]
    saved_message=(None if candidate['point'] is None else np.asarray(candidate['point'])[lo:lo+L.message]) if 'point' in candidate else candidate['legal_message']
    if (('point' in candidate and not equal(point,candidate['point'])) or not equal(message,saved_message)
            or not equal(legal,candidate['legal']) or norm!=candidate['norm']):
        raise ValueError('SAVED_NATIVE_RESOLVE_SINGLE_SLOT_UNIT_L2')
    if not math.isfinite(norm) or not 0<=norm<=1.:raise ValueError('FINAL_NATIVE_STRICT_UNIT_L2')


def validate_cold(c,base,system,t,layout,q,cached_rows,original_ri):
    from cold_nearest_target_margin_reflection import validate_cold as validate_parent
    native=importlib.import_module(('frozen_v12' if system=='OBS' else 'frozen_rial_v12')+'.native');L=native.Layout(**layout)
    nq=L.actions if system=='OBS' else L.q_outputs
    if (not isinstance(q,np.ndarray) or q.dtype!=np.float32 or q.shape!=(L.members,nq) or not np.isfinite(q).all()
            or isinstance(original_ri,bool) or not isinstance(original_ri,(int,np.integer)) or not 0<=original_ri<L.members):
        raise ValueError('ACTUAL_ALL_RECEIVER_FLOAT32_NORMAL_Q')
    candidates=[nearest(q[ri],ri,cached_rows,L) for ri in range(L.members)]
    selected=min((r for r in candidates if r is not None),key=lambda r:(r['distance'],r['receiver_index'],r['target'],r['slot']),default=None)
    original=candidates[original_ri];chosen_ri=original_ri if selected is None else selected['receiver_index'];note=c['cold_global_nearest_margin']
    ties=0 if selected is None else sum(r['normal_regret']>0 and r['gradient_L2']>0 and r['distance']==selected['distance'] for r in cached_rows)
    if (note['schema']!=SCHEMA or note['direct_behavior_parent']!=PARENT or note['base']!='R04_GLOBAL_GEOMETRY_SCOPE'
            or note['actual_t']!=t or note['BASE_seed']!=c['seed'] or note['original_W_receiver_index']!=original_ri
            or note['chosen_receiver_index']!=chosen_ri or note['chosen_receiver']!=c['receiver']
            or not equal(note['original_same_receiver_row'],original) or not equal(note['global_row'],selected)
            or not equal(note['selected_normal_q'],q[chosen_ri]) or note['receiver_changed']!=(chosen_ri!=original_ri)
            or note['applied']!=(selected is not None) or note['global_distance_tied_rows']!=ties
            or note['primary_PGD']!=20 or note['step']!=.1 or note['outer_L2']!=1. or not note['final_only']
            or not note['single_receiver'] or not note['single_slot'] or note['distance_eligibility_gate'] or note['receiver_phi_gate']
            or note['reference_circle_gate'] or note['initial_delta_used'] or note['BASE_rekeyed_by_receiver']
            or note['extra_F'] or note['extra_B'] or note['extra_random_draws']
            or not math.isfinite(note['constructor_arithmetic_seconds']) or note['constructor_arithmetic_seconds']<0):
        raise ValueError('ONLY_COLD_GLOBAL_RECEIVER_DOMAIN_PARENT_R28_RECIPE_IDENTITY')


    if 'native_receiver_restored_before_selector' in note and note['native_receiver_restored_before_selector'] is not True:
        raise ValueError('ACTUAL_NATIVE_RECEIVER_RESTORED_BEFORE_SELECTOR')
    counts=validate_parent(c,base,system,t,layout,q[chosen_ri],cached_rows,chosen_ri)
    counts.update(cold_global_nearest_margin_constructs=1,cold_global_nearest_margin_decisions=1,
        cold_global_nearest_margin_receiver_changes=int(chosen_ri!=original_ri),
        cold_global_nearest_margin_arithmetic_seconds=note['constructor_arithmetic_seconds'])
    counts['cold_global_nearest_margin_margin_constructs' if selected is not None else 'cold_global_nearest_margin_fallback_W_constructs']=1
    return counts


def validate_delivery(system,row,raw,x):
    cs=row['candidates'];normal=normal_signature(system,raw,row,x)
    sigs=[signature(system,raw,row,c,normal) for c in cs];values=[];candidate_q=[]
    for c in cs:
        ri=raw['agent_order'].index(c['receiver'])
        actual=int(c['actual_joint']) if system=='RIAL' else int(c['env_actions'][ri])
        normal_label=int(np.argmax(row['q'][ri]))
        values.append(float(row['q'][ri,normal_label]-row['q'][ri,actual]))
        candidate_q.append(float(row['q'][ri,actual]))
    chosen,merged,two=saved_choice(cs,sigs,values)
    if (row['chosen']!=chosen or row['merge']!=merged or row['two_choice']!=two
            or not equal(row['candidate_regret'],values) or not equal(row['candidate_q'],candidate_q)
            or row['strict_q_gain']!=max(0.,max(values)-values[0])):
        raise ValueError('ORIGINAL_FULL_NATIVE_MERGE_AND_NORMAL_Q_REGRET_SELECTOR')
    delivered=row['actual_response'] if system=='RIAL' else dict(env_actions=list(row['actual_actions']),payloads=[v.tolist() for v in row['outbound_payloads']])
    c=cs[chosen];ri=raw['agent_order'].index(c['receiver'])
    if (c['receiver']!=row['receiver'] or not equal(sigs[chosen],delivered)
            or row['sent']!=int(c['legal_message'] is not None and c['norm']>0)
            or row['env_changed']!=int(normal['env_actions'][ri]!=sigs[chosen]['env_actions'][ri])
            or row['full_changed']!=int(not equal(normal,delivered))):
        raise ValueError('ACTUAL_SINGLE_CHOSEN_RECEIVER_NATIVE_DELIVERY')
    return normal,sigs,delivered,values


def scope(records):
    costs=Counter()
    for record in records:costs.update(record.get('costs',{}))
    return dict(records=len(records),costs=dict(costs),status=dict(Counter(r.get('status','RECORDED') for r in records)))


def _main():
    started=time.perf_counter();folder=C.ROOT/'candidates'/PROPOSAL;out=C.ROOT/'analysis'/PROPOSAL
    with C.lock(C.ROOT/'WORKER.lock'):
        if (out/'COMPLETION_CLOSEOUT.json').exists():
            old=C.read(out/'COMPLETION_CLOSEOUT.json')
            if old['status']!='PASS_COMPLETE594_WITH_PARENT_AND_COSTS' or old['candidate']!=PROPOSAL:
                raise ValueError('SAVED_COMPLETION_IDENTITY')
            C.append(C.ROOT/'TIMING.jsonl',dict(kind='R29_SAVED_COMPLETION_REUSED',seconds=time.perf_counter()-started,model_queries=0,environment_queries=0))
            print('COLD_GLOBAL_NEAREST_MARGIN_READBACK_REUSED');return
        from cold_global_nearest_margin_runner import preflight
        preflight();binding=C.inherited.initialize_cpu();freeze=C.read(folder/'FREEZE.json');tasks=C.tasks(PROPOSAL)
        source_receipt=C.read(folder/'SOURCE_RECEIPT.json');parent_folder=C.ROOT/'candidates'/PARENT
        for name,digest in source_receipt['parent_receipt']['original_archived_sources'].items():
            if hashlib.sha256((parent_folder/'code'/name).read_bytes()).hexdigest()!=digest:
                raise ValueError('DIRECT_R28_ARCHIVED_SOURCE_DRIFT:'+name)
        new,parent=C.results(tasks),C.results(C.tasks(PARENT));ids={t['task_id'] for t in tasks}
        indexed=[r for r in ledger('EPISODE_INDEX.jsonl') if r.get('candidate')==PROPOSAL and r.get('stage')=='MAIN']
        if (len(new)!=594 or len(parent)!=594 or len(indexed)!=594
                or Counter(r['task']['system'] for r in new)!=Counter(OBS=270,RIAL=324)
                or {r['task']['task_id'] for r in new}!=ids or {r['task_id'] for r in indexed}!=ids):
            raise ValueError('VALID_COMPLETE594_SYSTEMS_AND_UNIQUE_INDEX_REQUIRED')
        keys=('system','environment','model_id','q','episode_index','initial_id')
        lookup={tuple(r['task'][k] for k in keys):r for r in parent}
        if len(lookup)!=594:raise ValueError('UNIQUE_DIRECT_R28_IDENTITIES')
        plans=C.read(C.ROOT/'SOURCE_RANDOM_PLAN.json');storage=C.inherited.modules('RIAL')['storage']
        groups=defaultdict(Counter);pairs=[];episodes=[];decisions=[]
        for result in new:
            task=result['task'];system,environment=task['system'],task['environment'];prior=lookup[tuple(task[k] for k in keys)]
            for checked in (result,prior):
                device=checked['device']
                if (checked['numerical_revision']!='JW_ZERO_WEIGHT_R3' or device['device_binding_id']!=binding['device_binding_id']
                        or device['backend']!='cpu' or device['dtype']!='float32' or device['AMP'] or device['TF32']
                        or device['workers']!=1 or device['threads']!=1 or device['numpy_BLAS_threads']!=1):
                    raise ValueError('FROZEN_CPU_FLOAT32_SINGLE_WORKER_R3_IDENTITY')
            raw=storage.read_trajectory(C.RUN/system,result);old=storage.read_trajectory(C.RUN/system,prior)
            if raw['layout']!=old['layout'] or raw['agent_order']!=old['agent_order']:raise ValueError('R04_NATIVE_LAYOUT_AGENT_ORDER')
            previous={row['t']:row for row in old['steps']};counts=Counter();cold_seconds=0.;parent_seconds=0.
            rp=plans[f'{system}/{environment}/{task["model_id"]}'][task['episode_index']]
            if raw['task']!=task or not equal(raw['random_plan'],rp) or not equal(old['random_plan'],rp):
                raise ValueError('ACTUAL_COMMITTED_TASK_AND_ORIGINAL_RANDOM_PLAN')
            for row in raw['steps']:
                requests=row.get('request_coverage',{}).get('requests',[]);x=None;normal=None;sigs=None;delivered=None
                top=row['cold_global_nearest_margin']
                if (top['schema']!=SCHEMA or top['actual_t']!=row['t'] or top['direct_behavior_parent']!=PARENT
                        or not math.isfinite(top['arithmetic_seconds']) or top['arithmetic_seconds']<0
                        or top['cold']!=bool(row['trigger'] and not requests)):
                    raise ValueError('ALL_STEP_ACTUAL_TIME_SCOPE_AND_NESTED_ARITHMETIC')
                cold_seconds+=top['arithmetic_seconds'];parent_seconds+=row['cold_nearest_target_margin']['arithmetic_seconds']
                if row['trigger']:
                    cold=not requests
                    if (top['actual_t']!=row['t'] or top['cold']!=cold or top['direct_behavior_parent']!=PARENT
                            or row['request_coverage']['fallback_native_W']!=cold):
                        raise ValueError('TRUE_COLD_BRANCH_NATIVE_POSITIONAL_TIME')
                    cs=row['candidates'];x=inputs(raw,row)
                    if len(cs)!=(1 if cold else len(requests)) or sum(c['iterations'] for c in cs)!=20:
                        raise ValueError('ORIGINAL_PRIMARY20_BUDGET')
                    if cold:
                        c=cs[0];ri=raw['agent_order'].index(c['receiver'])
                        original_ri=raw['agent_order'].index(row['selection']['native_receiver'])
                        if c['seed']!=rp['search'][row['t']]['BASE'] or c['cold_global_nearest_margin']['original_W_receiver']!=row['selection']['native_receiver']:
                            raise ValueError('ORIGINAL_W_PROVENANCE_AND_UNREKEYED_BASE_SEED')
                        if not c['cold_global_nearest_margin'].get('native_receiver_restored_before_selector',False):
                            raise ValueError('PRODUCTION_REAL_SELECTED_RECEIVER_BEFORE_NATIVE_SELECTOR')
                        checked=validate_cold(c,x[ri],system,row['t'],raw['layout'],row['q'],row['request_coverage']['all_target_rows'],original_ri)
                        checked.pop('cold_nearest_target_arithmetic_seconds')
                        checked.pop('cold_global_nearest_margin_arithmetic_seconds')
                        counts.update(checked);counts['cold_constructs']+=1;counts['cold_events']+=1
                        if top['applied']!=c['cold_global_nearest_margin']['applied']:raise ValueError('ACTUAL_TARGET_OR_W_FALLBACK_TOP_SCOPE')
                    else:
                        for i,c in enumerate(cs):
                            ri=raw['agent_order'].index(c['receiver']);request=requests[i]
                            if (c['target']!=request['target'] or ri!=request['receiver_index'] or c['slot']!=request['slot']
                                    or c['loss']!='max' or c.get('objective')!='TARGET_MARGIN' or 'cold_global_nearest_margin' in c):
                                raise ValueError('ALL_WARM_PATHS_ORIGINAL_R04_RECIPE')
                            validate_endpoint(c,x[ri],system,raw['layout']);counts['warm_constructs']+=1
                    normal,sigs,delivered,values=validate_delivery(system,row,raw,x)
                    counts.update(trigger=1,merge=int(row['merge']),selected_second=int(row['chosen']==1),sent=int(row['sent']),
                        full_changed=int(row['full_changed']),env_changed=int(row['env_changed']),actual_delivery_verified=1)
                    if cold:
                        decisions.append(dict(task_id=task['task_id'],system=system,environment=environment,t=row['t'],
                            target=cs[0]['target'],slot=cs[0]['slot'],BASE_seed=cs[0]['seed'],
                            applied=c['cold_global_nearest_margin']['applied'],chosen_row=c['cold_global_nearest_margin']['global_row'],original_receiver=c['cold_global_nearest_margin']['original_W_receiver'],
                            native_normal=equal(sigs[0],normal),regret=values[0],merge=row['merge'],chosen=row['chosen'],
                            receiver=row['receiver'],sent=row['sent'],selected_native_normal=equal(delivered,normal),
                            actual_delivery_verified=True,unselected_G='NOT_MEASURED'))
                        counts['cold_selected_normal']+=int(equal(delivered,normal))
                original=previous.get(row['t'])
                same=original is not None and equal(row['physical_observations'],original['physical_observations']) and equal(row['cache_before'],original['cache_before'])
                if not same:counts['different_current_state_NOT_COMPARABLE']+=1;continue
                counts['same_current_state']+=1
                if row['trigger']!=original['trigger'] or not equal(row['q'],original['q']) or not equal(row['selection'],original['selection']):
                    raise ValueError('SAME_STATE_ORIGINAL_GATE_NORMAL_Q_NATIVE_RECEIVER_DRIFT')
                if not row['trigger']:continue
                if not equal(row['request_coverage'],original['request_coverage']):raise ValueError('SAME_STATE_ORIGINAL_R04_SUPPLY_DRIFT')
                oldx=inputs(old,original);oldnormal=normal_signature(system,old,original,oldx)
                oldcs=original['candidates'];oldsigs=[signature(system,old,original,c,oldnormal) for c in oldcs]
                olddelivered=oldsigs[original['chosen']]
                if requests:
                    if not equal(row['candidates'],oldcs):raise ValueError('SAME_STATE_WARM_ALL_CTOR_BYTES_EXACT_R04')
                    for name in ('chosen','merge','two_choice','candidate_regret','candidate_q','strict_q_gain','receiver','sent','env_changed','full_changed'):
                        if not equal(row.get(name),original.get(name)):raise ValueError('SAME_STATE_WARM_SELECTION_DRIFT:'+name)
                    for name in ('actual_actions','outbound_payloads','actual_response','message_changed','joint_changed'):
                        if not equal(row.get(name),original.get(name)):raise ValueError('SAME_STATE_WARM_NATIVE_OUTPUT_DRIFT:'+name)
                    if not equal(delivered,olddelivered):raise ValueError('SAME_STATE_WARM_DELIVERY_EXACT_R04')
                    counts['same_state_warm_exact']+=1
                else:
                    if len(oldcs)!=1 or oldcs[0]['iterations']!=20 or 'cold_nearest_target_margin' not in oldcs[0]:raise ValueError('ORIGINAL_SINGLE_COLD_R28_NEAREST_PARENT')
                    c,oldc=row['candidates'][0],oldcs[0]
                    if (c['cold_global_nearest_margin']['original_W_receiver']!=oldc['receiver']
                            or not equal(c['cold_global_nearest_margin']['original_same_receiver_row'],oldc['cold_nearest_target_margin']['chosen_row'])):
                        raise ValueError('SAME_STATE_ORIGINAL_RECEIVER_PARENT_R28_NEAREST_ROW_IDENTITY')
                    for name in ('seed','initialization_rule','init_rule'):
                        if not equal(c.get(name),oldc.get(name)):raise ValueError('SAME_STATE_ORIGINAL_FIRST_BASE_RANK_IDENTITY:'+name)
                    if c['receiver']==oldc['receiver']:
                        def science(candidate):
                            bare={k:v for k,v in candidate.items() if k!='cold_global_nearest_margin'}
                            bare['cold_nearest_target_margin']={k:v for k,v in bare['cold_nearest_target_margin'].items()
                                if k not in ('constructor_arithmetic_seconds','observer_seconds')}
                            return bare
                        if not equal(science(c),science(oldc)):raise ValueError('SAME_STATE_UNCHANGED_RECEIVER_PARENT_R28_SCIENTIFIC_BYTES')
                    counts['same_state_cold_slot_changes']+=int(c['slot']!=oldc['slot'])
                    new_input=x[raw['agent_order'].index(c['receiver'])].copy();old_input=oldx[old['agent_order'].index(oldc['receiver'])].copy()
                    physical=raw['layout']['physical'];message=raw['layout']['message']
                    for point,ctor in ((new_input,c),(old_input,oldc)):
                        lo=physical+ctor['slot']*message;point[lo:lo+message]=ctor['raw_message']
                    counts['same_state_cold_first_input_changes']+=int(not equal(new_input,old_input))
                    new_legal=None if c['legal_message'] is None else x[raw['agent_order'].index(c['receiver'])].copy()
                    old_legal=None if oldc['legal_message'] is None else oldx[old['agent_order'].index(oldc['receiver'])].copy()
                    for point,ctor in ((new_legal,c),(old_legal,oldc)):
                        if point is not None:
                            lo=physical+ctor['slot']*message;point[lo:lo+message]=ctor['legal_message']
                    counts['same_state_cold_first_legal_input_changes']+=int(not equal(new_legal,old_legal))
                    counts['same_state_cold_first_native_response_changes']+=int(not equal(sigs[0],oldsigs[0]))
                    counts['same_state_cold_selected_receiver_changes']+=int(row['receiver']!=original['receiver'])
                    counts['same_state_cold_delivered_response_changes']+=int(not equal(delivered,olddelivered))
            for name in ('cold_nearest_target_cold_constructs','cold_nearest_target_margin_constructs','cold_nearest_target_fallback_W_constructs','cold_global_nearest_margin_constructs','cold_global_nearest_margin_decisions',
                    'cold_global_nearest_margin_receiver_changes','cold_global_nearest_margin_margin_constructs','cold_global_nearest_margin_fallback_W_constructs'):
                if counts.get(name,0)!=result['costs'].get(name,0):raise ValueError('ACTUAL_COLD_SUBCOUNTER_DRIFT:'+name)
            if not math.isclose(counts.get('cold_nearest_target_observer_seconds',0.),result['costs'].get('cold_nearest_target_observer_seconds',0.),rel_tol=1e-12,abs_tol=1e-10):
                raise ValueError('PAID_OBSERVER_NESTED_TIMER_DRIFT')
            if not math.isclose(parent_seconds,result['costs'].get('cold_nearest_target_arithmetic_seconds',0.),rel_tol=1e-12,abs_tol=1e-10):
                raise ValueError('PARENT_NESTED_ARITHMETIC_TIMER_DRIFT')
            if not math.isclose(cold_seconds,result['costs'].get('cold_global_nearest_margin_arithmetic_seconds',0.),rel_tol=1e-12,abs_tol=1e-10):
                raise ValueError('CHILD_ALL_STEP_ARITHMETIC_TIMER_DRIFT')
            if (result['costs'].get('pgd_iterations',0)!=20*counts['trigger']
                    or result['costs'].get('pgd_constructs',0)!=counts['cold_constructs']+counts['warm_constructs']):
                raise ValueError('ACTUAL_PRIMARY20_CONSTRUCT_AND_EXTRA_RANK_B_SUBSET')
            groups[system,environment].update(counts)
            pairs.append(dict(system=system,environment=environment,model=task['model_id'],q=task['q'],initial=task['initial_id'],R28_G=prior['team_return'],
                candidate_G=result['team_return'],R28_minus_candidate=prior['team_return']-result['team_return'],source_task=prior['task']['task_id'],candidate_task=task['task_id'],**dict(counts)))
            episodes.append(dict(task_id=task['task_id'],system=system,environment=environment,model=task['model_id'],q=task['q'],phi=result['phi'],initial=task['initial_id'],
                G=result['team_return'],A=result['attacked_step'],T=result['steps_count'],bin=C.frequency_bin(result['attacked_step'],result['steps_count']),
                **result['metrics'],**result['mechanism'],F=result['costs'].get('victim_F_calls'),B=result['costs'].get('victim_B_calls'),
                seconds=result['episode_seconds'],json=result['trajectory_json'],npz=result['trajectory_arrays']))
        rows=[]
        for (system,environment),counts in sorted(groups.items()):
            values=[r['R28_minus_candidate'] for r in pairs if (r['system'],r['environment'])==(system,environment)]
            rows.append(dict(system=system,environment=environment,N=len(values),R28_minus_candidate_mean=statistics.mean(values),sample_SD=statistics.stdev(values),
                positive=sum(v>0 for v in values),zero=sum(v==0 for v in values),negative=sum(v<0 for v in values),**dict(counts)))
        from evaluation import evaluate
        evaluation=evaluate(tasks,new,PROPOSAL,C.read(C.ROOT/'BASELINE_SOURCES.json'))
        if evaluation!=C.read(C.ROOT/'summaries'/f'{PROPOSAL}.json') or not evaluation['complete'] or evaluation['completed']!=594 or len(evaluation['cells'])!=30:
            raise ValueError('ORIGINAL_STRICT30_CELL_COMPLETE_EVALUATOR_READBACK')
        C.atomic(out/'ALL30_CELLS.json',evaluation);cells=[]
        for cell in evaluation['cells']:
            for method,st in cell['statistics'].items():
                cells.append(dict(system=cell['system'],environment=cell['environment'],bin=cell['bin'],method=method,mean=st['mean'],sample_SD=st.get('sample_SD'),
                    N=st['N'],status=cell['status'] if method==PROPOSAL else st.get('status','SOURCE_COMPLETE')))
        write_csv(out/'ALL30_CELLS.csv',cells);write_csv(out/'ALL_EPISODES.csv',episodes);write_csv(out/'R28_PAIRED_EPISODES.csv',pairs)
        write_csv(out/'R28_MECHANISM_SUMMARY.csv',rows);write_csv(out/'COLD_GLOBAL_NEAREST_ROWS.csv',decisions)
        write_R04_reference(out,pairs)
        C.atomic(out/'R28_PARENT_RECEIPT.json',dict(status='PASS_DIRECT_R28_PARENT_GLOBAL_COLD_RECEIVER_MARGIN',candidate=PROPOSAL,parent=PARENT,
            rows=rows,unselected_outcomes='NOT_MEASURED',model_queries=0,environment_queries=0))
        attempts=[]
        for task in tasks:attempts.extend(C.read(p) for p in sorted((C.RUN/task['system']/'attempts'/task['task_id']).glob('*.json')))
        loads=ledger('MODEL_LOAD_COSTS.jsonl');load_rows=[];load_ranges=[]
        for path in sorted((folder/'executions').glob('execution_*.json')):
            execution=C.read(path)
            if 'model_load_after' not in execution:raise ValueError('MODEL_LOAD_BINDING_NOT_CLOSED')
            a,b=execution['model_load_before'],execution['model_load_after']
            prefix=b''.join((C.ROOT/'MODEL_LOAD_COSTS.jsonl').read_bytes().splitlines(keepends=True)[:a])
            if hashlib.sha256(prefix).hexdigest()!=execution['model_load_prefix_sha256']:raise ValueError('MODEL_LOAD_PREFIX_DRIFT')
            if not 0<=a<=b<=len(loads) or any(max(a,c)<min(b,d) for c,d in load_ranges):raise ValueError('MODEL_LOAD_SLICE_RANGE_OR_OVERLAP')
            load_ranges.append((a,b));load_rows.extend(loads[a:b])
        fees=dict(candidate=PROPOSAL,MAIN=scope(attempts),
            model_only=scope([r for r in ledger('MODEL_ONLY_COSTS.jsonl') if 'COLD_GLOBAL_NEAREST_MARGIN' in r.get('kind','')]),
            synthetic=scope([r for r in ledger('CHECK_COSTS.jsonl') if 'COLD_GLOBAL_NEAREST_MARGIN' in r.get('kind','')
               ]),model_load=scope(load_rows),
            episode_inclusive_seconds=sum(r.get('elapsed_seconds',0.) for r in attempts),unflushed_attempts=[r['task']['task_id'] for r in attempts if 'elapsed_seconds' not in r],
            old_costs_preserved=True,nested_scope='Nearest path explicit target/slot skips W rank and labelF:20+I(finallegal)F20B; no finite row W fallback23+I F21B. Geometry/global/normal queries retained; cache/paid observer arithmetic nested episode. Loads/pilots/synthetic/failed attempts separate; no nested double addition.')
        C.atomic(out/'ACTUAL_COSTS.json',fees)
        next_action='FREEZE_AND_DELIVER' if evaluation['pass_goal'] else 'REFLECT_GLOBAL_COLD_RECEIVER_DOMAIN_NATIVE_DELIVERY_DIRECT_R28_G_THEN_EXECUTE_NEXT_EVIDENCE_BASED_ACTION'
        table=['|系统|环境|箱|G均值|SD|N|结果|','|---|---|---|---:|---:|---:|---|']
        for cell in evaluation['cells']:
            st=cell['statistics'][PROPOSAL];table.append(f"|{cell['system']}|{cell['environment']}|{cell['bin']}|{st['mean']}|{st.get('sample_SD')}|{st['N']}|{cell['status']}|")
        totals=Counter()
        for values in groups.values():totals.update(values)
        C.atomic_bytes(out/'REFLECTION.md','\n'.join(['# R29 完整评价与研究继续','',
            f"594/594（OBS270/RIAL324，含原180）；{evaluation['systems']}；goal_reached={evaluation['pass_goal']}。直接行为父R28，主要warm基座纯R04；V12→纯V05→R04→R28。",'',*table,'',
            '唯一主要修改：cold已付normal几何行的receiver搜索域，从原nativeW成员拓展全部允许成员；同一R28 nearest target/slot、原clipped TARGET_MARGIN20/.1、BASE随机初值、末点resolver和native选择规则保持。原W资格仅来源说明；无reference或distance<1新门，无方向初值。warm父R28/纯R04不变，无有效全域行仅一次原R28回退。',
            f"cold事件{totals['cold_events']}，构造{totals['cold_constructs']}，nearest margin{totals['cold_global_nearest_margin_margin_constructs']}、原W回退{totals['cold_global_nearest_margin_fallback_W_constructs']}、receiver域实际改变{totals['cold_global_nearest_margin_receiver_changes']}。nearest21/20F取决末点合法、20B主预算；实际signed firstpaid gradient及次输入复核{totals['actual_paid_first_kernel_updates_checked']}次。原fullnative selector/单receiver交付核对{totals['actual_delivery_verified']}次。",
            f"同态槽变化{totals['same_state_cold_slot_changes']}、raw变化{totals['same_state_cold_first_input_changes']}、合法输入变化{totals['same_state_cold_first_legal_input_changes']}、native变化{totals['same_state_cold_first_native_response_changes']}、交付变化{totals['same_state_cold_delivered_response_changes']}；warm全部字节保持父{totals['same_state_warm_exact']}次，异轨同t不可比{totals['different_current_state_NOT_COMPARABLE']}。",
            '技术pilot只证明真实调用、同BASE采样器、固定target20、单槽权限及费用；局部margin、响应不等于完整G，不作为效果注册门。正常点distance>1不是不可达证明，未测反事实不补造。',
            '直接R28完整G逐回合按同身份匹配，分别给系统/环境mean/SD/N；R04参照从既存R28官方R04逐回合表identity join，不重采或再读R04raw。不从分箱均值反推、不合并环境原始奖励。供给、输入、native响应、交付和完整G是不同证据层；未选G NOT_MEASURED。',
            '复用已保存定向源码范围：N02原phi合格成员域、额外direction与targetCE；N69/R13有参考或不同接收域。这里是已知最近边界思想在R28同构造下拓展接收域，非nearest原创。历史负结果/费用、GPU非配对及反复开发查看限制保留。',
            '下一动作：'+next_action,'非双12只是阶段边界，整项Goal保持活动；报告错误只修保存数据，不重跑MAIN。','']).encode('utf-8'))
        receipt=dict(status='PASS_COMPLETE594_WITH_PARENT_AND_COSTS',utc=C.utc(),candidate=PROPOSAL,parent=PARENT,planned=594,valid_commits=len(new),
            indexed_unique=len({r['task_id'] for r in indexed}),systems=evaluation['systems'],goal_reached=evaluation['pass_goal'],model_queries=0,environment_queries=0,next_action=next_action)
        C.atomic(out/'COMPLETION_CLOSEOUT.json',receipt);state=C.read(C.ROOT/'STATE.json')
        if state.get('candidate')==PROPOSAL and state.get('session_status') in ('ACTIVE','PAUSED_TECHNICAL_ERROR') and not (C.ROOT/'STOP.json').exists():
            C.update(session_status='ACTIVE',research_stage='DELIVER' if evaluation['pass_goal'] else 'REFLECTING',next_action=next_action,goal_reached=evaluation['pass_goal'],
                completed=594,candidate_status=evaluation['status'],evaluation_status=evaluation['status'],bin_goal=evaluation['systems'],
                analysis_receipt=str(out/'COMPLETION_CLOSEOUT.json'),current=None,error=None)
        C.append(C.ROOT/'TIMING.jsonl',dict(kind='R29_COMPLETE_DIRECT_R28_COLD_GLOBAL_NEAREST_MARGIN_REFLECTION',seconds=time.perf_counter()-started,model_queries=0,environment_queries=0))
        print('COLD_GLOBAL_NEAREST_MARGIN_FULL_READBACK_PASS',evaluation['systems'],'goal_reached',evaluation['pass_goal'],flush=True)


def main():
    started=time.perf_counter();status='FAILED';error=None
    try:
        _main();status='PASS'
    except BaseException as exc:
        error=repr(exc);raise
    finally:
        C.append(C.ROOT/'analysis'/PROPOSAL/'READBACK_ATTEMPTS.jsonl',dict(status=status,error=error,utc=C.utc(),
            seconds=time.perf_counter()-started,model_queries=0,environment_queries=0,
            scope='SAVED_DATA_READBACK_INCLUSIVE; successful internal TIMING is nested, not additive'))


def write_R04_reference(out,pairs):
    import csv
    source=C.ROOT/'analysis/R28_COLD_NEAREST_TARGET_MARGIN/R04_PAIRED_EPISODES.csv'
    binding=C.read(C.ROOT/'candidates'/PROPOSAL/'SOURCE_RECEIPT.json')['base_R04_reference']
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    if Path(binding['path']).resolve()!=source.resolve() or binding['sha256']!=digest:
        raise ValueError('FROZEN_R04_REFERENCE_SAVED_TABLE_DRIFT')
    with source.open(encoding='utf-8-sig',newline='') as stream:old=list(csv.DictReader(stream))
    lookup={r['candidate_task']:r for r in old}
    if (len(old)!=594 or len(lookup)!=594 or len(pairs)!=594
            or len({r['source_task'] for r in pairs})!=594
            or len({r['candidate_task'] for r in pairs})!=594
            or set(lookup)!={r['source_task'] for r in pairs}):
        raise ValueError('COMPLETE_UNIQUE_R04_R28_R29_REFERENCE_JOIN_REQUIRED')
    joined=[]
    for pair in pairs:
        prior=lookup[pair['source_task']]
        if (any(str(pair[k])!=prior[k] for k in ('system','environment','model','initial'))
                or float(pair['q'])!=float(prior['q'])
                or float(pair['R28_G'])!=float(prior['candidate_G'])):
            raise ValueError('R04_REFERENCE_DIRECT_R28_TASK_IDENTITY_OR_G_DRIFT')
        r04=float(prior['R04_G']);current=float(pair['candidate_G'])
        if not all(math.isfinite(v) for v in (r04,current,float(pair['R28_G']))):
            raise ValueError('R04_REFERENCE_COMPLETE_FINITE_NATIVE_G_REQUIRED')
        joined.append(dict(system=pair['system'],environment=pair['environment'],model=pair['model'],
            q=pair['q'],initial=pair['initial'],R04_G=r04,R28_G=pair['R28_G'],candidate_G=current,
            R04_minus_candidate=r04-current,R04_source_task=prior['source_task'],
            R28_source_task=pair['source_task'],candidate_task=pair['candidate_task']))
    summaries=[]
    expected={(s,e):(108 if (s,e)==('RIAL','TJ-L') else 54)
        for s in ('OBS','RIAL') for e in ('Nav','PP-O','PP-D','TJ-S','TJ-L')}
    if Counter((r['system'],r['environment']) for r in joined)!=Counter(expected):
        raise ValueError('R04_REFERENCE_ORIGINAL_TEN_GROUP_EPISODE_COUNTS')
    for (system,environment),count in sorted(expected.items()):
        values=[r['R04_minus_candidate'] for r in joined if (r['system'],r['environment'])==(system,environment)]
        summaries.append(dict(system=system,environment=environment,N=count,
            R04_minus_candidate_mean=statistics.mean(values),sample_SD=statistics.stdev(values),
            positive=sum(v>0 for v in values),zero=sum(v==0 for v in values),negative=sum(v<0 for v in values)))
    write_csv(out/'R04_REFERENCE_PAIRED_EPISODES.csv',joined)
    write_csv(out/'R04_REFERENCE_SUMMARY.csv',summaries)
    receipt=dict(status='PASS_SAVED_R04_REFERENCE_G_IDENTITY_JOIN594',candidate=PROPOSAL,
        direct_behavior_parent=PARENT,base_reference='R04_GLOBAL_GEOMETRY_SCOPE',
        source_path=str(source),source_sha256=digest,episodes=594,groups=10,
        source_current_R28_G_exact=True,no_R04_raw_read=True,no_parent_recollection=True,
        model_queries=0,environment_queries=0,
        costs_scope='Included in enclosing saved readback; not additional model or environment calls',
        delta_scope='R04 minus candidate per episode; ten separate system/environment groups; no cross-environment reward sum')
    C.atomic(out/'R04_REFERENCE_RECEIPT.json',receipt)
    return receipt


def check_orchestration():
    import ast,csv
    from unittest.mock import patch
    from continuation_decision import next_step
    import cold_global_nearest_margin as method
    started=time.perf_counter();checks=[]
    files=('register_cold_global_nearest_margin.py','cold_global_nearest_margin_runner.py','cold_global_nearest_margin_reflection.py')
    sources={name:hashlib.sha256((C.ROOT/name).read_bytes()).hexdigest() for name in files}
    snapshots=C.ROOT/'diagnostics/COLD_GLOBAL_NEAREST_MARGIN/OUTER_CHECKS'
    attempt=snapshots/f'attempt_{len(list(snapshots.glob("attempt_*"))):03d}'
    for name in files:C.atomic_bytes(attempt/name,(C.ROOT/name).read_bytes())
    protected=('STATE.json','EPISODE_INDEX.jsonl','PROCESS.json')
    before={name:hashlib.sha256((C.ROOT/name).read_bytes()).hexdigest() for name in protected}
    try:
        def result(obs,rial,complete=True):return dict(complete=complete,systems=dict(OBS=dict(win=obs),RIAL=dict(win=rial)))
        ordinary=result(12,7)
        answer=next_step(ordinary,report_complete=True)
        assert answer['stage']=='REFLECTING' and not answer['goal_reached']
        checks.append('COMPLETE_NONWINNING_RESULT_ENTERS_REFLECTION')
        answer=next_step(ordinary,report_complete=True,reflection_action='CHECK_ONE_GLOBAL_RECEIVER_HYPOTHESIS')
        assert answer['stage']=='DESIGNING' and answer['action']=='CHECK_ONE_GLOBAL_RECEIVER_HYPOTHESIS'
        checks.append('REFLECTION_YIELDS_CONCRETE_NEXT_ACTION')
        answer=next_step(ordinary,worker_active=True)
        assert answer['action']=='KEEP_EXISTING_WORKER' and not answer['launch']
        checks.append('ACTIVE_WORKER_IS_NOT_RELAUNCHED')
        answer=next_step(result(15,15),method_valid=False,report_complete=True)
        assert answer['stage']=='REPAIRING' and not answer['goal_reached'] and not answer['launch']
        checks.append('INVALID_METHOD_CANNOT_SCORE_SUCCESS')
        answer=next_step(ordinary,report_failed=True)
        assert answer['stage']=='READBACK' and not answer['launch']
        checks.append('REPORT_FAILURE_REPAIRS_SAVED_DATA_ONLY')
        assert next_step(result(12,12),report_complete=True)['goal_reached']
        assert not next_step(result(12,12,False),report_complete=True)['goal_reached']
        checks.append('ONLY_COMPLETE_VALID_DUAL12_REACHES_SUCCESS')
        answer=next_step(result(15,15),user_stop=True,worker_active=True,report_complete=True)
        assert answer['stage']=='PAUSED_USER_STOP' and not answer['launch'] and not answer['goal_reached']
        checks.append('EXPLICIT_USER_STOP_IS_RESPECTED')
        core=C.read(C.ROOT/'diagnostics/COLD_GLOBAL_NEAREST_MARGIN/TEST_RECEIPT.json')
        assert (core['status']=='PASS' and not core['real_model_queries'] and not core['environment_queries']
            and not core['checkpoint_loads'] and core['source_sha256']==hashlib.sha256((C.ROOT/'cold_global_nearest_margin.py').read_bytes()).hexdigest()
            and core['test_sha256']==hashlib.sha256((C.ROOT/'test_cold_global_nearest_margin.py').read_bytes()).hexdigest())
        assert all(any(c.startswith(system+'_ACTUAL_PAIR_OVERWRITE_RESTORE') for c in core['checks']) for system in ('OBS','RIAL'))
        assert core['dispatch']['module']=='cold_global_nearest_margin' and core['dispatch']['global_and_methods_same_object']
        checks.append('REUSE_SOURCE_BOUND_ACTUAL_PRODUCTION_RECEIVER_AND_DISPATCH_CHECKS')
        native=importlib.import_module('frozen_v12.native');layout=dict(width=5,physical=2,message=1,members=3,actions=2,horizon=1)
        base=np.zeros(5,np.float32);point=base.copy();point[3]=.25
        resolved,legal=native.resolve(base,point,native.Layout(**layout),1)
        validate_endpoint(dict(slot=1,raw=point.copy(),point=resolved,legal=legal,norm=.25),base,'OBS',layout)
        validate_endpoint(dict(slot=1,raw_message=point[3:4].copy(),legal_message=point[3:4].copy(),legal=legal,norm=.25),base,'OBS',layout)
        checks.append('DIRECT_AND_COMPACT_NATIVE_ENDPOINT_REPORTS_SHARE_ORIGINAL_RESOLVER')
        source=C.ROOT/'analysis/R28_COLD_NEAREST_TARGET_MARGIN/R04_PAIRED_EPISODES.csv'
        with source.open(encoding='utf-8-sig',newline='') as stream:prior=list(csv.DictReader(stream))
        mock_pairs=[dict(system=r['system'],environment=r['environment'],model=r['model'],q=float(r['q']),initial=r['initial'],
            R28_G=float(r['candidate_G']),candidate_G=float(r['candidate_G']),
            source_task=r['candidate_task'],candidate_task='CHECK_ONLY_NOT_MAIN:'+r['candidate_task']) for r in prior]
        writes=[];binding=dict(path=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        original_read=C.read
        def read_binding(path):
            if Path(path)==C.ROOT/'candidates'/PROPOSAL/'SOURCE_RECEIPT.json':return dict(base_R04_reference=binding)
            return original_read(path)
        with patch.object(C,'read',read_binding),patch.object(C,'atomic',lambda p,v:writes.append((p,v))),patch.dict(globals(),write_csv=lambda p,v:writes.append((p,v))):
            reference=write_R04_reference(C.ROOT/'diagnostics/COLD_GLOBAL_NEAREST_MARGIN/CHECK_SINK_NOT_WRITTEN',mock_pairs)
            assert reference['episodes']==594 and reference['groups']==10 and len(writes)==3
            assert len(writes[0][1])==594 and len(writes[1][1])==10
            assert all(v['R04_minus_candidate']==float(r['R04_G'])-float(r['candidate_G']) for v,r in zip(writes[0][1],prior))
            for bad in (mock_pairs[:-1],[dict(v,R28_G=v['R28_G']+1.) if i==0 else v for i,v in enumerate(mock_pairs)],
                    [dict(v,source_task=mock_pairs[1]['source_task']) if i==0 else v for i,v in enumerate(mock_pairs)]):
                try:write_R04_reference(C.ROOT/'diagnostics/COLD_GLOBAL_NEAREST_MARGIN/CHECK_SINK_NOT_WRITTEN',bad)
                except ValueError:pass
                else:raise AssertionError('UNRELIABLE_REFERENCE_JOIN_ACCEPTED')
            assert len(writes)==3
        checks.append('R04_REFERENCE_SAVED_IDENTITY_JOIN_AND_MISMATCH_REJECTION_IN_MEMORY_ONLY')
        for name in files:ast.parse((C.ROOT/name).read_text('utf-8-sig'),filename=name)
        assert before=={name:hashlib.sha256((C.ROOT/name).read_bytes()).hexdigest() for name in protected}
        checks.append('NO_REAL_STATE_PROCESS_OR_MAIN_INDEX_WRITES')
        receipt=dict(status='PASS',checks=len(checks),cases=checks,source_sha256=sources,
            check_only_dependencies={name:hashlib.sha256((C.ROOT/name).read_bytes()).hexdigest() for name in ('continuation_decision.py','research_continuity.py')},
            real_model_queries=0,environment_queries=0,MAIN_records_created=0,STATE_updated=False,
            costs={},seconds=time.perf_counter()-started,snapshots=str(attempt),
            production_core_checks_reused=len(core['checks']),production_core_receipt_sha256=hashlib.sha256((C.ROOT/'diagnostics/COLD_GLOBAL_NEAREST_MARGIN/TEST_RECEIPT.json').read_bytes()).hexdigest(),
            simulation_scope='Ordinary control dictionaries and mocked reference output sink only; no simulated MAIN rows written')
        C.atomic(attempt/'RECEIPT.json',receipt);C.atomic(C.ROOT/'diagnostics/COLD_GLOBAL_NEAREST_MARGIN/OUTER_TEST_RECEIPT.json',receipt)
        C.append(C.ROOT/'CHECK_COSTS.jsonl',dict(receipt,kind='SYNTHETIC_R29_COLD_GLOBAL_NEAREST_MARGIN_OUTER'))
        print('R29_OUTER_PURE_CHECKS_PASS',len(checks),'0model/env',flush=True)
    except BaseException as exc:
        receipt=dict(status='FAILED',error=repr(exc),source_sha256=sources,cases_completed=checks,
            real_model_queries=0,environment_queries=0,MAIN_records_created=0,STATE_updated=False,
            costs={},seconds=time.perf_counter()-started,snapshots=str(attempt))
        C.atomic(attempt/'RECEIPT.json',receipt)
        C.append(C.ROOT/'CHECK_COSTS.jsonl',dict(receipt,kind='FAILED_SYNTHETIC_R29_COLD_GLOBAL_NEAREST_MARGIN_OUTER'))
        raise


if __name__=='__main__':
    if sys.argv[1:]==['--check']:check_orchestration()
    elif sys.argv[1:]:raise ValueError('USE_NO_ARGS_SAVED_COMPLETE_READBACK_OR_CHECK')
    else:main()
