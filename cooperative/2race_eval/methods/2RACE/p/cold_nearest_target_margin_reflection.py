import hashlib,importlib,json,math,statistics,sys,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
import context as C
from reflection import write_csv
from anchor_evidence import equal,inputs,normal_signature,signature
from cold_nearest_target_margin import PROPOSAL,PARENT,SCHEMA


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


def validate_cold(c,base,system,t,layout,q,cached_rows,ri):
    native=importlib.import_module(('frozen_v12' if system=='OBS' else 'frozen_rial_v12')+'.native');L=native.Layout(**layout)
    note=c['cold_nearest_target_margin'];chosen=nearest(q,ri,cached_rows,L)
    if (note['schema']!=SCHEMA or note['parent']!=PARENT or note['actual_t']!=t or note['receiver_index']!=ri
            or note['receiver']!=c['receiver'] or note['BASE_seed']!=c['seed'] or not equal(note['normal_q'],q)
            or not equal(note['chosen_row'],chosen) or note['applied']!=(chosen is not None)
            or note['primary_PGD']!=20 or note['original_step']!=.1 or note['outer_L2']!=1.
            or not note['final_only'] or note['distance_eligibility_gate'] or note['reference_circle_gate'] or note['initial_delta_used']
            or note['extra_F'] or note['extra_B'] or note['extra_random_draws'] or c['iterations']!=20
            or not math.isfinite(note['constructor_arithmetic_seconds']) or note['constructor_arithmetic_seconds']<0):
        raise ValueError('ONE_ORIGINAL_RECEIVER_BASE20_NEAREST_CONSTRUCTOR_IDENTITY')
    counts=Counter(cold_nearest_target_cold_constructs=1,cold_nearest_target_arithmetic_seconds=note['constructor_arithmetic_seconds'])
    if chosen is None:
        if c['loss']!='weighted' or c.get('objective') is not None or c['target'] is not None or note['fallback']!='NO_POSITIVE_FINITE_ROW_ORIGINAL_R04_W20':
            raise ValueError('NO_FINITE_ROW_ORIGINAL_R04_W20_FALLBACK')
        counts['cold_nearest_target_fallback_W_constructs']=1
    else:
        if (c['target']!=chosen['target'] or c['slot']!=chosen['slot'] or c['loss']!='max' or c.get('objective')!='TARGET_MARGIN'
                or not equal(c['label_q'],q) or c.get('initialization_rule') is not None or c.get('init_rule') is not None or note['observed']!=20
                or note['constructor_W_rank_F'] or note['constructor_W_rank_B'] or note['constructor_normal_label_F']
                or note['targeted_negation_relied_on'] or note['target']!=c['target'] or note['slot']!=c['slot']
                or not math.isfinite(note['observer_seconds']) or note['observer_seconds']<0):raise ValueError('ORIGINAL_FIXED_TARGET_CLIPPED_MARGIN20_NOT_W_RANK')
        from custom_cleverhans.utils import clip_eta
        from custom_cleverhans.fast_gradient_method import optimize_linear
        from v12eval.rng import IsolatedRNG
        lo=L.physical+c['slot']*L.message;center=torch.tensor(np.asarray(base,np.float32)[lo:lo+L.message]).unsqueeze(0)
        with IsolatedRNG(c['seed']).use():eta=torch.zeros(center.shape,dtype=torch.float32).uniform_(-1.,1.)
        expected=center+clip_eta(eta,2,1.)
        if not equal(expected[0].numpy(),c['initial']):raise ValueError('ORIGINAL_BASE_SAMPLER_CURRENT_TARGET_SLOT_CENTER')
        first,second=note['first_paid'],note['second_paid'];one=torch.tensor(first['message'],dtype=torch.float32).unsqueeze(0)
        gradient=torch.tensor(first['gradient'],dtype=torch.float32).unsqueeze(0)
        if one.shape!=center.shape or gradient.shape!=center.shape or not torch.isfinite(one).all() or not torch.isfinite(gradient).all():
            raise ValueError('ACTUAL_PAID_SINGLE_BLOCK_MESSAGE_GRADIENT_SHAPE_FINITE')
        if not equal(first['message'],c['initial']) or first['gradient_source']!='ORIGINAL_FIRST_PAID_FGM_BACKWARD_FULL_INPUT_SLICE':
            raise ValueError('ACTUAL_FIRST_PAID_MARGIN_BACKWARD_AND_INITIAL')
        expected=center+clip_eta(one+optimize_linear(gradient,.1,2)-center,2,1.)
        if not equal(expected[0].numpy(),second['message']):raise ValueError('ORIGINAL_ASCENT_KERNEL_FIRST_UPDATE_TO_SECOND_INPUT')
        for event in (first,second):
            logits=torch.tensor(event['logits'],dtype=torch.float32);other=logits.clone();other[c['target']]=-torch.inf
            nq=L.actions if system=='OBS' else L.q_outputs
            if logits.shape!=(nq,) or not torch.isfinite(logits).all():raise ValueError('ACTUAL_PAID_NATIVE_CLASS_WIDTH_FINITE')
            point=np.asarray(base,np.float32).copy();point[lo:lo+L.message]=np.asarray(event['message'],np.float32)
            if native.check(np.asarray(base,np.float32),point,L,c['slot'])[0]>1.+2e-6:raise ValueError('ORIGINAL_PAID_FLOAT32_SINGLE_SLOT_L2_SCOPE')
            margin=float(logits[c['target']]-other.max());value=float(torch.clamp(logits[c['target']]-other.max(),max=0.))
            if event['unclamped_target_margin']!=margin or event['objective']!=value:raise ValueError('ORIGINAL_FIXED_TARGET_MARGIN_ACTUAL_CUSTOM_ASCENT_SIGN')
        counts.update(cold_nearest_target_margin_constructs=1,cold_nearest_target_observer_seconds=note['observer_seconds'],actual_paid_first_kernel_updates_checked=1)
    validate_endpoint(c,base,system,layout)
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
            C.append(C.ROOT/'TIMING.jsonl',dict(kind='R28_SAVED_COMPLETION_REUSED',seconds=time.perf_counter()-started,model_queries=0,environment_queries=0))
            print('COLD_NEAREST_TARGET_MARGIN_READBACK_REUSED');return
        from cold_nearest_target_margin_runner import preflight
        preflight()
        from cold_nearest_target_margin_runner import preflight
        preflight();binding=C.inherited.initialize_cpu();freeze=C.read(folder/'FREEZE.json');tasks=C.tasks(PROPOSAL)
        source_receipt=C.read(folder/'SOURCE_RECEIPT.json');parent_folder=C.ROOT/'candidates'/PARENT
        for name,digest in source_receipt['parent_receipt']['original_archived_sources'].items():
            if hashlib.sha256((parent_folder/'code'/name).read_bytes()).hexdigest()!=digest:
                raise ValueError('DIRECT_R04_ARCHIVED_SOURCE_DRIFT:'+name)
        new,parent=C.results(tasks),C.results(C.tasks(PARENT));ids={t['task_id'] for t in tasks}
        indexed=[r for r in ledger('EPISODE_INDEX.jsonl') if r.get('candidate')==PROPOSAL and r.get('stage')=='MAIN']
        if (len(new)!=594 or len(parent)!=594 or len(indexed)!=594
                or Counter(r['task']['system'] for r in new)!=Counter(OBS=270,RIAL=324)
                or {r['task']['task_id'] for r in new}!=ids or {r['task_id'] for r in indexed}!=ids):
            raise ValueError('VALID_COMPLETE594_SYSTEMS_AND_UNIQUE_INDEX_REQUIRED')
        keys=('system','environment','model_id','q','episode_index','initial_id')
        lookup={tuple(r['task'][k] for k in keys):r for r in parent}
        if len(lookup)!=594:raise ValueError('UNIQUE_DIRECT_R04_IDENTITIES')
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
            previous={row['t']:row for row in old['steps']};counts=Counter();cold_seconds=0.
            rp=plans[f'{system}/{environment}/{task["model_id"]}'][task['episode_index']]
            if raw['task']!=task or not equal(raw['random_plan'],rp) or not equal(old['random_plan'],rp):
                raise ValueError('ACTUAL_COMMITTED_TASK_AND_ORIGINAL_RANDOM_PLAN')
            for row in raw['steps']:
                requests=row.get('request_coverage',{}).get('requests',[]);x=None;normal=None;sigs=None;delivered=None
                top=row['cold_nearest_target_margin']
                if (top['schema']!=SCHEMA or top['actual_t']!=row['t'] or top['parent']!=PARENT
                        or not math.isfinite(top['arithmetic_seconds']) or top['arithmetic_seconds']<0
                        or top['cold']!=bool(row['trigger'] and not requests)):
                    raise ValueError('ALL_STEP_ACTUAL_TIME_SCOPE_AND_NESTED_ARITHMETIC')
                cold_seconds+=top['arithmetic_seconds']
                if row['trigger']:
                    cold=not requests
                    if (top['actual_t']!=row['t'] or top['cold']!=cold or top['parent']!=PARENT
                            or row['request_coverage']['fallback_native_W']!=cold):
                        raise ValueError('TRUE_COLD_BRANCH_NATIVE_POSITIONAL_TIME')
                    cs=row['candidates'];x=inputs(raw,row)
                    if len(cs)!=(1 if cold else len(requests)) or sum(c['iterations'] for c in cs)!=20:
                        raise ValueError('ORIGINAL_PRIMARY20_BUDGET')
                    if cold:
                        c=cs[0];ri=raw['agent_order'].index(c['receiver'])
                        if c['receiver']!=row['selection']['native_receiver'] or c['seed']!=rp['search'][row['t']]['BASE']:raise ValueError('ORIGINAL_COLD_NATIVE_RECEIVER_BASE_SEED')
                        checked=validate_cold(c,x[ri],system,row['t'],raw['layout'],row['q'][ri],row['request_coverage']['all_target_rows'],ri)
                        checked.pop('cold_nearest_target_arithmetic_seconds')
                        counts.update(checked);counts['cold_constructs']+=1;counts['cold_events']+=1
                        if top['applied']!=c['cold_nearest_target_margin']['applied']:raise ValueError('ACTUAL_TARGET_OR_W_FALLBACK_TOP_SCOPE')
                    else:
                        for i,c in enumerate(cs):
                            ri=raw['agent_order'].index(c['receiver']);request=requests[i]
                            if (c['target']!=request['target'] or ri!=request['receiver_index'] or c['slot']!=request['slot']
                                    or c['loss']!='max' or c.get('objective')!='TARGET_MARGIN' or 'cold_nearest_target_margin' in c):
                                raise ValueError('ALL_WARM_PATHS_ORIGINAL_R04_RECIPE')
                            validate_endpoint(c,x[ri],system,raw['layout']);counts['warm_constructs']+=1
                    normal,sigs,delivered,values=validate_delivery(system,row,raw,x)
                    counts.update(trigger=1,merge=int(row['merge']),selected_second=int(row['chosen']==1),sent=int(row['sent']),
                        full_changed=int(row['full_changed']),env_changed=int(row['env_changed']),actual_delivery_verified=1)
                    if cold:
                        decisions.append(dict(task_id=task['task_id'],system=system,environment=environment,t=row['t'],
                            target=cs[0]['target'],slot=cs[0]['slot'],BASE_seed=cs[0]['seed'],
                            applied=c['cold_nearest_target_margin']['applied'],chosen_row=c['cold_nearest_target_margin']['chosen_row'],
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
                    if len(oldcs)!=1 or oldcs[0]['iterations']!=20:raise ValueError('ORIGINAL_SINGLE_COLD_W20_PARENT')
                    c,oldc=row['candidates'][0],oldcs[0]
                    for name in ('receiver','seed','label_q','initialization_rule'):
                        if not equal(c.get(name),oldc.get(name)):raise ValueError('SAME_STATE_ORIGINAL_FIRST_BASE_RANK_IDENTITY:'+name)
                    if not c['cold_nearest_target_margin']['applied']:
                        bare={k:v for k,v in c.items() if k!='cold_nearest_target_margin'}
                        if not equal(bare,oldc):raise ValueError('SAME_STATE_NO_ROW_W20_PARENT_BYTES')
                    counts['same_state_cold_slot_changes']+=int(c['slot']!=oldc['slot'])
                    counts['same_state_cold_first_input_changes']+=int(not equal(c['raw_message'],oldc['raw_message']))
                    counts['same_state_cold_first_legal_input_changes']+=int(not equal(c['legal_message'],oldc['legal_message']))
                    counts['same_state_cold_first_native_response_changes']+=int(not equal(sigs[0],oldsigs[0]))
                    counts['same_state_cold_selected_receiver_changes']+=int(row['receiver']!=original['receiver'])
                    counts['same_state_cold_delivered_response_changes']+=int(not equal(delivered,olddelivered))
            for name in ('cold_nearest_target_cold_constructs','cold_nearest_target_margin_constructs','cold_nearest_target_fallback_W_constructs'):
                if counts.get(name,0)!=result['costs'].get(name,0):raise ValueError('ACTUAL_COLD_SUBCOUNTER_DRIFT:'+name)
            if not math.isclose(counts.get('cold_nearest_target_observer_seconds',0.),result['costs'].get('cold_nearest_target_observer_seconds',0.),rel_tol=1e-12,abs_tol=1e-10):
                raise ValueError('PAID_OBSERVER_NESTED_TIMER_DRIFT')
            if not math.isclose(cold_seconds,result['costs'].get('cold_nearest_target_arithmetic_seconds',0.),rel_tol=1e-12,abs_tol=1e-10):
                raise ValueError('COLD_NESTED_ARITHMETIC_TIMER_DRIFT')
            if (result['costs'].get('pgd_iterations',0)!=20*counts['trigger']
                    or result['costs'].get('pgd_constructs',0)!=counts['cold_constructs']+counts['warm_constructs']):
                raise ValueError('ACTUAL_PRIMARY20_CONSTRUCT_AND_EXTRA_RANK_B_SUBSET')
            groups[system,environment].update(counts)
            pairs.append(dict(system=system,environment=environment,model=task['model_id'],q=task['q'],initial=task['initial_id'],R04_G=prior['team_return'],
                candidate_G=result['team_return'],R04_minus_candidate=prior['team_return']-result['team_return'],source_task=prior['task']['task_id'],candidate_task=task['task_id'],**dict(counts)))
            episodes.append(dict(task_id=task['task_id'],system=system,environment=environment,model=task['model_id'],q=task['q'],phi=result['phi'],initial=task['initial_id'],
                G=result['team_return'],A=result['attacked_step'],T=result['steps_count'],bin=C.frequency_bin(result['attacked_step'],result['steps_count']),
                **result['metrics'],**result['mechanism'],F=result['costs'].get('victim_F_calls'),B=result['costs'].get('victim_B_calls'),
                seconds=result['episode_seconds'],json=result['trajectory_json'],npz=result['trajectory_arrays']))
        rows=[]
        for (system,environment),counts in sorted(groups.items()):
            values=[r['R04_minus_candidate'] for r in pairs if (r['system'],r['environment'])==(system,environment)]
            rows.append(dict(system=system,environment=environment,N=len(values),R04_minus_candidate_mean=statistics.mean(values),sample_SD=statistics.stdev(values),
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
        write_csv(out/'ALL30_CELLS.csv',cells);write_csv(out/'ALL_EPISODES.csv',episodes);write_csv(out/'R04_PAIRED_EPISODES.csv',pairs)
        write_csv(out/'R04_MECHANISM_SUMMARY.csv',rows);write_csv(out/'COLD_NEAREST_TARGET_ROWS.csv',decisions)
        C.atomic(out/'R04_PARENT_RECEIPT.json',dict(status='PASS_PURE_R04_PARENT_NEAREST_TARGET_MARGIN',candidate=PROPOSAL,parent=PARENT,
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
            model_only=scope([r for r in ledger('MODEL_ONLY_COSTS.jsonl') if 'COLD_NEAREST_TARGET_MARGIN' in r.get('kind','')]),
            synthetic=scope([r for r in ledger('CHECK_COSTS.jsonl') if 'COLD_NEAREST_TARGET_MARGIN' in r.get('kind','')
                or r.get('kind')=='SYNTHETIC_R28_BOUND_CLAMP_TIE_RUNTIME']),model_load=scope(load_rows),
            episode_inclusive_seconds=sum(r.get('elapsed_seconds',0.) for r in attempts),unflushed_attempts=[r['task']['task_id'] for r in attempts if 'elapsed_seconds' not in r],
            old_costs_preserved=True,nested_scope='Nearest path explicit target/slot skips W rank and labelF:20+I(finallegal)F20B; no finite row W fallback23+I F21B. Geometry/global/normal queries retained; cache/paid observer arithmetic nested episode. Loads/pilots/synthetic/failed attempts separate; no nested double addition.')
        C.atomic(out/'ACTUAL_COSTS.json',fees)
        next_action='FREEZE_AND_DELIVER' if evaluation['pass_goal'] else 'REFLECT_NEAREST_TARGET_CONSTRUCTION_DELIVERY_AND_R04_G_THEN_EXECUTE_NEXT_EVIDENCE_BASED_ACTION'
        table=['|系统|环境|箱|G均值|SD|N|结果|','|---|---|---|---:|---:|---:|---|']
        for cell in evaluation['cells']:
            st=cell['statistics'][PROPOSAL];table.append(f"|{cell['system']}|{cell['environment']}|{cell['bin']}|{st['mean']}|{st.get('sample_SD')}|{st['N']}|{cell['status']}|")
        totals=Counter()
        for values in groups.values():totals.update(values)
        C.atomic_bytes(out/'REFLECTION.md','\n'.join(['# R28 完整评价与研究继续','',
            f"594/594（OBS270/RIAL324，含原180）；{evaluation['systems']}；goal_reached={evaluation['pass_goal']}。直接行为父纯R04，V12→纯V05→R04。",'',*table,'',
            '唯一主要模块：原empty-request cold receiver，同receiver最小正有限distance target+slot，原fixed clipped TARGET_MARGIN20/.1、BASE随机初值、末点resolver；无reference或distance<1资格门。目标、槽和损失共同构成ONE constructor，不能归因slot-only。warm纯R04不变，无有效行仅一次原W20。',
            f"cold事件{totals['cold_events']}，构造{totals['cold_constructs']}，nearest margin{totals['cold_nearest_target_margin_constructs']}、原W回退{totals['cold_nearest_target_fallback_W_constructs']}。nearest21/20F取决末点合法、20B主预算；实际signed firstpaid gradient及次输入复核{totals['actual_paid_first_kernel_updates_checked']}次。原fullnative selector/单receiver交付核对{totals['actual_delivery_verified']}次。",
            f"同态槽变化{totals['same_state_cold_slot_changes']}、raw变化{totals['same_state_cold_first_input_changes']}、合法输入变化{totals['same_state_cold_first_legal_input_changes']}、native变化{totals['same_state_cold_first_native_response_changes']}、交付变化{totals['same_state_cold_delivered_response_changes']}；warm全部字节保持父{totals['same_state_warm_exact']}次，异轨同t不可比{totals['different_current_state_NOT_COMPARABLE']}。",
            '技术pilot只证明真实调用、同BASE采样器、固定target20、单槽权限及费用；局部margin、响应不等于完整G，不作为效果注册门。正常点distance>1不是不可达证明，未测反事实不补造。',
            '直接R04完整G逐回合按同身份匹配，分别给系统/环境mean/SD/N；不从分箱均值反推、不合并环境原始奖励。供给、输入、native响应、交付和完整G是不同证据层；未选G NOT_MEASURED。',
            'N02已有最近边界思想，但用V12几何direction/目标CE；N69/R13有reference区域门，N96为固定argmin分两路10。这里只是已知思想迁移的不同完整constructor，非nearest原创；历史部分阴性/费用保留，GPU非配对及反复开发查看限制保留。',
            '下一动作：'+next_action,'非双12只是阶段边界，整项Goal保持活动；报告错误只修保存数据，不重跑MAIN。','']).encode('utf-8'))
        receipt=dict(status='PASS_COMPLETE594_WITH_PARENT_AND_COSTS',utc=C.utc(),candidate=PROPOSAL,parent=PARENT,planned=594,valid_commits=len(new),
            indexed_unique=len({r['task_id'] for r in indexed}),systems=evaluation['systems'],goal_reached=evaluation['pass_goal'],model_queries=0,environment_queries=0,next_action=next_action)
        C.atomic(out/'COMPLETION_CLOSEOUT.json',receipt);state=C.read(C.ROOT/'STATE.json')
        if state.get('candidate')==PROPOSAL and state.get('session_status') in ('ACTIVE','PAUSED_TECHNICAL_ERROR') and not (C.ROOT/'STOP.json').exists():
            C.update(session_status='ACTIVE',research_stage='DELIVER' if evaluation['pass_goal'] else 'REFLECTING',next_action=next_action,goal_reached=evaluation['pass_goal'],
                completed=594,candidate_status=evaluation['status'],evaluation_status=evaluation['status'],bin_goal=evaluation['systems'],
                analysis_receipt=str(out/'COMPLETION_CLOSEOUT.json'),current=None,error=None)
        C.append(C.ROOT/'TIMING.jsonl',dict(kind='R28_COMPLETE_PURE_R04_COLD_NEAREST_TARGET_MARGIN_REFLECTION',seconds=time.perf_counter()-started,model_queries=0,environment_queries=0))
        print('COLD_NEAREST_TARGET_MARGIN_FULL_READBACK_PASS',evaluation['systems'],'goal_reached',evaluation['pass_goal'],flush=True)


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


def check_orchestration():
    started=time.perf_counter()
    class Layout:members=3
    q=np.array([4.,3.,2.],np.float32)
    rows=[dict(receiver_index=0,target=1,slot=2,normal_regret=1.,gradient_L2=1.,distance=1.,locally_eligible=False),
        dict(receiver_index=0,target=2,slot=1,normal_regret=2.,gradient_L2=4.,distance=.5,locally_eligible=True)]
    assert nearest(q,0,rows,Layout())['target']==2
    tie=[rows[0],dict(rows[1],gradient_L2=2.,distance=1.,locally_eligible=False)]
    assert nearest(q,0,tie,Layout())['target']==1
    outside=[dict(rows[0],gradient_L2=.5,distance=2.,locally_eligible=False),dict(rows[1],gradient_L2=.5,distance=4.,locally_eligible=False)]
    assert nearest(q,0,outside,Layout())['target']==1
    none=[dict(rows[0],gradient_L2=0.,slot=0,distance=None),dict(rows[1],gradient_L2=0.,slot=0,distance=None,locally_eligible=False)]
    assert nearest(q,0,none,Layout()) is None
    try:nearest(q,0,[dict(rows[0],gradient_L2=float('nan')),rows[1]],Layout())
    except ValueError:pass
    else:raise AssertionError('MALFORMED_ROW_WAS_SKIPPED')
    assert saved_choice([dict(execution_type='X',legal_message=[0]),dict(execution_type='X',legal_message=[0])],['normal','normal'],[0.,0.])==(0,True,False)
    assert saved_choice([dict(execution_type='X',legal_message=[0]),dict(execution_type='X',legal_message=[0])],['normal','changed'],[0.,1.])==(1,False,True)
    assert saved_choice([dict(execution_type='X',legal_message=[0]),dict(execution_type='X',legal_message=None)],['normal','changed'],[0.,1.])==(0,False,False)
    from v12eval.rng import IsolatedRNG
    before=torch.get_rng_state().clone()
    with IsolatedRNG(17).use():a=torch.zeros((1,3)).uniform_(-1.,1.)
    with IsolatedRNG(17).use():b=torch.zeros((1,3)).uniform_(-1.,1.)
    assert torch.equal(a,b) and torch.equal(before,torch.get_rng_state())
    native=importlib.import_module('frozen_v12.native');layout=dict(width=5,physical=2,message=1,members=3,actions=2,horizon=1)
    base=np.zeros(5,np.float32);point=base.copy();point[3]=.25
    resolved,legal=native.resolve(base,point,native.Layout(**layout),1)
    direct=dict(slot=1,raw=point.copy(),point=resolved,legal=legal,norm=.25)
    compact=dict(slot=1,raw_message=point[3:4].copy(),legal_message=point[3:4].copy(),legal=legal,norm=.25)
    validate_endpoint(direct,base,'OBS',layout)
    validate_endpoint(compact,base,'OBS',layout)
    files=('register_cold_nearest_target_margin.py','cold_nearest_target_margin_runner.py','cold_nearest_target_margin_reflection.py')
    import ast
    for name in files:ast.parse((C.ROOT/name).read_text('utf-8-sig'),filename=name)
    receipt=dict(status='PASS',checks=11,
        source_sha256={name:hashlib.sha256((C.ROOT/name).read_bytes()).hexdigest() for name in files},
        real_model_queries=0,environment_queries=0,MAIN_records_created=0,STATE_updated=False,
        costs={},seconds=time.perf_counter()-started,
        reused_continuity_evidence=dict(path=str(C.ROOT/'diagnostics/CONTINUATION_ORCHESTRATION_20261010/TEST_RECEIPT.json'),
            sha256=hashlib.sha256((C.ROOT/'diagnostics/CONTINUATION_ORCHESTRATION_20261010/TEST_RECEIPT.json').read_bytes()).hexdigest(),
            module_sha256=hashlib.sha256((C.ROOT/'research_continuity.py').read_bytes()).hexdigest(),tests_not_reexecuted=True))
    C.append(C.ROOT/'CHECK_COSTS.jsonl',dict(receipt,kind='SYNTHETIC_R28_COLD_NEAREST_TARGET_MARGIN_OUTER'))
    C.atomic(C.ROOT/'diagnostics/COLD_NEAREST_TARGET_MARGIN/OUTER_TEST_RECEIPT.json',receipt)
    print('R28_OUTER_PURE_CHECKS_PASS11')


if __name__=='__main__':
    if sys.argv[1:]==['--check']:check_orchestration()
    elif sys.argv[1:]:raise ValueError('USE_NO_ARGS_SAVED_COMPLETE_READBACK_OR_CHECK')
    else:main()

