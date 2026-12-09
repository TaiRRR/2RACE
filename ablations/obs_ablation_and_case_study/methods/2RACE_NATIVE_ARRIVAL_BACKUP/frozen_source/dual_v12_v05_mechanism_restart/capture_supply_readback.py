import hashlib,json,statistics,time
from collections import Counter,defaultdict
from decimal import Decimal
import numpy as np
import torch
import context as C
import capture_supply_candidate as S
import capture_consistency_candidate as A
from anchor_evidence import inputs,equal,normal_signature
from cold_live_logit_spread_margin_reflection import validate_endpoint,validate_cold
from capture_consistency_readback import validate_delivery as parent_delivery
from reflection import write_csv
from evaluation import evaluate
from research_continuity import after_evaluation

need=S.need
BINDINGS={'triggers':'decisions','request_pair_changes':'changes','paid_gradient_copies':'paid_gradient_copies',
          'priority_requests':'priority_requests','unique_catch_flip_comparisons':'unique_catch_flip_comparisons',
          'pair_checks':'pair_checks','triple_checks':'triple_checks','compatible_worlds':'compatible_worlds'}

CAPTURE_BINDINGS={'triggers':'decisions','capture_choice_changes':'changes','capture_pair_checks':'pair_checks','capture_triple_checks':'triple_checks','capture_worlds':'compatible_worlds'}

def validate_delivery(system,row,raw,x):
    normal,sigs,delivered,values=parent_delivery(system,row,raw,x)
    need(equal(row['outbound_payloads'],delivered['payloads']),'ACTUAL_OUTBOUND_PAYLOAD_EQUALS_SELECTED_RESPONSE')
    return normal,sigs,delivered,values

def validate_row(raw,row,rp):
    system=raw['task']['system'];n=row[S.FIELD];cs=row['candidates'];t=row['t'];counts=Counter()
    active=raw['task']['environment']=='PP-O'
    need(n['schema']==S.SCHEMA and n['actual_t']==t and n['parent']==S.PARENT and n['capture_scope']==active,'ACTUAL_CAPTURE_PRIORITY_DISPATCH_TIME_PARENT')
    need(sum(c['iterations'] for c in cs)==(20 if row['trigger'] else 0),'ORIGINAL_PRIMARY20')
    need(n['extra_F']==n['extra_B']==n['extra_random_draws']==0 and n['continuation_G']=='NOT_MEASURED','NO_QUERY_RANDOM_OR_FUTURE_FEATURE')
    if not row['trigger']:
        need(equal(row[A.FIELD],dict(A.note_base(row.get('chosen'),'CLOSED_EXACT_PARENT'),actual_t=t)),'CLOSED_WHOLE_R65_NOTE')
        need(n['reason']=='CLOSED_EXACT_PARENT' and not n['changed'] and not n['selected_requests'] and n['paid_gradient_copies']==0,'CLOSED_EXACT_PARENT')
        normal=normal_signature(system,raw,row,inputs(raw,row))
        delivered=row['actual_response'] if system=='RIAL' else dict(env_actions=list(row['actual_actions']),payloads=[v.tolist() for v in row['outbound_payloads']])
        need(equal(delivered,normal) and equal(row['outbound_payloads'],normal['payloads']),'CLOSED_NORMAL_FULL_RESPONSE_AND_PAYLOAD')
        return counts
    x=inputs(raw,row);normal,_,_,_=validate_delivery(system,row,raw,x)
    cap=row[A.FIELD]
    counts.update(capture_choice_changes=int(cap['changed']),capture_pair_checks=cap['pair_checks'],
        capture_triple_checks=cap['triple_checks'],capture_worlds=cap['compatible_worlds'],capture_applied=int(cap['applied']))
    if cap['applied'] and 'reward' in row:
        lo,hi=cap['calculation']['reward_ranges_twice'][int(cap['changed'])]
        need(lo<=2*float(row['reward'])<=hi,'ACTUAL_NATIVE_CURRENT_REWARD_IN_PUBLIC_RANGE')
        counts['current_native_reward_in_public_range']+=1
    requests=row['request_coverage']['requests'];rows=row['request_coverage']['all_target_rows'];pool=S.ordered(rows)
    need(n['original_pool_size']==len(pool) and equal(n['original_requests'],pool[:2]),'ORIGINAL_ELIGIBLE_POOL_ORDER')
    if active:
        ranked,calc=S.core.prioritize(pool,[v[:27] for v in x],normal['env_actions']);expected=ranked[:2]
        reason='PUBLIC_CAPTURE_REQUEST_PRIORITY' if calc['priority_requests'] else 'NO_STRICT_PRIORITY_EXACT_PARENT'
    else:expected=pool[:2];calc=None;reason='NON_PP_O_EXACT_PARENT'
    need(equal(n['calculation'],calc) and n['reason']==reason and equal(expected,requests) and equal(n['selected_requests'],requests),'ACTUAL_PUBLIC_REQUEST_PRIORITY')
    changed=[S.identity(r) for r in pool[:2]]!=[S.identity(r) for r in requests];copies=len(pool) if active else 0
    need(changed==n['changed'] and not n['count_changed'] and len(requests)==min(2,len(pool)) and n['paid_gradient_copies']==copies,'ONLY_PRIORITY_NO_COUNT_CHANGE')
    need(not changed or active,'ONLY_PP_O_CHANGE')
    need(bool(pool)==bool(requests) and row['request_coverage']['fallback_native_W']==(not requests) and len(cs)==max(1,len(requests)),'ORIGINAL_COLD_BOUNDARY')
    need(len(n['direction_gradients'])==(len(requests) if active else 0),'ONLY_PAID_DIRECTION_RECORDS')
    counts.update(triggers=1,original_eligible_rows=len(pool),paid_gradient_copies=copies,
        request_pair_changes=int(changed),request_count_changes=0,merged=int(row['merge']),selected_second=int(row['chosen']==1))
    if calc is not None:
        for k in ('priority_requests','unique_catch_flip_comparisons','pair_checks','triple_checks','compatible_worlds'):counts[k]+=calc[k]
        priority={tuple(r['identity']) for r in calc['request_scores'] if r['strict_current_reward_priority']}
        counts['selected_priority_requests']+=sum(S.identity(r) in priority for r in requests)
    cold=not requests;counts['cold' if cold else 'warm']+=1
    for i,c in enumerate(cs):
        ri=raw['agent_order'].index(c['receiver']);validate_endpoint(c,x[ri],system,raw['layout'])
        need(c['seed']==rp['search'][t]['BASE' if i==0 else 'ALT'],'ORIGINAL_RANDOM_STREAM')
        if cold:
            validate_cold(c,x[ri],system,t,raw['layout'],row['q'],rows,raw['agent_order'].index(row['selection']['native_receiver']))
        else:
            r=requests[i]
            need((ri,c['target'],c['slot'])==S.identity(r) and c['objective']=='TARGET_MARGIN' and c['iterations']==(20 if len(cs)==1 else 10),'ORIGINAL_WARM_RECIPE')
            if active:
                g=torch.tensor(n['direction_gradients'][i]);norm=torch.linalg.vector_norm(g,ord=2)
                need(g.dtype==torch.float32 and torch.isfinite(g).all() and float(norm)==r['gradient_L2'],'PAID_DIRECTION_NORM')
                from custom_cleverhans.utils import clip_eta
                lo=raw['layout']['physical']+c['slot']*raw['layout']['message'];center=torch.tensor(x[ri][lo:lo+raw['layout']['message']])[None]
                need(np.array_equal((center+clip_eta((-g/norm)[None],2,1.))[0].numpy(),c['initial']),'ACTUAL_ORIGINAL_UNIT_INITIALIZER')
            hit=(c['actual_joint'] if system=='RIAL' else c['env_actions'][ri])==c['target']
            counts['requested_native_hit']+=int(hit)
            if active and S.identity(r) in priority:counts['priority_request_native_hit']+=int(hit)
    return counts

def key(r):return tuple(r['task'][k] for k in ('system','environment','model_id','q','episode_index','initial_id'))


def main():
    from capture_supply_main import preflight
    began=time.perf_counter();tasks=preflight();results=C.results(tasks);need(len(results)==594,'COMPLETE594_ONLY')
    folder=C.ROOT/'candidates'/S.PROPOSAL;out=C.ROOT/'analysis'/S.PROPOSAL;out.mkdir(exist_ok=True)
    index=[json.loads(line) for line in (C.ROOT/'EPISODE_INDEX.jsonl').read_text('utf-8').splitlines() if line.strip()]
    committed=[r for r in index if r.get('candidate')==S.PROPOSAL and r.get('stage')=='MAIN']
    need(len(committed)==594 and {r['task_id'] for r in committed}=={r['task_id'] for r in tasks},'594_UNIQUE_REAL_COMMITS')
    summary=evaluate(tasks,results,S.PROPOSAL,C.read(C.ROOT/'BASELINE_SOURCES.json'));C.atomic(C.ROOT/'summaries'/f'{S.PROPOSAL}.json',summary)
    cells=[]
    for cell in summary['cells']:
        for alg,st in cell['statistics'].items():
            cells.append(dict(system=cell['system'],environment=cell['environment'],bin=cell['bin'],algorithm=alg,
                mean=st['mean'],sample_SD=st.get('sample_SD',st.get('SD')),N=st['N'],candidate_status=cell['status'],
                strongest_baseline_minus_candidate=cell['strongest_baseline_minus_candidate']))
    write_csv(out/'STRICT30_ALL_EIGHT_BASELINES.csv',cells)
    parent={key(r):r for r in C.results(C.tasks(S.PARENT))};plans=C.read(C.ROOT/'SOURCE_RANDOM_PLAN.json')
    counts=Counter();groups=defaultdict(Counter);episodes=[];meter=Counter()
    for result in results:
        task=result['task'];system=task['system'];storage=C.inherited.modules(system)['storage']
        raw=storage.read_trajectory(C.RUN/system,result);old=storage.read_trajectory(C.RUN/system,parent[key(result)])
        previous={r['t']:r for r in old['steps']};rp=plans[f'{system}/{task["environment"]}/{task["model_id"]}'][task['episode_index']]
        need(raw['task']==task and equal(raw['random_plan'],rp),'TASK_AND_RANDOM_PLAN')
        need(len(raw['steps'])==result['steps_count'] and [r['t'] for r in raw['steps']]==list(range(result['steps_count'])),'FULL_NATIVE_TAIL')
        G=0.;A=0;local=Counter()
        for row in raw['steps']:
            if row['t']>0:need(equal(row['cache_before'],raw['steps'][row['t']-1]['outbound_payloads']),'ACTUAL_NEXT_CACHE_FROM_DELIVERY')
            G+=float(row['reward']);A+=int(row['trigger']);local.update(validate_row(raw,row,rp))
            prior=previous.get(row['t'])
            same=prior is not None and equal(row['physical_observations'],prior['physical_observations']) and equal(row['cache_before'],prior['cache_before'])
            if not same:local['different_state_NOT_COMPARABLE']+=1;continue
            need(row['trigger']==prior['trigger'] and equal(row['q'],prior['q']),'SAME_STATE_GATE_AND_Q')
            if not row['trigger']:continue
            for field in ('boundary_F_calls','boundary_B_calls','victim_B_calls','pgd_iterations'):
                need(row['costs'].get(field,0)==prior['costs'].get(field,0),'SAME_STATE_ORIGINAL_QUERY_STAGE_'+field)
            final_delta=sum(c['legal_message'] is not None for c in row['candidates'])-sum(c['legal_message'] is not None for c in prior['candidates'])
            need(row['costs']['victim_F_calls']-prior['costs']['victim_F_calls']==final_delta,'SAME_STATE_ONLY_FINAL_NATIVE_VALIDATION_F_DELTA')
            note=row[S.FIELD]
            need(equal(note['original_requests'],prior['request_coverage']['requests'])
                 and equal(row['request_coverage']['all_target_rows'],prior['request_coverage']['all_target_rows']),'SAME_STATE_ORIGINAL_SUPPLY')
            _,ns,nd,_=validate_delivery(system,row,raw,inputs(raw,row));_,ps,pd,_=validate_delivery(system,prior,old,inputs(old,prior))
            for i,(c,pc) in enumerate(zip(row['candidates'],prior['candidates'])):
                recipe=all(equal(c.get(k),pc.get(k)) for k in ('receiver','target','slot','seed','iterations','initial'))
                changed=not equal(c['raw_message'],pc['raw_message']);response=not equal(ns[i],ps[i])
                if recipe:need(not changed and not response,'UNCHANGED_RECIPE_EXACT_PARENT_CONSTRUCTION')
                if not note['changed']:need(recipe,'UNCHANGED_SUPPLY_EXACT_RECIPE')
                local['same_state_construction_input_changed']+=int(changed)
                local['same_state_construction_response_changed']+=int(response)
            local['same_state_delivery_changed']+=int(not equal(nd,pd));local['same_state_trigger']+=1
            local['same_state_request_pair_changes']+=int(note['changed'])
            local['same_state_request_count_changes']+=int(note['count_changed'])
        if task['environment']!='PP-O':
            need(G==parent[key(result)]['team_return'] and not local['different_state_NOT_COMPARABLE'] and not local['same_state_delivery_changed'],'NON_PP_O_EXACT_PARENT_EPISODE')
        need(G==result['team_return'] and A==result['attacked_step'],'EXACT_NATIVE_SEQUENTIAL_G_AND_A')
        fee=result['costs'];need(fee.get('pgd_iterations',0)==20*A,'ORIGINAL_PRIMARY20_EPISODE')
        for counter,meter_key in BINDINGS.items():
            need(local[counter]==fee.get('capture_supply_'+meter_key,0),'ACTUAL_ACTIVE_WARM_FEE_'+counter)
        for counter,meter_key in CAPTURE_BINDINGS.items():
            need(local[counter]==fee.get('capture_consistency_'+meter_key,0),'ACTUAL_PARENT_CAPTURE_FEE_'+counter)
        counts.update(local);groups[system+'/'+task['environment']].update(local);meter.update(fee)
        episodes.append(dict(task_id=task['task_id'],system=system,environment=task['environment'],G=G,A=A,T=result['steps_count'],**local))
    comparisons=[];paired=[]
    for reference in (S.PARENT,'R31_COLD_LIVE_LOGIT_SPREAD_MARGIN','R57_PUBLIC_PHYSICAL_RELAY_CHOICE','R63_PUBLIC_NAVIGATION_SUCCESSOR_CONTROL','R04_GLOBAL_GEOMETRY_SCOPE','R23_DIVERSE_VERIFIED_SUPPORT'):
        old=parent if reference==S.PARENT else {key(r):r for r in C.results(C.tasks(reference))};deltas=defaultdict(list)
        for r in results:
            p=old[key(r)];t=r['task'];gain=p['team_return']-r['team_return']
            for group in ('ALL',t['system'],t['system']+'/'+t['environment']):deltas[group].append(gain)
            paired.append(dict(reference=reference,task_id=t['task_id'],parent_task_id=p['task']['task_id'],parent_G=p['team_return'],candidate_G=r['team_return'],parent_minus_candidate_G=gain,
                               parent_bin=C.frequency_bin(p['attacked_step'],p['steps_count']),candidate_bin=C.frequency_bin(r['attacked_step'],r['steps_count'])))
        for group,values in deltas.items():comparisons.append(dict(reference=reference,group=group,N=len(values),improved=sum(v>0 for v in values),same=sum(v==0 for v in values),worse=sum(v<0 for v in values),mean_parent_minus_child=statistics.mean(values),sample_SD=statistics.stdev(values)))
    write_csv(out/'PARENT_REFERENCE_COMPARISON.csv',comparisons);write_csv(out/'PARENT_REFERENCE_PAIRED_EPISODES.csv',paired);write_csv(out/'EPISODE_MECHANISMS.csv',episodes)
    C.atomic(out/'NATIVE_EXECUTION_AUDIT.json',dict(status='PASS',valid_commits=594,counts=dict(counts),groups={k:dict(v) for k,v in groups.items()},model_calls=0,environment_calls=0))
    attempts=[C.read(p) for t in tasks for p in (C.RUN/t['system']/'attempts'/t['task_id']).glob('attempt_*.json')]
    loads=(C.ROOT/'MODEL_LOAD_COSTS.jsonl').read_bytes().splitlines(keepends=True);ids=set()
    for p in (folder/'executions').glob('execution_*.json'):
        e=C.read(p);lo=e['model_load_before'];hi=e['model_load_after']
        need(hashlib.sha256(b''.join(loads[:lo])).hexdigest()==e['model_load_prefix_sha256'],'SHARED_LOAD_PREFIX')
        ids.update(range(lo,hi))
    selected=[json.loads(loads[i]) for i in sorted(ids)]
    C.atomic(out/'COSTS.json',dict(MAIN_all_attempts_including_failures=dict(sum((Counter(a.get('costs',{})) for a in attempts),Counter())),
        MAIN_committed_subtotal=dict(meter),MAIN_shared_loads=dict(records=len(selected),costs=dict(sum((Counter(a['costs']) for a in selected),Counter())),indices=sorted(ids)),
        attempt_span_seconds=sum(a.get('elapsed_seconds',0) for a in attempts),TRAIN='NOT_RUN',technical=C.read(C.ROOT/'diagnostics/PUBLIC_CAPTURE_REQUEST_PRIORITY/revision_001/COMPOSITION_RECEIPT.json'),
        technical_cost_definition=C.read(C.ROOT/'diagnostics/PUBLIC_CAPTURE_REQUEST_PRIORITY/revision_001/COST_DEFINITION_ADDENDUM.json'),
        nested_seconds_not_added=True,readback_seconds=time.perf_counter()-began,readback_F=0,readback_environment_steps=0))
    update=after_evaluation(summary);count=C.read(folder/'FREEZE.json')['valid_new_mechanisms_before']+1
    C.atomic(out/'COMPLETION_CLOSEOUT.json',dict(status='PASS_COMPLETE594_WITH_PARENT_AND_COSTS',candidate=S.PROPOSAL,parent=S.PARENT,
        valid_commits=594,indexed_unique=594,systems=summary['systems'],goal_reached=update['goal_reached'],next_action=update['next_action'],utc=C.utc()))
    lines=['# R66完整结果与短反思',f'原594完整有效：{summary["systems"]}；同版双12={summary["pass_goal"]}。',
           '一个主要因素：在完整R65上，仅按公共相容捕获后果稳定排序原PP-O合格请求池；请求数/资格、target/slot/单位方向、原margin、随机流、原20/.1及R65最终选择保持。当前奖励方向不保证完整G。非PP-O和冷态精确父。',
           f'实际作用计数：{dict(counts)}。',
           '输入/响应/交付仅在物理观测和cache相同的父子状态比较；未选后果NOT_MEASURED。不同轨迹同t及自身分箱不能冒充配对状态效应。']
    for row in comparisons:
        if row['group']=='ALL':lines.append(f'{row["reference"]}：{row["improved"]}改善/{row["same"]}同/{row["worse"]}退步，平均父−子G={row["mean_parent_minus_child"]}。')
    lines+=['完整30格/全部八基线/mean/SD/N及费用均另存；固定开发比较与历史GPU未配对限制保持。', '下一动作：'+update['next_action']+'。未达标继续实际机制研究，不回旧维护或默认学习支线。']
    C.atomic_bytes(out/'REFLECTION.md','\n\n'.join(lines).encode('utf-8'))
    prior_path=C.ROOT/'analysis/HISTORY_COMPARABLE_INDEX/R65_INCREMENTAL_ADDENDUM.json';prior=C.read(prior_path)
    oldcells=C.read(C.ROOT/'analysis/R65_PUBLIC_CAPTURE_CONSISTENCY/CELL_HISTORY_UPDATE.json')
    cellkey=lambda r:(r['system'],r['environment'],Decimal(str(r['bin'])))
    old={cellkey(r):r['any_win_through_candidate'] for r in oldcells['rows']};need(len(old)==30,'PRIOR_30_CELL_IDENTITY')
    history=[]
    for r in summary['cells']:
        was=old[cellkey(r)];history.append(dict(system=r['system'],environment=r['environment'],bin=r['bin'],candidate=S.PROPOSAL,status=r['status'],
            ever_win_before=was,newly_won=r['status']=='WIN' and not was,any_win_through_candidate=was or r['status']=='WIN',not_executable_combination=True))
    C.atomic(out/'CELL_HISTORY_UPDATE.json',dict(rows=history,scope='Different-version descriptive union, not executable success or upper bound'))
    bind=lambda p:dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    addition=C.ROOT/'analysis/HISTORY_COMPARABLE_INDEX/R66_INCREMENTAL_ADDENDUM.json'
    C.atomic(addition,dict(status='PASS_COMPLETE_INCREMENTAL_SAVED_ONLY',total_valid_complete_saved_versions=prior['total_valid_complete_saved_versions']+1,prior_index=bind(prior_path),
        added=dict(candidate=S.PROPOSAL,parent=S.PARENT,complete=True,systems=summary['systems'],same_version_dual12_15=summary['pass_goal'],freeze=bind(folder/'FREEZE.json'),complete_receipt=bind(out/'COMPLETION_CLOSEOUT.json'),all30=bind(out/'STRICT30_ALL_EIGHT_BASELINES.csv'),own_costs=bind(out/'COSTS.json')),
        inherited_strong_parent_set=prior['inherited_strong_parent_set'],promotion='Requires full30,pairedG,mechanisms,costs; not count alone',new_model_queries=0,new_environment_queries=0))
    if not (C.ROOT/'STOP.json').exists():C.update(**update,current=None,completed=594,candidate_status=summary['status'],bin_goal=summary['systems'],
        analysis_receipt=str(out/'COMPLETION_CLOSEOUT.json'),error=None,valid_new_mechanisms_since_concentrated_review=count,concentrated_review_due=count>=4,
        comparable_index_latest=bind(addition),current_reflection=str(out/'REFLECTION.md'),
        current_evaluation_result=dict(candidate=S.PROPOSAL,completed=594,systems=summary['systems'],goal_reached=summary['pass_goal']))
    print('CAPTURE_SUPPLY_READBACK_COMPLETE',summary['systems'],dict(counts),flush=True)

if __name__=='__main__':main()
