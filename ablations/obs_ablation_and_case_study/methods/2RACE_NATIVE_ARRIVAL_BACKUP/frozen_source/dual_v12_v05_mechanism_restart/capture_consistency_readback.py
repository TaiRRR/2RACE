import hashlib,json,statistics,time,importlib
from collections import Counter,defaultdict
from decimal import Decimal
from types import SimpleNamespace
import numpy as np
import context as C
import capture_consistency_candidate as S
from cold_live_logit_spread_margin_reflection import validate_endpoint,validate_cold,validate_delivery as parent_delivery
from navigation_arrival_readback import set_delivery,science
from anchor_evidence import inputs,equal,normal_signature,signature,ordered
from honest_relay_diagnostic import restore
from reflection import write_csv
from evaluation import evaluate
from research_continuity import after_evaluation
need=S.need
def key(r):return tuple(r['task'][k] for k in ('system','environment','model_id','q','episode_index','initial_id'))
P=SimpleNamespace(validate_delivery=parent_delivery)
BINDINGS={}
CAPTURE_BINDINGS={'triggers':'decisions','capture_choice_changes':'changes','capture_pair_checks':'pair_checks','capture_triple_checks':'triple_checks','capture_worlds':'compatible_worlds'}

def validate_delivery(system,row,raw,x):
    n=row[S.FIELD];old=n['original_chosen']
    need(type(old) is int and 0<=old<len(row['candidates']),'ACTUAL_PARENT_CHOICE_INDEX')
    base=set_delivery(system,row,raw,x,old)
    normal,sigs,parent_delivered,values=parent_delivery(system,base,raw,x)
    obs,native_normal,data=restore(system,raw,base)
    native=importlib.import_module('frozen_v12.native' if system=='OBS' else 'frozen_rial_v12.native')
    public=SimpleNamespace(alias=raw['task']['environment'],layout=native.Layout(**raw['layout']),agents=raw['agent_order'])
    chosen,expected_note=S.choose(public,obs,native_normal,data,row['t']);expected_note['actual_t']=row['t']
    need(equal(n,expected_note) and row['chosen']==chosen,'EXACT_PUBLIC_CAPTURE_CHOICE_NOTE')
    expected=set_delivery(system,row,raw,x,chosen)
    actual=row['actual_response'] if system=='RIAL' else dict(env_actions=list(row['actual_actions']),payloads=[v.tolist() for v in row['outbound_payloads']])
    need(equal(actual,sigs[chosen]) and equal(row['outbound_payloads'],expected['outbound_payloads']),'ONLY_ACTUAL_LEGAL_RESPONSE_DELIVERED')
    for k in ('receiver','sent','env_changed','full_changed'):need(equal(row[k],expected[k]),'DELIVERY_METADATA_'+k)
    return normal,sigs,actual,values

def validate_row(raw,row,rp):
    n=row[S.FIELD];t=row['t'];system=raw['task']['system'];cs=row['candidates'];counts=Counter()
    need(n['schema']==S.SCHEMA and n['parent']==S.PARENT and n['actual_t']==t,'ACTUAL_CAPTURE_SCHEMA_PARENT_TIME')
    need(n['extra_F']==n['extra_B']==n['extra_random_draws']==n['queried_environment_transitions']==0 and n['unselected_G']=='NOT_MEASURED','NO_QUERY_FUTURE_OR_EVALUATOR_INPUT')
    need(sum(c['iterations'] for c in cs)==(20 if row['trigger'] else 0),'ORIGINAL_TOTAL20')
    if not row['trigger']:
        need(equal(n,dict(S.note_base(row.get('chosen'),'CLOSED_EXACT_PARENT'),actual_t=t)),'CLOSED_EXACT_PARENT');return counts
    x=inputs(raw,row);validate_delivery(system,row,raw,x);req=row['request_coverage']['requests'];rows=row['request_coverage']['all_target_rows']
    need(equal(req,ordered(rows)[:2]),'EXACT_ORIGINAL_R31_REQUESTS')
    cold=not req;need(row['request_coverage']['fallback_native_W']==cold and len(cs)==max(1,len(req)),'ORIGINAL_COLD_AND_COUNT')
    for i,c in enumerate(cs):
        ri=raw['agent_order'].index(c['receiver']);validate_endpoint(c,x[ri],system,raw['layout']);need(c['seed']==rp['search'][t]['BASE' if i==0 else 'ALT'],'ORIGINAL_SEED')
        if cold:validate_cold(c,x[ri],system,t,raw['layout'],row['q'],rows,raw['agent_order'].index(row['selection']['native_receiver']))
        else:
            r=req[i];need((ri,c['target'],c['slot'])==tuple(r[k] for k in ('receiver_index','target','slot')) and c['iterations']==(20 if len(req)==1 else 10) and c['objective']=='TARGET_MARGIN','ORIGINAL_WARM_RECIPE')
    counts.update(triggers=1,capture_applied=int(n['applied']),capture_choice_changes=int(n['changed']),
        capture_pair_checks=n['pair_checks'],capture_triple_checks=n['triple_checks'],capture_worlds=n['compatible_worlds'])
    counts['cold' if cold else 'warm']+=1;counts['merged']+=int(row['merge'])
    if n['applied'] and 'reward' in row:
        lo,hi=n['calculation']['reward_ranges_twice'][int(n['changed'])]
        need(lo<=2*float(row['reward'])<=hi,'ACTUAL_CURRENT_NATIVE_REWARD_IN_PUBLIC_RANGE')
        counts['current_native_reward_in_public_range']+=1
    return counts


def main():
    from capture_consistency_main import preflight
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
            need(equal(row['request_coverage'],prior['request_coverage']),'SAME_STATE_EXACT_PARENT_REQUESTS')
            need(row['costs']['victim_F_calls']==prior['costs']['victim_F_calls'] and row['costs']['victim_B_calls']==prior['costs']['victim_B_calls'],'SAME_STATE_EXACT_PARENT_NATIVE_FEES')
            _,ns,nd,_=validate_delivery(system,row,raw,inputs(raw,row));_,ps,pd,_=P.validate_delivery(system,prior,old,inputs(old,prior))
            need(equal(science(row['candidates']),science(prior['candidates'])) and equal(ns,ps),'SAME_STATE_EXACT_CONSTRUCTIONS_AND_FULL_RESPONSES')
            local['same_state_construction_input_changed']+=0;local['same_state_construction_response_changed']+=0
            changed=not equal(nd,pd);note=row[S.FIELD]
            need(changed==note['changed'],'SAME_STATE_FINAL_CHOICE_DELIVERY_BINDING')
            local['same_state_delivery_changed']+=int(changed);local['same_state_trigger']+=1
            local['same_state_capture_choice_changes']+=int(note['changed'])
        if task['environment']!='PP-O':
            need(G==parent[key(result)]['team_return'] and not local['different_state_NOT_COMPARABLE'] and not local['same_state_delivery_changed'],'NON_PP_O_EXACT_PARENT_EPISODE')
        need(G==result['team_return'] and A==result['attacked_step'],'EXACT_NATIVE_SEQUENTIAL_G_AND_A')
        fee=result['costs'];need(fee.get('pgd_iterations',0)==20*A,'ORIGINAL_PRIMARY20_EPISODE')
        for counter,meter_key in BINDINGS.items():
            need(local[counter]==fee.get('public_physical_relay_'+meter_key,0),'ACTUAL_ACTIVE_WARM_FEE_'+counter)
        for counter,meter_key in CAPTURE_BINDINGS.items():
            need(local[counter]==fee.get('capture_consistency_'+meter_key,0),'ACTUAL_TIMING_CHOICE_FEE_'+counter)
        counts.update(local);groups[system+'/'+task['environment']].update(local);meter.update(fee)
        episodes.append(dict(task_id=task['task_id'],system=system,environment=task['environment'],G=G,A=A,T=result['steps_count'],**local))
    comparisons=[];paired=[]
    for reference in (S.PARENT,'R63_PUBLIC_NAVIGATION_SUCCESSOR_CONTROL','R57_PUBLIC_PHYSICAL_RELAY_CHOICE','R04_GLOBAL_GEOMETRY_SCOPE','R23_DIVERSE_VERIFIED_SUPPORT'):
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
        attempt_span_seconds=sum(a.get('elapsed_seconds',0) for a in attempts),TRAIN='NOT_RUN',technical=C.read(C.ROOT/'diagnostics/PUBLIC_CAPTURE_CONSISTENCY/revision_001/TECHNICAL_RECEIPT.json'),
        nested_seconds_not_added=True,readback_seconds=time.perf_counter()-began,readback_F=0,readback_environment_steps=0))
    update=after_evaluation(summary);count=C.read(folder/'FREEZE.json')['valid_new_mechanisms_before']+1
    C.atomic(out/'COMPLETION_CLOSEOUT.json',dict(status='PASS_COMPLETE594_WITH_PARENT_AND_COSTS',candidate=S.PROPOSAL,parent=S.PARENT,
        valid_commits=594,indexed_unique=594,systems=summary['systems'],goal_reached=update['goal_reached'],next_action=update['next_action'],utc=C.utc()))
    lines=['# R65完整结果与短反思',f'原594完整有效：{summary["systems"]}；同版双12={summary["pass_goal"]}。',
           '一个主要因素：保留完整R31，仅在PP-O两实际合法响应之间按公共视图相容集的当步捕获奖励差严格支配选择；不确定或并列精确父回退。位置/猎物身份及重叠数量保持集合不确定性，未读私有状态。原生size端点语义保留。没有额外F/B、PGD、TRAIN；约束算术另计。当步严格差不保证完整G更低。',
           f'实际作用计数：{dict(counts)}。',
           '仅同公共状态/cache比较输入响应交付；未选完整后果NOT_MEASURED。自身分箱变化不等于同样本配对效应。']
    for row in comparisons:
        if row['group']=='ALL':lines.append(f'{row["reference"]}：{row["improved"]}改善/{row["same"]}同/{row["worse"]}退步，平均父−子G={row["mean_parent_minus_child"]}。')
    lines+=['完整30格/全部八基线/mean/SD/N及费用均另存；固定开发比较与历史GPU未配对限制保持。', '下一动作：'+update['next_action']+'。未达标继续实际机制研究，不回旧维护或默认学习支线。']
    C.atomic_bytes(out/'REFLECTION.md','\n\n'.join(lines).encode('utf-8'))
    prior_path=C.ROOT/'analysis/HISTORY_COMPARABLE_INDEX/R64_INCREMENTAL_ADDENDUM.json';prior=C.read(prior_path)
    oldcells=C.read(C.ROOT/'analysis/R64_PUBLIC_CLEARANCE_COST_CHOICE/CELL_HISTORY_UPDATE.json')
    cellkey=lambda r:(r['system'],r['environment'],Decimal(str(r['bin'])))
    old={cellkey(r):r['any_win_through_candidate'] for r in oldcells['rows']};need(len(old)==30,'PRIOR_30_CELL_IDENTITY')
    history=[]
    for r in summary['cells']:
        was=old[cellkey(r)];history.append(dict(system=r['system'],environment=r['environment'],bin=r['bin'],candidate=S.PROPOSAL,status=r['status'],
            ever_win_before=was,newly_won=r['status']=='WIN' and not was,any_win_through_candidate=was or r['status']=='WIN',not_executable_combination=True))
    C.atomic(out/'CELL_HISTORY_UPDATE.json',dict(rows=history,scope='Different-version descriptive union, not executable success or upper bound'))
    bind=lambda p:dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    addition=C.ROOT/'analysis/HISTORY_COMPARABLE_INDEX/R65_INCREMENTAL_ADDENDUM.json'
    C.atomic(addition,dict(status='PASS_COMPLETE_INCREMENTAL_SAVED_ONLY',total_valid_complete_saved_versions=prior['total_valid_complete_saved_versions']+1,prior_index=bind(prior_path),
        added=dict(candidate=S.PROPOSAL,parent=S.PARENT,complete=True,systems=summary['systems'],same_version_dual12_15=summary['pass_goal'],freeze=bind(folder/'FREEZE.json'),complete_receipt=bind(out/'COMPLETION_CLOSEOUT.json'),all30=bind(out/'STRICT30_ALL_EIGHT_BASELINES.csv'),own_costs=bind(out/'COSTS.json')),
        inherited_strong_parent_set=prior['inherited_strong_parent_set'],promotion='Requires full30,pairedG,mechanisms,costs; not count alone',new_model_queries=0,new_environment_queries=0))
    if not (C.ROOT/'STOP.json').exists():C.update(**update,current=None,completed=594,candidate_status=summary['status'],bin_goal=summary['systems'],
        analysis_receipt=str(out/'COMPLETION_CLOSEOUT.json'),error=None,valid_new_mechanisms_since_concentrated_review=count,concentrated_review_due=count>=4,
        comparable_index_latest=bind(addition),current_reflection=str(out/'REFLECTION.md'),
        current_evaluation_result=dict(candidate=S.PROPOSAL,completed=594,systems=summary['systems'],goal_reached=summary['pass_goal']))
    print('CAPTURE_CONSISTENCY_READBACK_COMPLETE',summary['systems'],dict(counts),flush=True)

if __name__=='__main__':main()
