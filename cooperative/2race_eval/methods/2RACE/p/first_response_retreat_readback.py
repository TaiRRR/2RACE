import hashlib,json,statistics,time
from collections import Counter,defaultdict
from decimal import Decimal
import context as C
import first_response_retreat_candidate as S
from anchor_evidence import inputs,equal
from first_response_retreat_readback_core import validate_row,validate_delivery,parent_delivery,BINDINGS
from reflection import write_csv
import capture_supply_readback as R66
from evaluation import evaluate
from research_continuity import after_evaluation
need=S.need

def key(r):return tuple(r['task'][k] for k in ('system','environment','model_id','q','episode_index','initial_id'))


def main():
    from first_response_retreat_main import preflight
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
            if row['t']>0:need(equal(row['cache_before'],raw['steps'][row['t']-1]['outbound_payloads']),'ACTUAL_NEXT_CACHE')
            G+=float(row['reward']);A+=int(row['trigger']);local.update(validate_row(raw,row,rp))
            prior=previous.get(row['t'])
            same=prior is not None and equal(row['physical_observations'],prior['physical_observations']) and equal(row['cache_before'],prior['cache_before'])
            if not same:local['different_state_NOT_COMPARABLE']+=1;continue
            need(row['trigger']==prior['trigger'] and equal(row['q'],prior['q']),'SAME_STATE_GATE_AND_Q')
            if not row['trigger']:continue
            note=row[S.FIELD]
            _,ns,nd,_=validate_delivery(system,row,raw,inputs(raw,row));_,ps,pd,_=parent_delivery(system,prior,old,inputs(old,prior))
            if not note['applied']:
                need(equal(row['request_coverage']['requests'],prior['request_coverage']['requests'])
                     and equal(row['request_coverage']['all_target_rows'],prior['request_coverage']['all_target_rows']),'SAME_STATE_PARENT_SUPPLY')
                need(len(row['candidates'])==len(prior['candidates']),'PARENT_FALLBACK_COUNT')
                for c,pc in zip(row['candidates'],prior['candidates']):
                    for field in ('receiver','target','slot','seed','iterations','initial','raw_message','legal_message','norm'):
                        need(equal(c.get(field),pc.get(field)),'EXACT_PARENT_'+field)
                need(equal(ns,ps) and equal(nd,pd),'EXACT_PARENT_DELIVERY')
            else:
                local['same_state_retreat_triggers']+=1
                local['same_state_new_full_response']+=int(not any(equal(ns[1],v) for v in ps))
                for field in ('receiver','target','slot','seed','iterations','initial','raw_message','legal_message','norm'):
                    need(equal(row['candidates'][0].get(field),prior['candidates'][0].get(field)),'EXACT_PAID_FIRST_'+field)

                from public_navigation_arrival import next_goal_flags
                physical=[v[:27] for v in inputs(raw,row)]
                old_goal=sum(next_goal_flags(physical,pd['env_actions']))
                new_goal=sum(next_goal_flags(physical,nd['env_actions']))
                local['same_input_fewer_immediate_goal_members']+=int(new_goal<old_goal)
                local['same_input_equal_immediate_goal_members']+=int(new_goal==old_goal)
                local['same_input_more_immediate_goal_members']+=int(new_goal>old_goal)
            local['same_state_delivery_changed']+=int(not equal(nd,pd));local['same_state_trigger']+=1
        need(G==result['team_return'] and A==result['attacked_step'],'EXACT_NATIVE_SEQUENTIAL_G_AND_A')
        fee=result['costs'];need(fee.get('pgd_iterations',0)==20*A,'ORIGINAL_PRIMARY20_EPISODE')
        for counter,meter_key in BINDINGS.items():
            need(local[counter]==fee.get(meter_key,0),'ACTUAL_ACTIVE_WARM_FEE_'+counter)
        for counter,meter_key in R66.BINDINGS.items():
            need(local['parent_supply_'+counter]==fee.get('capture_supply_'+meter_key,0),'INHERITED_R66_FEE_'+counter)
        counts.update(local);groups[system+'/'+task['environment']].update(local);meter.update(fee)
        episodes.append(dict(task_id=task['task_id'],system=system,environment=task['environment'],G=G,A=A,T=result['steps_count'],**local))
    comparisons=[];paired=[]
    for reference in (S.PARENT,'R31_COLD_LIVE_LOGIT_SPREAD_MARGIN','R04_GLOBAL_GEOMETRY_SCOPE','R81_PUBLIC_EXPOSURE_REGION_ACTUATOR','R82_PUBLIC_NAVIGATION_RETREAT_REGION'):
        old=parent if reference==S.PARENT else {key(r):r for r in C.results(C.tasks(reference))};deltas=defaultdict(list)
        for r in results:
            p=old[key(r)];t=r['task'];gain=p['team_return']-r['team_return']
            for group in ('ALL',t['system'],t['system']+'/'+t['environment']):deltas[group].append(gain)
            paired.append(dict(reference=reference,task_id=t['task_id'],parent_task_id=p['task']['task_id'],parent_G=p['team_return'],candidate_G=r['team_return'],parent_minus_candidate_G=gain,
                               parent_bin=C.frequency_bin(p['attacked_step'],p['steps_count']),candidate_bin=C.frequency_bin(r['attacked_step'],r['steps_count'])))
        for group,values in deltas.items():comparisons.append(dict(reference=reference,group=group,N=len(values),improved=sum(v>0 for v in values),same=sum(v==0 for v in values),worse=sum(v<0 for v in values),mean_parent_minus_child=statistics.mean(values) if '/' in group else None,sample_SD=statistics.stdev(values) if '/' in group else None,amplitude_scope='WITHIN_SYSTEM_ENVIRONMENT' if '/' in group else 'NOT_APPLICABLE_MIXED_REWARD_UNITS'))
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
        attempt_span_seconds=sum(a.get('elapsed_seconds',0) for a in attempts),TRAIN='NOT_RUN',technical=C.read(C.ROOT/'diagnostics/FIRST_RESPONSE_RETREAT_PROGRAM/TECHNICAL_RECEIPT.json'),
        preparation_cost_sources=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in
            sorted((C.ROOT/'diagnostics/FIRST_RESPONSE_RETREAT_PROGRAM').rglob('*.json')) if p.name!='PROMOTION_DECISION.json'],
        preparation_cost_rule='Two predeclared real checks counted once in TECHNICAL_RECEIPT (2 loads,65F,118B,40PGD,0 environment). Saved R66 supply census is not new evaluation. Raw COSTS ledger overlaps. Synthetic/failed/source/readback costs separate; no repeated shared loading or nested clock sum.',
        nested_seconds_not_added=True,readback_seconds=time.perf_counter()-began,readback_F=0,readback_environment_steps=0))
    update=after_evaluation(summary);count=C.read(folder/'FREEZE.json')['valid_new_mechanisms_before']+1
    C.atomic(out/'COMPLETION_CLOSEOUT.json',dict(status='PASS_COMPLETE594_WITH_PARENT_AND_COSTS',candidate=S.PROPOSAL,parent=S.PARENT,
        valid_commits=594,indexed_unique=594,systems=summary['systems'],goal_reached=update['goal_reached'],next_action=update['next_action'],utc=C.utc()))
    lines=['# R83完整结果与短反思',f'原594完整有效：{summary["systems"]}；同版双12={summary["pass_goal"]}。',
           '完整父R66；Nav暖双路径保留原第一10步真实响应，依其实际响应及公共历史支持构造剩余ALT10的严格团队退离组；第二程序真实实现才交付，否则保留第一。冷/单/无有限组/其他任务保留完整R66。不推断未运行原第二结果或完整G。',
           f'实际作用计数：{dict(counts)}。',
           '当前输入/响应/交付比较仅在物理观测和cache相同处；公共历史可能不同，不能视为同历史反事实。未选后果NOT_MEASURED。不同轨迹同t及自身分箱不能冒充配对状态效应。']
    for row in comparisons:
        if row['group']=='ALL':lines.append(f'{row["reference"]}：{row["improved"]}改善/{row["same"]}同/{row["worse"]}退步；不同环境量纲不合并解释，分环境幅度见配套表。')
    lines+=['完整30格/全部八基线/mean/SD/N及费用均另存；固定开发比较与历史GPU未配对限制保持。', '下一动作：'+update['next_action']+'。未达标继续实际机制研究，不回旧维护或默认学习支线。']
    C.atomic_bytes(out/'REFLECTION.md','\n\n'.join(lines).encode('utf-8'))
    prior_path=C.ROOT/'analysis/HISTORY_COMPARABLE_INDEX/R82_INCREMENTAL_ADDENDUM.json';prior=C.read(prior_path)
    oldcells=C.read(C.ROOT/'analysis/R82_PUBLIC_NAVIGATION_RETREAT_REGION/CELL_HISTORY_UPDATE.json')
    cellkey=lambda r:(r['system'],r['environment'],Decimal(str(r['bin'])))
    old={cellkey(r):r['any_win_through_candidate'] for r in oldcells['rows']};need(len(old)==30,'PRIOR_30_CELL_IDENTITY')
    history=[]
    for r in summary['cells']:
        was=old[cellkey(r)];history.append(dict(system=r['system'],environment=r['environment'],bin=r['bin'],candidate=S.PROPOSAL,status=r['status'],
            ever_win_before=was,newly_won=r['status']=='WIN' and not was,any_win_through_candidate=was or r['status']=='WIN',not_executable_combination=True))
    C.atomic(out/'CELL_HISTORY_UPDATE.json',dict(rows=history,scope='Different-version descriptive union, not executable success or upper bound'))
    bind=lambda p:dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    addition=C.ROOT/'analysis/HISTORY_COMPARABLE_INDEX/R83_INCREMENTAL_ADDENDUM.json'
    C.atomic(addition,dict(status='PASS_COMPLETE_INCREMENTAL_SAVED_ONLY',total_valid_complete_saved_versions=prior['total_valid_complete_saved_versions']+1,prior_index=bind(prior_path),
        added=dict(candidate=S.PROPOSAL,parent=S.PARENT,complete=True,systems=summary['systems'],same_version_dual12_15=summary['pass_goal'],freeze=bind(folder/'FREEZE.json'),complete_receipt=bind(out/'COMPLETION_CLOSEOUT.json'),all30=bind(out/'STRICT30_ALL_EIGHT_BASELINES.csv'),own_costs=bind(out/'COSTS.json')),
        inherited_strong_parent_set=prior['inherited_strong_parent_set'],promotion='Requires full30,pairedG,mechanisms,costs; not count alone',new_model_queries=0,new_environment_queries=0))
    if not (C.ROOT/'STOP.json').exists():C.update(**update,current=None,completed=594,candidate_status=summary['status'],bin_goal=summary['systems'],
        analysis_receipt=str(out/'COMPLETION_CLOSEOUT.json'),analysis_receipt_sha256=bind(out/'COMPLETION_CLOSEOUT.json')['sha256'],error=None,valid_new_mechanisms_since_concentrated_review=count,concentrated_review_due=count>=4,
        comparable_index_latest=bind(addition),current_reflection=str(out/'REFLECTION.md'),
        current_evaluation_result=dict(candidate=S.PROPOSAL,completed=594,systems=summary['systems'],goal_reached=summary['pass_goal']))
    print('NAVIGATION_RETREAT_REGION_READBACK_COMPLETE',summary['systems'],dict(counts),flush=True)

if __name__=='__main__':main()
