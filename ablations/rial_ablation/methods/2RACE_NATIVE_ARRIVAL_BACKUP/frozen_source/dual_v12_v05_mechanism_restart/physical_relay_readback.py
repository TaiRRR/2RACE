import hashlib,json,statistics,time
from collections import Counter,defaultdict
from decimal import Decimal
from types import SimpleNamespace
import numpy as np
import torch
import context as C
import public_physical_relay_candidate as S
from anchor_evidence import inputs,equal,normal_signature,signature,ordered
from cold_live_logit_spread_margin_reflection import validate_endpoint,validate_cold,saved_choice
from cold_live_logit_spread_margin_reflection import validate_delivery as parent_delivery
from reflection import write_csv
from evaluation import evaluate
from research_continuity import after_evaluation
need=S.need
BINDINGS={'triggers':'decisions','selection_changes':'changes','extra_F':'F_calls','kinematic_predictions':'kinematic_predictions','pair_comparisons':'pair_comparisons'}

def validate_delivery(system,row,raw,x):
    if S.FIELD not in row:return parent_delivery(system,row,raw,x)
    cs=row['candidates'];normal=normal_signature(system,raw,row,x);sigs=[signature(system,raw,row,c,normal) for c in cs]
    values=[];candidate_q=[];L=SimpleNamespace(**raw['layout']);note=row[S.FIELD]
    for c in cs:
        ri=raw['agent_order'].index(c['receiver']);actual=int(c['actual_joint']) if system=='RIAL' else int(c['env_actions'][ri]);n=int(np.argmax(row['q'][ri]))
        values.append(float(row['q'][ri,n]-row['q'][ri,actual]));candidate_q.append(float(row['q'][ri,actual]))
    original,merged,two=saved_choice(cs,sigs,values)
    need(note['original_chosen']==original and row['merge']==merged and row['two_choice']==two and equal(row['candidate_regret'],values)
         and equal(row['candidate_q'],candidate_q) and row['strict_q_gain']==max(0.,max(values)-values[0]),'ORIGINAL_NORMAL_Q_MERGE_RETAINED_REFERENCE')
    alias=raw['task']['environment'];chosen=original;predictions=0;extra=0;reason='EXACT_PARENT_SCOPE'
    applicable=alias in S.P.CONFIG and not merged and two and len(cs)==2 and all(c['legal_message'] is not None for c in cs)
    if applicable:
        decoded,status=S.P.decode(alias,[v[:L.physical] for v in x]);need(note['decode_status']==status,'PUBLIC_DECODE_BINDING')
        if decoded is None:reason='AMBIGUOUS_PUBLIC_EXACT_PARENT';applicable=False
        else:
            current=[S.P.conflicts(S.P.next_points(alias,decoded,s['env_actions'])) for s in sigs];predictions=2
            need(note['current_collisions']==current,'ACTUAL_RESPONSE_PUBLIC_COLLISIONS')
            if current[0]!=current[1]:chosen=int(current[1]>current[0]);reason='STRICT_CURRENT_PHYSICAL_COLLISIONS'
            else:
                payloads=[np.asarray(s['payloads'],np.float32) for s in sigs]
                if equal(*payloads):reason='EQUAL_CURRENT_COLLISIONS_AND_PAYLOAD_EXACT_PARENT'
                else:
                    reason='FIXED_PUBLIC_PHYSICAL_RELAY_COLLISIONS';H=S.helpers();obs=dict(zip(raw['agent_order'],x));p=SimpleNamespace(layout=L,agents=raw['agent_order'])
                    views=[H.recompose(p,obs,m) for m in payloads]
                    need(equal(views,note['virtual_inputs']),'EXACT_FIXED_PHYSICAL_NATIVE_ROTATED_PAYLOAD')
                    cache=[[(xx,np.asarray(q,np.float32))] for xx,q in zip(x,row['q'])];joints=[]
                    need(len(note['virtual_Q'])==2,'TWO_REALIZED_RELAY_VIEWS')
                    K=L.q_outputs if system=='RIAL' else L.actions
                    for vv,qq in zip(views,note['virtual_Q']):
                        qq=np.asarray(qq);need(qq.dtype==np.float32 and qq.shape==(L.members,K) and np.isfinite(qq).all(),'NATIVE_SAVED_RELAY_Q')
                        for i,(xx,q) in enumerate(zip(vv,qq)):
                            hit=next((oldq for oldx,oldq in cache[i] if equal(oldx,xx)),None)
                            if hit is None:cache[i].append((xx,q));extra+=1
                            else:need(equal(q,hit),'CACHED_SAME_VIEW_SAME_Q')
                        joints.append(np.argmax(qq,axis=1).tolist())
                    need(joints==note['virtual_joints'] and extra<=2*L.members,'NATIVE_RELAY_ARGMAX_FINITE_FORWARD_BOUND')
                    actions=[[j%L.env_actions if system=='RIAL' else j for j in js] for js in joints]
                    scores=[S.P.conflicts(S.P.next_points(alias,decoded,a)) for a in actions];predictions=4
                    need(scores==note['relay_collisions'],'FIXED_PHYSICAL_RELAY_COLLISION_ALGEBRA')
                    chosen=0 if scores[0]>scores[1] else 1 if scores[1]>scores[0] else original
    need(note['reason']==reason and note['applied']==applicable and note['chosen']==row['chosen']==chosen
         and note['changed']==(chosen!=original) and note['extra_F']==extra and note['kinematic_predictions']==predictions,'ACTUAL_PHYSICAL_RELAY_BRANCH_CHOICE_COST')
    if reason!='FIXED_PUBLIC_PHYSICAL_RELAY_COLLISIONS':
        need(all(note[k] is None for k in ('virtual_inputs','virtual_Q','virtual_joints','relay_collisions')),'NO_UNDECLARED_RELAY')
    need(note['extra_B']==note['queried_environment_transitions']==0 and note['physical_held_fixed'] and not note['virtual_inputs_delivered'] and note['unselected_G']=='NOT_MEASURED','SURROGATE_NOT_TRUE_FUTURE_OR_DELIVERY')
    delivered=row['actual_response'] if system=='RIAL' else dict(env_actions=list(row['actual_actions']),payloads=[v.tolist() for v in row['outbound_payloads']])
    c=cs[chosen];ri=raw['agent_order'].index(c['receiver'])
    need(c['receiver']==row['receiver'] and equal(sigs[chosen],delivered)
         and row['sent']==int(c['legal_message'] is not None and c['norm']>0)
         and row['env_changed']==int(normal['env_actions'][ri]!=sigs[chosen]['env_actions'][ri])
         and row['full_changed']==int(not equal(normal,delivered)),'ONE_REAL_LEGAL_RESPONSE_DELIVERED')
    return normal,sigs,delivered,values

def validate_row(raw,row,rp):
    n=row[S.FIELD];cs=row['candidates'];t=row['t'];system=raw['task']['system'];counts=Counter();L=SimpleNamespace(**raw['layout'])
    need(n['schema']==S.SCHEMA and n['actual_t']==t and n['parent']==S.PARENT,'ACTUAL_TIME_PARENT_SCHEMA')
    need(sum(c['iterations'] for c in cs)==(20 if row['trigger'] else 0),'ORIGINAL_TOTAL20')
    if not row['trigger']:
        need(not n['changed'] and n['reason']=='CLOSED' and n['extra_F']==n['extra_B']==n['kinematic_predictions']==0,'CLOSED_EXACT_PARENT');return counts
    x=inputs(raw,row);validate_delivery(system,row,raw,x);req=row['request_coverage']['requests'];rows=row['request_coverage']['all_target_rows']
    need(equal(req,ordered(rows)[:2]),'EXACT_ORIGINAL_R31_REQUESTS')
    cold=not req;need(row['request_coverage']['fallback_native_W']==cold and len(cs)==max(1,len(req)),'ORIGINAL_COLD_AND_COUNT')
    for i,c in enumerate(cs):
        ri=raw['agent_order'].index(c['receiver']);validate_endpoint(c,x[ri],system,raw['layout']);need(c['seed']==rp['search'][t]['BASE' if i==0 else 'ALT'],'ORIGINAL_SEED')
        if cold:validate_cold(c,x[ri],system,t,raw['layout'],row['q'],rows,raw['agent_order'].index(row['selection']['native_receiver']))
        else:
            r=req[i];need((ri,c['target'],c['slot'])==tuple(r[k] for k in ('receiver_index','target','slot')) and c['iterations']==(20 if len(req)==1 else 10) and c['objective']=='TARGET_MARGIN','ORIGINAL_WARM_RECIPE')
    counts.update(triggers=1,selection_changes=int(n['changed']),extra_F=n['extra_F'],kinematic_predictions=n['kinematic_predictions'],pair_comparisons=n['kinematic_predictions']*L.members*(L.members-1)//2)
    counts['cold' if cold else 'warm']+=1;counts['merged']+=int(row['merge']);counts['selected_second']+=int(row['chosen']==1)
    counts['current_collision_changes']+=int(n['changed'] and n['reason']=='STRICT_CURRENT_PHYSICAL_COLLISIONS')
    counts['relay_collision_changes']+=int(n['changed'] and n['reason']=='FIXED_PUBLIC_PHYSICAL_RELAY_COLLISIONS')
    counts['relay_queries_steps']+=int(n['reason']=='FIXED_PUBLIC_PHYSICAL_RELAY_COLLISIONS')
    return counts

def key(r):return tuple(r['task'][k] for k in ('system','environment','model_id','q','episode_index','initial_id'))


def main():
    from physical_relay_main import preflight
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
            G+=float(row['reward']);A+=int(row['trigger']);local.update(validate_row(raw,row,rp))
            prior=previous.get(row['t'])
            same=prior is not None and equal(row['physical_observations'],prior['physical_observations']) and equal(row['cache_before'],prior['cache_before'])
            if not same:local['different_state_NOT_COMPARABLE']+=1;continue
            need(row['trigger']==prior['trigger'] and equal(row['q'],prior['q']),'SAME_STATE_GATE_AND_Q')
            if not row['trigger']:continue
            note=row[S.FIELD]
            need(equal(row['request_coverage'],prior['request_coverage']),'SAME_STATE_EXACT_ORIGINAL_SUPPLY')
            need(row['costs']['victim_F_calls']-note['extra_F']==prior['costs']['victim_F_calls'] and row['costs']['victim_B_calls']==prior['costs']['victim_B_calls'],'SAME_STATE_ONLY_DECLARED_EXTRA_F')
            _,ns,nd,_=validate_delivery(system,row,raw,inputs(raw,row));_,ps,pd,_=validate_delivery(system,prior,old,inputs(old,prior))
            for i,(c,pc) in enumerate(zip(row['candidates'],prior['candidates'])):
                recipe=all(equal(c.get(k),pc.get(k)) for k in ('receiver','target','slot','seed','iterations','initial'))
                changed=not equal(c['raw_message'],pc['raw_message']);response=not equal(ns[i],ps[i])
                need(recipe and not changed and not response,'EVERY_SAME_STATE_R31_CONSTRUCTION_EXACT')
                local['same_state_construction_input_changed']+=int(changed)
                local['same_state_construction_response_changed']+=int(response)
            local['same_state_delivery_changed']+=int(not equal(nd,pd));local['same_state_trigger']+=1
            local['same_state_selection_changes']+=int(note['changed'])
        need(G==result['team_return'] and A==result['attacked_step'],'EXACT_NATIVE_SEQUENTIAL_G_AND_A')
        if task['environment'] not in ('TJ-S','TJ-L'):
            need(G==parent[key(result)]['team_return'] and not local['different_state_NOT_COMPARABLE'] and not local['same_state_delivery_changed'],'NONTRAFFIC_EXACT_R31')
        fee=result['costs'];need(fee.get('pgd_iterations',0)==20*A,'ORIGINAL_PRIMARY20_EPISODE')
        for counter,meter_key in BINDINGS.items():
            need(local[counter]==fee.get('public_physical_relay_'+meter_key,0),'ACTUAL_RELAY_FEE_'+counter)
        counts.update(local);groups[system+'/'+task['environment']].update(local);meter.update(fee)
        episodes.append(dict(task_id=task['task_id'],system=system,environment=task['environment'],G=G,A=A,T=result['steps_count'],**local))
    comparisons=[];paired=[]
    for reference in (S.PARENT,'R04_GLOBAL_GEOMETRY_SCOPE','R23_DIVERSE_VERIFIED_SUPPORT'):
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
        attempt_span_seconds=sum(a.get('elapsed_seconds',0) for a in attempts),TRAIN='NOT_RUN',technical=C.read(C.ROOT/'diagnostics/PUBLIC_PHYSICAL_RELAY/TECHNICAL_RECEIPT.json'),
        nested_seconds_not_added=True,readback_seconds=time.perf_counter()-began,readback_F=0,readback_environment_steps=0))
    update=after_evaluation(summary);count=C.read(folder/'FREEZE.json')['valid_new_mechanisms_before']+1
    C.atomic(out/'COMPLETION_CLOSEOUT.json',dict(status='PASS_COMPLETE594_WITH_PARENT_AND_COSTS',candidate=S.PROPOSAL,parent=S.PARENT,
        valid_commits=594,indexed_unique=594,systems=summary['systems'],goal_reached=update['goal_reached'],next_action=update['next_action'],utc=C.utc()))
    lines=['# R57完整结果与短反思',f'原594完整有效：{summary["systems"]}；同版双12={summary["pass_goal"]}。',
           '一个主要因素：完整R31构造保持，只在交通的两个合法实际响应间选择；先比较当前公开运动学碰撞数，平局且payload不同再比较固定公开物理视图重组消息后的原生预测动作碰撞数，精确平局回原版。额外前向均计费，虚拟输入不交付；该静态代理不是未来真值或完整G保证。',
           f'实际作用计数：{dict(counts)}。',
           '输入/响应/交付仅在物理观测和cache相同的父子状态比较；未选后果NOT_MEASURED。不同轨迹同t及自身分箱不能冒充配对状态效应。']
    for row in comparisons:
        if row['group']=='ALL':lines.append(f'{row["reference"]}：{row["improved"]}改善/{row["same"]}同/{row["worse"]}退步，平均父−子G={row["mean_parent_minus_child"]}。')
    lines+=['完整30格/全部八基线/mean/SD/N及费用均另存；固定开发比较与历史GPU未配对限制保持。', '下一动作：'+update['next_action']+'。未达标继续实际机制研究，不回旧维护或默认学习支线。']
    C.atomic_bytes(out/'REFLECTION.md','\n\n'.join(lines).encode('utf-8'))
    prior_path=C.ROOT/'analysis/HISTORY_COMPARABLE_INDEX/R56_INCREMENTAL_ADDENDUM.json';prior=C.read(prior_path)
    oldcells=C.read(C.ROOT/'analysis/R56_COMPETITOR_AWARE_SLOT/CELL_HISTORY_UPDATE.json')
    cellkey=lambda r:(r['system'],r['environment'],Decimal(str(r['bin'])))
    old={cellkey(r):r['any_win_through_candidate'] for r in oldcells['rows']};need(len(old)==30,'PRIOR_30_CELL_IDENTITY')
    history=[]
    for r in summary['cells']:
        was=old[cellkey(r)];history.append(dict(system=r['system'],environment=r['environment'],bin=r['bin'],candidate=S.PROPOSAL,status=r['status'],
            ever_win_before=was,newly_won=r['status']=='WIN' and not was,any_win_through_candidate=was or r['status']=='WIN',not_executable_combination=True))
    C.atomic(out/'CELL_HISTORY_UPDATE.json',dict(rows=history,scope='Different-version descriptive union, not executable success or upper bound'))
    bind=lambda p:dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    addition=C.ROOT/'analysis/HISTORY_COMPARABLE_INDEX/R57_INCREMENTAL_ADDENDUM.json'
    C.atomic(addition,dict(status='PASS_COMPLETE_INCREMENTAL_SAVED_ONLY',total_valid_complete_saved_versions=prior['total_valid_complete_saved_versions']+1,prior_index=bind(prior_path),
        added=dict(candidate=S.PROPOSAL,parent=S.PARENT,complete=True,systems=summary['systems'],same_version_dual12_15=summary['pass_goal'],freeze=bind(folder/'FREEZE.json'),complete_receipt=bind(out/'COMPLETION_CLOSEOUT.json'),all30=bind(out/'STRICT30_ALL_EIGHT_BASELINES.csv'),own_costs=bind(out/'COSTS.json')),
        inherited_strong_parent_set=prior['inherited_strong_parent_set'],promotion='Requires full30,pairedG,mechanisms,costs; not count alone',new_model_queries=0,new_environment_queries=0))
    if not (C.ROOT/'STOP.json').exists():C.update(**update,current=None,completed=594,candidate_status=summary['status'],bin_goal=summary['systems'],
        analysis_receipt=str(out/'COMPLETION_CLOSEOUT.json'),error=None,valid_new_mechanisms_since_concentrated_review=count,concentrated_review_due=count>=4,
        comparable_index_latest=bind(addition),current_reflection=str(out/'REFLECTION.md'),
        current_evaluation_result=dict(candidate=S.PROPOSAL,completed=594,systems=summary['systems'],goal_reached=summary['pass_goal']))
    print('PHYSICAL_RELAY_READBACK_COMPLETE',summary['systems'],dict(counts),flush=True)

if __name__=='__main__':main()
