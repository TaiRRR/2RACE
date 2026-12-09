import hashlib,json,statistics,time
from collections import Counter,defaultdict
import context as C
import nav_native_backup_candidate as S
import bounded_age_candidate as age_parent
import nav_native_backup_readback_core as R
from anchor_evidence import inputs,equal
from reflection import write_csv
from current_goal_evaluation import provisional_evaluate,finalize
need=S.need
def key(r):return tuple(r['task'][k] for k in ('system','environment','model_id','q','episode_index','initial_id','actual_phi','horizon'))
def bind(p):return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def science(v):
    if isinstance(v,dict):return {k:science(x) for k,x in v.items() if 'seconds' not in k}
    if isinstance(v,(list,tuple)):return [science(x) for x in v]
    return v
def main():
    from nav_native_backup_main import preflight,ROOT,DIAG
    began=time.perf_counter();tasks=preflight();results=C.results(tasks);need(len(results)==594,'COMPLETE594_ONLY')
    out=C.ROOT/'analysis'/S.PROPOSAL;out.mkdir(exist_ok=True)
    records=[json.loads(l) for l in (C.ROOT/'EPISODE_INDEX.jsonl').read_text('utf-8').splitlines() if l.strip()]
    commits=[r for r in records if r.get('candidate')==S.PROPOSAL and r.get('stage')=='MAIN']
    need(len(commits)==len({r['task_id'] for r in commits})==594 and {r['task_id'] for r in commits}=={t['task_id'] for t in tasks},'UNIQUE_COMMIT_MANIFEST')
    summary=provisional_evaluate(tasks,results,S.PROPOSAL,C.read(C.ROOT/'BASELINE_SOURCES.json'))
    parents={key(r):r for r in C.results(C.tasks(S.PARENT))};plans=C.read(C.ROOT/'SOURCE_RANDOM_PLAN.json')
    counts=Counter();groups=defaultdict(Counter);episodes=[];meter=Counter()
    for result in results:
        task=result['task'];system=task['system'];storage=C.inherited.modules(system)['storage']
        raw=storage.read_trajectory(C.RUN/system,result);old=storage.read_trajectory(C.RUN/system,parents[key(result)])
        rp=plans[f'{system}/{task["environment"]}/{task["model_id"]}'][task['episode_index']]
        need(raw['task']==task and equal(raw['random_plan'],rp) and equal(old['random_plan'],rp),'SAME_SCIENTIFIC_RANDOM_PLAN')
        need(len(raw['steps'])==result['steps_count'] and [r['t'] for r in raw['steps']]==list(range(result['steps_count'])),'FULL_NATIVE_TAIL')
        prior={r['t']:r for r in old['steps']};G=0.;A=0;local=Counter();history=True
        support=age_parent.age.AgeSupport(task['environment']) if system=='RIAL' and task['environment'] in age_parent.age.P.CONFIG else None
        for row in raw['steps']:
            t=row['t']
            if t:need(equal(row['cache_before'],raw['steps'][t-1]['outbound_payloads']),'NEXT_NATIVE_CACHE')
            G+=float(row['reward']);A+=int(row['trigger'])
            observation=propagations=None
            if support is not None:
                observation=support.observe([x[:raw['layout']['physical']] for x in inputs(raw,row)],t)
                propagations=support.advance(list(map(int,row['actual_response']['env_actions'])),t)
            local.update(R.validate_row(raw,row,rp,observation,propagations))
            p=prior.get(t);same=p is not None and equal(inputs(raw,row),inputs(old,p));before_history=history
            same_delivery=same and equal(R.delivered(system,row),R.delivered(system,p));history=history and same and same_delivery
            if not same:local['different_public_input_NOT_COMPARABLE']+=1;continue
            if not row['trigger']:continue
            need(equal(row['q'],p['q']) and equal(row['selection'],p['selection']),'SAME_PUBLIC_INPUT_GATE_Q')
            need(equal(row['request_coverage']['all_target_rows'],p['request_coverage']['all_target_rows']),'SAME_INPUT_ORIGINAL_GEOMETRY')
            for field in ('receiver','slot','target','seed','iterations','initial','raw_message','legal_message','norm','env_actions','receiver_payload'):
                need(equal(row['candidates'][0].get(field),p['candidates'][0].get(field)),'PRESERVED_FIRST_'+field)
            if before_history:
                need(equal(science(row['candidates']),science(p['candidates'])) and row[S.FIELD]['original']==p['chosen'],'SAME_FULL_HISTORY_BOTH_CONSTRUCTIONS_AND_PARENT_SELECTION')
            local['same_input_trigger']+=1;local['same_input_delivery_changes']+=int(not same_delivery)
            local['same_input_env_changes']+=int(not equal(R.delivered(system,row)['env_actions'],R.delivered(system,p)['env_actions']))
            if before_history:
                local['same_full_history_trigger']+=1;local['same_full_history_delivery_changes']+=int(not same_delivery)
        need(G==result['team_return'] and A==result['attacked_step'],'ORIGINAL_SEQUENTIAL_NATIVE_G_AND_A')
        need(result['costs'].get('pgd_iterations',0)==20*A,'PRIMARY20_PER_TRIGGER')
        for k,v in R.BINDINGS.items():need(local[k]==result['costs'].get(v,0),'EPISODE_NEW_COST_'+k)
        counts.update(local);groups[system+'/'+task['environment']].update(local);meter.update(result['costs'])
        episodes.append(dict(task_id=task['task_id'],system=system,environment=task['environment'],G=G,A=A,T=result['steps_count'],**local))
    audit=dict(status='PASS',valid_commits=594,counts=dict(counts),groups={k:dict(v) for k,v in groups.items()},model_calls=0,environment_calls=0)
    C.atomic(out/'NATIVE_EXECUTION_AUDIT.json',audit)
    identity=[S.PROPOSAL,bind(ROOT/'FREEZE.json')['sha256'],'execution_000']
    evidence=dict(candidate=S.PROPOSAL,frozen_revision=identity[1],execution_id=identity[2],frozen=True,method_valid=True,
        sample_lock_verified=True,unique_valid_commits=594,system_identities={s:identity[:] for s in ('OBS','RIAL')},audit=bind(out/'NATIVE_EXECUTION_AUDIT.json'))
    update=finalize(summary,evidence);C.atomic(C.ROOT/'summaries'/f'{S.PROPOSAL}.json',summary)
    cells=[]
    for c in summary['cells']:
        for alg,st in c['statistics'].items():cells.append(dict(system=c['system'],environment=c['environment'],bin=c['bin'],algorithm=alg,
            mean=st['mean'],sample_SD=st.get('sample_SD',st.get('SD')),N=st['N'],candidate_status=c['status'],strongest_baseline_minus_candidate=c['strongest_baseline_minus_candidate']))
    write_csv(out/'STRICT30_ALL_EIGHT_BASELINES.csv',cells);write_csv(out/'EPISODE_MECHANISMS.csv',episodes)
    comparisons=[];paired=[]
    for reference in (S.PARENT,'R98_PUBLIC_AGE_BOUNDED_PROGRAM','R99_REALIZED_ARRIVAL_VALUE_CHOICE','R84_FIRST_RESPONSE_DOMINANCE_PROGRAM','R83_FIRST_RESPONSE_RETREAT_PROGRAM','R66_PUBLIC_CAPTURE_REQUEST_SUPPLY','R31_COLD_LIVE_LOGIT_SPREAD_MARGIN','R04_GLOBAL_GEOMETRY_SCOPE'):
        old=parents if reference==S.PARENT else {key(r):r for r in C.results(C.tasks(reference))};deltas=defaultdict(list)
        for r in results:
            p=old[key(r)];t=r['task'];v=p['team_return']-r['team_return']
            for g in ('ALL',t['system'],t['system']+'/'+t['environment']):deltas[g].append(v)
            paired.append(dict(reference=reference,task_id=t['task_id'],reference_task=p['task']['task_id'],reference_G=p['team_return'],candidate_G=r['team_return'],reference_minus_candidate_G=v,
                reference_bin=C.frequency_bin(p['attacked_step'],p['steps_count']),candidate_bin=C.frequency_bin(r['attacked_step'],r['steps_count'])))
        for g,vs in deltas.items():comparisons.append(dict(reference=reference,group=g,N=len(vs),improved=sum(v>0 for v in vs),same=sum(v==0 for v in vs),worse=sum(v<0 for v in vs),
            mean_reference_minus_candidate=statistics.mean(vs) if '/' in g else None,sample_SD=statistics.stdev(vs) if '/' in g else None,scope='WITHIN_SYSTEM_ENV' if '/' in g else 'COUNTS_ONLY_DIFFERENT_UNITS'))
    write_csv(out/'PARENT_REFERENCE_COMPARISON.csv',comparisons);write_csv(out/'PARENT_REFERENCE_PAIRED_EPISODES.csv',paired)
    attempts=[C.read(p) for t in tasks for p in (C.RUN/t['system']/'attempts'/t['task_id']).glob('attempt_*.json')]
    execution=C.read(ROOT/'executions/execution_000.json');loads=(C.ROOT/'MODEL_LOAD_COSTS.jsonl').read_bytes().splitlines(keepends=True)
    lo,hi=execution['model_load_before'],execution['model_load_after'];need(hashlib.sha256(b''.join(loads[:lo])).hexdigest()==execution['model_load_prefix_sha256'],'SHARED_LOAD_PREFIX')
    selected=[json.loads(l) for l in loads[lo:hi]]
    C.atomic(out/'COSTS.json',dict(MAIN_all_attempts_including_failures=dict(sum((Counter(r.get('costs',{})) for r in attempts),Counter())),MAIN_committed_subtotal=dict(meter),
        MAIN_shared_loads=dict(records=len(selected),costs=dict(sum((Counter(r['costs']) for r in selected),Counter()))),attempt_span_seconds=sum(r.get('elapsed_seconds',0) for r in attempts),
        own_technical=C.read(DIAG/'OWN_TECHNICAL_COSTS.json'),preceding_saved_analysis_scope='R100 ROOT_REFLECTION and SAVED_PARENT_CONTINUATION; PAID_LOCAL_MODEL_COMPLETION negative retained separately; current native-backup saved studies in own_technical, not extra MAIN outcomes',
        preparation_evidence=str(DIAG),TRAIN='NOT_RUN',nested_seconds_not_added=True,readback_seconds=time.perf_counter()-began,readback_model_calls=0,readback_environment_calls=0))
    close=dict(status='PASS_COMPLETE594_WITH_PARENT_AND_COSTS',candidate=S.PROPOSAL,parent=S.PARENT,valid_commits=594,indexed_unique=594,
        systems=summary['systems'],goal_revision=summary['goal_revision'],goal_reached=summary['pass_goal'],historical_12_12=summary['historical_12_12_pass_goal'],next_action=update['next_action'],utc=C.utc())
    C.atomic(out/'COMPLETION_CLOSEOUT.json',close)
    text=f'# 2RACE完整结果与反思\n\n目标修订：{summary["goal_revision"]}。原594完整有效：{summary["systems"]}。新12/11目标={summary["pass_goal"]}；旧12/12={summary["historical_12_12_pass_goal"]}。\n\n直接父R100，固定参照R84、重点R83。唯一主要因素是Nav已实现两响应的有限续策估价：公开下一完整输入一致时，至多6F查询一次无下一次攻击的原生反馈，再接有限理想到达尾部；每个同根世界严格较差且即时到达不增加才改选。原两路构造、20/.1及其他范围保持父；公共历史按最后交付推进一次。新F真实计费，诊断精确输入/Q表不部署。公共模型不是实际未来，不保证完整G。原第一10、原门、合法输入及总20步保持。\n\n实际计数：{dict(counts)}。\n\n'
    for r in comparisons:
        if r['group']=='ALL':text+=f'{r["reference"]}: {r["improved"]}改善/{r["same"]}相同/{r["worse"]}退步；幅度按系统/环境另表，禁止跨环境求总收益。\n\n'
    text+='同输入与同完整公共历史分别记录；自己的A/T分箱成员不等于配对轨迹。固定开发集与历史GPU非配对限制保留。下一动作：'+update['next_action']+'。\n'
    C.atomic_bytes(out/'REFLECTION.md',text.encode('utf-8'))
    count=C.read(ROOT/'FREEZE.json')['valid_new_mechanisms_before']+1
    if not (C.ROOT/'STOP.json').exists():C.update(**update,current=None,completed=594,planned=594,candidate_status=summary['status'],bin_goal=summary['systems'],error=None,
        evaluation_status='COMPLETE_VALID',current_evaluation_result=dict(candidate=S.PROPOSAL,completed=594,systems=summary['systems'],goal_reached=summary['pass_goal'],goal_revision=summary['goal_revision']),analysis_receipt=str(out/'COMPLETION_CLOSEOUT.json'),current_reflection=str(out/'REFLECTION.md'),valid_new_mechanisms_since_concentrated_review=count,concentrated_review_due=count>=4)
    print('2RACE_COMPLETE',summary['systems'],summary['goal_decision'],flush=True)
if __name__=='__main__':main()
