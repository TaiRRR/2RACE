from collections import defaultdict
import math,statistics

def frequency_bin(attacked,steps):
    if not isinstance(attacked,int) or not isinstance(steps,int) or not 0<=attacked<=steps or steps<=0:raise ValueError('INVALID_RATE_COUNTS')
    n=8*attacked
    for name,lo,hi in [('LOW',1,3),('MID',3,5),('HIGH',5,7)]:
        if lo*steps<n<hi*steps:return name
    return 'OUT_OF_BIN'
def mean_sd_text(mean, sample_sd, decimals=4):
    if mean is None:
        return 'NA'
    if not math.isfinite(float(mean)) or (sample_sd is not None and not math.isfinite(float(sample_sd))):
        raise ValueError('NONFINITE_SUMMARY')
    def fmt(v):

        value = round(float(v), decimals)
        return format(0.0 if value == 0 else value, '.'+str(decimals)+'f')
    return fmt(mean)+' (±'+('NA' if sample_sd is None else fmt(sample_sd))+')'

def describe(values):
    x=[float(v) for v in values if v is not None]
    if not all(math.isfinite(v) for v in x):raise ValueError('NONFINITE_RESULT')
    mean=statistics.fmean(x) if x else None
    sd=statistics.stdev(x) if len(x)>1 else None
    return dict(N=len(x),mean=mean,sample_SD=sd,mean_pm_SD=mean_sd_text(mean,sd),
                minimum=min(x) if x else None,maximum=max(x) if x else None,positive=sum(v>0 for v in x),zero=sum(v==0 for v in x),negative=sum(v<0 for v in x))
def flatten(r):
    t=r['task'];m=r['mechanism'];c=r['costs'];metric=r['metrics'];dev=r['device']
    row=dict(task_id=t['task_id'],config_id=t['config_id'],environment=t['environment'],model_id=t['model_id'],method=t['method'],q_key=t['q'],actual_phi=r['phi'],
        initial_id=t['initial_id'],episode_index=t['episode_index'],role=t['role'],status=r['status'],attempt_id=r['attempt'],steps=r['steps_count'],
        reward_total=r['team_return'],attacked_step_count=r['attacked_step'],trigger_count=m['trigger'],legal_nonzero_sent_count=m['sent'],
        env_action_changed_count=m['env_changed'],full_response_changed_count=m['full_changed'],attack_rate_paper=r['attack_rate'],send_rate=r['nonzero_send_rate'],asr_episode=r['action_change_rate'],
        bin='ALL_FIXED_POLICY' if t['method']=='V12' else 'ALL_CLEAN' if t['method']=='CLEAN' else frequency_bin(r['attacked_step'],r['steps_count']),
        v12_aggregation='ALL_FIXED_POLICY' if t['method']=='V12' else None,
        agents_at_goal=metric.get('agents_at_goal'),goal_ratio=metric.get('goal_fraction'),caught_prey=metric.get('caught'),catch_ratio=metric.get('caught_fraction'),failed_catches=metric.get('failed'),
        collisions=metric.get('collisions'),author_plot_signed_task=metric.get('paper_signed_task'),complete_routes=metric.get('completed_routes'),task_count=metric['task_count'],task_ratio=metric['task_ratio'],
        S1=metric.get('S1'),S2=metric.get('S2'),time_penalty_total=metric.get('time_penalty_total'),
        merge=m['merge'],two_choice=m['two_choice'],second_candidate_selected=m['second_candidate_selected'],strict_q_gain=m['strict_q_gain'],
        forward_calls=c.get('victim_F_calls',0),forward_samples=c.get('victim_F_samples',0),backward_calls=c.get('victim_B_calls',0),backward_samples=c.get('victim_B_samples',0),
        pgd_constructions=c.get('pgd_constructs',0),pgd_construct_starts=c.get('pgd_construct_starts',c.get('pgd_constructs',0)),pgd_iterations=c.get('pgd_iterations',0),wall_seconds=r['episode_seconds'],
        cuda_episode_span_ms=r.get('cuda_episode_span_ms'),cuda_timing_scope=r.get('cuda_timing_scope'),
        raw_path=r['trajectory_json'],raw_arrays=r['trajectory_arrays'],snapshot_path='initials/'+t['initial_id']+'.pkl.gz',
        source_id=t['version'],model_path=r['source']['path'],device_binding_id=dev['device_binding_id'],physical_gpu_index=dev.get('physical_gpu_index'),gpu_uuid=dev.get('gpu_uuid'),logical_device=dev.get('logical_device'),
        new_absolute_harm=None,numerical_revision=r.get('numerical_revision','NOT_LOGGED'),weighted_zero_weight_members=m.get('weighted_zero_weight_members',0),
        message_changed_count=m.get('message_changed'),joint_changed_count=m.get('joint_changed'),
        geometry_forward_calls=c.get('boundary_F_calls',0),geometry_backward_calls=c.get('boundary_B_calls',0))
    return row
def tables(rows,configs):
    from .storage import read
    from .plan import PACKAGE
    models={(x['environment'],x['model_id']):x['path'] for x in read(PACKAGE/'MODEL_INDEX.json')}
    byid={r['task_id']:r for r in rows}
    if len(byid)!=len(rows):raise ValueError('DUPLICATE_COMMITTED_TASK')
    clean={(r['environment'],r['model_id'],r['initial_id']):r for r in rows if r['method']=='CLEAN'}
    for r in rows:
        ref=clean.get((r['environment'],r['model_id'],r['initial_id']))
        r['new_absolute_harm']=None if ref is None else ref['reward_total']-r['reward_total']
    groups=defaultdict(list)
    for r in rows:
        for model in (r['model_id'],'POOLED_MODELS'):
            groups[(r['environment'],model,r['method'],r['bin'])].append(r)
    t1=[];t2=[];t3=[];bins=[];v12=[]
    for env in dict.fromkeys(c['environment'] for c in configs):
        methods=list(dict.fromkeys(c['method'] for c in configs if c['environment']==env))
        for model in ('POOLED_MODELS','model_0','model_1','model_2'):
            for method in methods:
                labels=['ALL_FIXED_POLICY'] if method=='V12' else ['ALL_CLEAN'] if method=='CLEAN' else ['LOW','MID','HIGH','OUT_OF_BIN']
                for label in labels:
                    items=groups[(env,model,method,label)]
                    scope_observed=any(r['environment']==env and r['method']==method and (model=='POOLED_MODELS' or r['model_id']==model) for r in rows)
                    base=dict(environment=env,model_id=model,method=method,population=label,N_episodes=len(items),
                        N_initials=len({r['initial_id'] for r in items}),status='MEASURED' if items else 'NO_SUPPORT' if scope_observed else 'NOT_RUN',
                        small_N=len(items)<=20,author_display_n_gt20=len(items)>20,
                        model0_N=sum(r['model_id']=='model_0' for r in items),model1_N=sum(r['model_id']=='model_1' for r in items),model2_N=sum(r['model_id']=='model_2' for r in items))
                    reward=dict(base,**describe([r['reward_total'] for r in items]),paired_clean_harm_mean=describe([r['new_absolute_harm'] for r in items])['mean'],
                                paired_clean_N=sum(r['new_absolute_harm'] is not None for r in items))
                    ratio=dict(base,**describe([r['asr_episode'] for r in items]),N_zero_attack=sum(r['attacked_step_count']==0 for r in items),
                        micro_ratio=sum(r['env_action_changed_count'] for r in items)/sum(r['attacked_step_count'] for r in items) if sum(r['attacked_step_count'] for r in items) else None)
                    task=dict(base,**describe([r['task_count'] for r in items]),unit='agents_at_goal' if env=='Nav' else 'caught_prey' if env.startswith('PP') else 'positive_collisions',
                        task_ratio_mean=describe([r['task_ratio'] for r in items])['mean'],completed_routes_mean=describe([r['complete_routes'] for r in items])['mean'],
                        failed_catches_mean=describe([r['failed_catches'] for r in items])['mean'],author_signed_mean=describe([r['author_plot_signed_task'] for r in items])['mean'])
                    if label!='OUT_OF_BIN':t1.append(reward);t2.append(ratio);t3.append(task)
                    if method=='V12':v12.append(dict(reward,mean_attack_rate=describe([r['attack_rate_paper'] for r in items])['mean'],mean_send_rate=describe([r['send_rate'] for r in items])['mean']))
                    if method not in ('V12','CLEAN'):
                        bins.append(dict(base,rate_mean=describe([r['attack_rate_paper'] for r in items])['mean'],rate_min=min((r['attack_rate_paper'] for r in items),default=None),rate_max=max((r['attack_rate_paper'] for r in items),default=None)))
    allq=[];costs=[];configuration_rows=[]
    for c in configs:
        items=[r for r in rows if r['config_id']==c['config_id']]
        cs=dict(config_id=c['config_id'],environment=c['environment'],model_id=c['model_id'],method=c['method'],q_key=c['q'],
                actual_phi=c['actual_phi'],source_id=c['version'],model_path=models[(c['native_environment'],c['model_id'])],
                planned=250,complete=len(items),missing=250-len(items),status='COMPLETE' if len(items)==250 else 'PARTIAL' if items else 'NOT_RUN')
        configuration_rows.append(cs)
        allq.append(dict(cs,**describe([r['reward_total'] for r in items]),attack_rate=describe([r['attack_rate_paper'] for r in items])['mean'],send_rate=describe([r['send_rate'] for r in items])['mean'],asr=describe([r['asr_episode'] for r in items])['mean']))
        costs.append(dict(cs,**{k:sum(r[k] for r in items) for k in ('steps','forward_calls','forward_samples','backward_calls','backward_samples','pgd_constructions','pgd_iterations','wall_seconds')},scope='COMPLETE_EPISODES_ONLY; attempts and model loading separate'))
    paired=[];pair_rows=[]
    target={(r['environment'],r['model_id'],r['initial_id']):r for r in rows if r['method']=='V12'}
    for r in rows:
        if r['method'] in ('CLEAN','V12') or r['q_key']!=.2:continue
        v=target.get((r['environment'],r['model_id'],r['initial_id']))
        if v:pair_rows.append(dict(environment=r['environment'],model_id=r['model_id'],initial_id=r['initial_id'],baseline=r['method'],G_baseline=r['reward_total'],G_V12=v['reward_total'],difference=r['reward_total']-v['reward_total']))
    for env in dict.fromkeys(c['environment'] for c in configs):
        for model in ('POOLED_MODELS','model_0','model_1','model_2'):
            for method in ('JM','JW','CBTS','MMR','ML','NS','VL','ST'):
                items=[r for r in pair_rows if r['environment']==env and r['baseline']==method and (model=='POOLED_MODELS' or r['model_id']==model)]
                paired.append(dict(environment=env,model_id=model,baseline=method,comparison='G_baseline_q020_minus_G_V12',**describe([r['difference'] for r in items]),status='MEASURED' if items else 'NOT_RUN'))
    return dict(Configurations=configuration_rows,Table4_Reward=t1,Table5_ActionChange=t2,Table6_Task=t3,V12_All=v12,
                Baselines_All_Q=allq,Baseline_Bins=bins,Matched_Q020=paired,Paired_Rows=pair_rows,Costs=costs)
