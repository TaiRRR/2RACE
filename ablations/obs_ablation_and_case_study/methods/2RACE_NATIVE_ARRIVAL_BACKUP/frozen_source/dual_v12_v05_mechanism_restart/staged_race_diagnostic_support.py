import copy,importlib,time
from collections import Counter
import numpy as np
import torch
import staged_request_race as S
from anchor_evidence import inputs,normal_signature,signature,equal

def normalized(x):
    if isinstance(x,torch.Tensor):return x.detach().cpu().numpy().copy()
    if isinstance(x,dict):return {k:normalized(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [normalized(v) for v in x]
    return x

def production(public,obs,seeds,t,ms):
    start=time.perf_counter();before=Counter(public.meter.counts);traces=[];public._staged_race_trace_sink=traces;public.active_algorithm=S.PROPOSAL
    try:
        actions,data=ms['episode'].execute(public,obs,seeds,'V12',False,t)
        L=public.layout;cache={a:obs[public.agents[0]][L.physical+i*L.message:L.physical+(i+1)*L.message].copy() for i,a in enumerate(public.agents)}
        fees=Counter(public.meter.counts)
        compact=ms['episode'].compact_step(public,obs,cache,actions,data,t,0.,False,False,{},{});compact['reward']=None;compact['reward_status']='NOT_MEASURED'
        S.need(fees==Counter(public.meter.counts),'COMPACT_ZERO_QUERY')
        return normalized(dict(actions=actions,data=data,compact=compact,traces=traces,costs=dict(Counter(public.meter.counts)-before),seconds=time.perf_counter()-start))
    finally:del public._staged_race_trace_sink

def validate(saved,compare_saved_parent=True):
    saved=normalized(saved);case=saved['case'];child=saved['child'];data=child['data'];note=data[S.FIELD];need=S.need
    system=case['task']['system'];meta=saved['public_source']['raw_meta'];p=saved['public_source']['parent_step'];obs=inputs(meta,p);seeds=case['original_seeds']
    native=importlib.import_module(('frozen_v12' if system=='OBS' else 'frozen_rial_v12')+'.native');L=native.Layout(**case['layout'])
    need(note['applied'] and note['actual_t']==case['actual_t'] and equal(note,child['compact'][S.FIELD]),'STAGED_ACTUAL_PRODUCTION_COMPACT_TIME')
    need(equal(data['q'],p['q']) and equal(data['request_coverage']['all_target_rows'],p['request_coverage']['all_target_rows']),'ORIGINAL_NORMAL_Q_AND_GEOMETRY')
    need(equal(note['selected_requests'],case['expected_requests']) and equal(note['original_requests'],p['request_coverage']['requests']),'PREDECLARED_POOL_RECIPES')
    n=len(note['selected_requests']);need(n in (3,4) and len(data['candidates'])==n+3==len(child['traces']),'STAGED_ENDPOINT_CARDINALITY')
    need(child['costs']['pgd_iterations']==sum(c['iterations'] for c in data['candidates'])==20,'TRUE_INCREMENTAL_TOTAL20')
    from custom_cleverhans.fast_gradient_method import optimize_linear
    from custom_cleverhans.utils import clip_eta
    last={};kernel_checks=0;values=[]
    for pos,(c,trace,compact) in enumerate(zip(data['candidates'],child['traces'],child['compact']['candidates'])):
        tag=c[S.FIELD];path_id=tag['path_id'];r=case['expected_requests'][path_id];ri,target,slot=S.identity(r);lo=L.physical+slot*L.message
        need(equal(tag,compact[S.FIELD]) and equal(trace['candidate'],c),'ACTUAL_STAGED_RAW_AND_COMPACT')
        need((c['receiver'],c['target'],c['slot'],c['seed'],c['objective'])==(case['agent_order'][ri],target,slot,seeds['BASE' if path_id==0 else 'ALT'],'TARGET_MARGIN'),'STAGED_RECIPE_IDENTITY')
        gradient=torch.tensor(note['direction_gradients'][path_id]);direction=(-gradient/torch.linalg.vector_norm(gradient))[None]
        need(float(torch.linalg.vector_norm(gradient))==r['gradient_L2'],'PAID_DIRECTION_NORM')
        center=torch.tensor(obs[ri][lo:lo+L.message])[None];initial=(center+clip_eta(direction,2,1.))[0].numpy()
        need(equal(initial,c['initial']) and tag['incremental_PGD']==c['iterations']==len(trace['frames']),'SINGLE_GEOMETRIC_INITIALIZER_AND_ACTUAL_STEPS')
        first=trace['frames'][0]['message'];need(equal(first,last[path_id]['raw'][lo:lo+L.message] if path_id in last else initial),'NO_REINITIALIZATION_OR_REPAIRED_RESTART')
        need(tag['begin_step']==(last[path_id][S.FIELD]['end_step'] if path_id in last else 0),'EXACT_PATH_PROGRESS')
        for i,frame in enumerate(trace['frames']):
            expected=center+clip_eta(torch.tensor(frame['message'])[None]+optimize_linear(torch.tensor(frame['gradient'])[None],.1,2)-center,2,1.)
            actual=trace['frames'][i+1]['message'] if i+1<len(trace['frames']) else c['raw'][lo:lo+L.message]
            need(equal(expected[0].numpy(),actual),'EXACT_PAID_NATIVE_STEP_POINT1');kernel_checks+=1
            need(native.check(obs[ri],frame['full_input'],L,slot)[0]<=1.+2e-6,'ONLY_ORIGINAL_SINGLE_SLOT_ITERATE')
        point,legal=native.resolve(obs[ri],c['raw'],L,slot)
        need(equal(point,c['point']) and equal(legal,c['legal']) and c['norm']<=1.,'STRICT_FINAL_NATIVE_LEGALITY')
        if point is not None:
            q=tag['final_native_q'];label=int(compact['actual_joint'] if system=='RIAL' else compact['env_actions'][ri])
            need(q.dtype==np.float32 and int(np.argmax(q))==label,'REAL_NATIVE_ENDPOINT_LABEL')
        value=S.core.actual_regret(data['q'],data['normal_actions'],case['agent_order'],c,system,L);values.append(value)
        last[path_id]=c

        if compare_saved_parent and path_id<2 and tag['end_step']==10:
            old=p['candidates'][path_id]
            for k in ('initial','raw_message','legal_message','norm','env_actions','receiver_payload'):
                need(equal(compact[k],old[k]),'EXACT_ORIGINAL_PATH_AT10_'+k)
    need(equal(values,data['candidate_regret']) and data['chosen']==S.core.choose_endpoint(data['candidates'],values),'ONLY_PAID_LEGAL_ACTUAL_SELECTOR')
    for st in note['allocation']['stages']:
        latest={int(k):v for k,v in st['latest_endpoint_indices'].items()};keep=2 if st['stage']==0 else 1
        need(S.core.stable_survivors(latest,data['candidates'],values,keep)==st['survivors'],'PAID_ONLY_STAGE_SELECTION')
    need(sum(c[S.FIELD]['end_step'] for c in last.values())==20,'NO_RECOMPUTED_PREFIX_COST')
    if compare_saved_parent:
        for key in ('boundary_F_calls','boundary_B_calls','victim_B_calls'):
            need(child['costs'].get(key,0)==p['costs'].get(key,0),'UNCHANGED_SCAN_AND_PRIMARY_B_'+key)
        extra=sum(c['point'] is not None for c in data['candidates'])-sum(c['legal_message'] is not None for c in p['candidates'])
        need(child['costs']['victim_F_calls']-p['costs']['victim_F_calls']==extra,'ALL_EXTRA_ENDPOINT_FORWARDS_CHARGED')
    normal=normal_signature(system,meta,p,obs);olds=[signature(system,meta,p,c,normal) for c in p['candidates']]
    news=[signature(system,meta,child['compact'],c,normal) for c in child['compact']['candidates']]
    unique=[]
    for sig in news:
        if not any(equal(sig,v) for v in unique):unique.append(sig)
    return dict(kernel_checks=kernel_checks,paths=n,endpoints=len(news),path_steps=note['allocation']['path_steps'],
        new_distinct_responses_not_in_saved_parent=sum(not any(equal(sig,v) for v in olds) for sig in unique),
        distinct_full_responses=len(unique),actual_delivery_changed=not equal(olds[p['chosen']],news[data['chosen']]),
        selected_path=data['candidates'][data['chosen']][S.FIELD]['path_id'],selected_endpoint=data['chosen'],
        exact_PGD=20,G='NOT_MEASURED',parent_replay=False)
