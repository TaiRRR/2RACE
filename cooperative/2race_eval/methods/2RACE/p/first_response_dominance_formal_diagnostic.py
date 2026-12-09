import copy,time
import importlib
import numpy as np
import torch
from collections import Counter
import first_response_dominance_candidate as S
from staged_race_diagnostic_support import normalized
from anchor_evidence import equal,inputs,normal_signature,signature
from first_response_dominance_regions import programs,team_difference_lower_bound
from public_navigation_arrival import next_goal_flags

def observed_support(source,t):
    support=S.belief.Support();history=source['public_history']
    S.need([int(h['t']) for h in history]==list(range(t)),'ACTUAL_COMPLETE_PAST_PUBLIC_HISTORY')
    for h in history:
        support.observe([np.asarray(v,np.float32) for v in h['physical_observations']],int(h['t']))
        support.advance_delivered(h['env_actions'])
    observation=support.observe([np.asarray(v,np.float32) for v in source['parent_step']['physical_observations']],int(t))
    return support,observation

def production(public,obs,seeds,t,ms):
    before=Counter(public.meter.counts);began=time.perf_counter();traces=[]
    public._first_response_dominance_program_trace_sink=traces;public.active_algorithm=S.PROPOSAL
    try:
        actions,data=ms['episode'].execute(public,obs,seeds,'V12',False,t)
        L=public.layout;cache={a:obs[public.agents[0]][L.physical+i*L.message:L.physical+(i+1)*L.message].copy() for i,a in enumerate(public.agents)}
        fees=Counter(public.meter.counts)
        compact=ms['episode'].compact_step(public,obs,cache,actions,data,t,0.,False,False,{},{})
        S.need(fees==Counter(public.meter.counts),'NO_COMPACT_NATIVE_QUERY')
        compact['reward']=None;compact['reward_status']='NOT_MEASURED'
        return normalized(dict(actions=actions,data=data,compact=compact,traces=traces,costs=dict(fees-before),seconds=time.perf_counter()-began))
    finally:del public._first_response_dominance_program_trace_sink

def validate(saved):
    case=saved['case'];source=saved['public_source'];child=saved['child'];meta=source['raw_meta'];old=source['parent_step']
    data=child['data'];compact=child['compact'];note=data[S.FIELD];system=case['task']['system'];need=S.need
    obs=inputs(meta,old);native=importlib.import_module(('frozen_v12' if system=='OBS' else 'frozen_rial_v12')+'.native');L=native.Layout(**meta['layout'])
    need(note['actual_t']==case['actual_t'] and equal(note,compact[S.FIELD]),'PRODUCTION_COMPACT_ACTUAL_TIME')
    need(equal(data['q'],old['q']) and equal(data['request_coverage']['all_target_rows'],old['request_coverage']['all_target_rows']),'UNCHANGED_ORIGINAL_Q_GEOMETRY')
    need(data['trigger'] and old['trigger'] and equal(data['selection']['scores'],old['selection']['scores']) and data['selection']['phi']==old['selection']['phi'],'ORIGINAL_GATE_PHI')
    need(len(data['candidates'])==2 and [c['iterations'] for c in data['candidates']]==[10,10] and child['costs']['pgd_iterations']==20,'ACTUAL_TOTAL20_TWO10')
    for k in ('receiver','slot','target','seed','iterations','initial','raw_message','legal_message','norm','env_actions','receiver_payload'):
        need(equal(compact['candidates'][0].get(k),old['candidates'][0].get(k)),'EXACT_SAVED_FIRST_'+k)
    normal=normal_signature(system,meta,old,obs);first=signature(system,meta,old,old['candidates'][0],normal)
    support,observation=observed_support(source,case['actual_t'])
    physical=[np.asarray(v,np.float32) for v in old['physical_observations']]
    regions,facts=programs(support,physical,normal['env_actions'],first['env_actions'],data['q'].shape[1])
    need(equal(regions,case['expected_regions']) and equal(facts,case['expected_consequence']),'FIRST_ONLY_PREDECLARED_PROGRAMS')
    advance=copy.deepcopy(support).advance_delivered([int(child['actions'][a][0]) for a in meta['agent_order']])
    need(equal(observation,note['public_history_observation']) and equal(advance,note['public_history_advance']),'ONLY_DELIVERED_HISTORY_ADVANCE')
    rows=note['supply']['rows'];eligible=[]
    need(len(rows)==len(regions) and all(all(equal(r[k],v) for k,v in p.items()) for r,p in zip(rows,regions)),'PURE_PROGRAMS_AND_ACTUAL_SCAN_ROWS')
    for n,r in enumerate(rows):
        g=torch.tensor(r['group_gradient']);parts=[g[L.physical+s*L.message:L.physical+(s+1)*L.message] for s in range(L.members)]
        norms=[float(torch.linalg.vector_norm(p)) for p in parts];slot=max(range(L.members),key=lambda s:(norms[s],-s))
        ri=r['receiver_index'];A=r['desired_joints'];B=r['reference_joints']
        gap=float(np.float32(max(data['q'][ri,B])-max(data['q'][ri,A])))
        distance=None if norms[slot]==0 else max(0.,gap)/norms[slot]
        need(g.dtype==torch.float32 and torch.isfinite(g).all() and equal(norms,r['all_slot_gradient_L2']) and slot==r['slot'] and gap==r['normal_group_gap'] and distance==r['distance'],'ACTUAL_GROUP_GRADIENT_SLOT_DISTANCE')
        need(r['target']==A[int(np.argmax(data['q'][ri,A]))],'GROUP_REPRESENTATIVE')
        if distance is not None and np.isfinite(distance):eligible.append(n)
    need(child['costs'].get('first_response_dominance_program_supply_F',0)==child['costs'].get('first_response_dominance_program_supply_B',0)==len(rows),'ALL_ADDITIONAL_F_B_CHARGED')
    if not eligible:
        need(not note['applied'] and not child['traces'] and note['supply']['selected_index'] is None,'NO_FINITE_GROUP_EXACT_PARENT')
        for c,p in zip(compact['candidates'],old['candidates']):
            for k in ('receiver','slot','target','seed','iterations','initial','raw_message','legal_message','norm','env_actions','receiver_payload'):
                need(equal(c.get(k),p.get(k)),'PARENT_FALLBACK_'+k)
        need(compact['chosen']==old['chosen'],'PARENT_FALLBACK_CHOICE')
        return dict(status='PASS_NO_FINITE_PROGRAM',applied=False,delivery_changed=False,complete_G='NOT_MEASURED',primary_PGD=20,environment_calls=0)
    index=min(eligible,key=lambda n:(rows[n]['distance'],rows[n]['receiver_index']));r=rows[index]
    need(note['applied'] and note['supply']['selected_index']==index and equal(r,note['selected_request']),'DECLARED_PROGRAM_SELECTION')
    c=data['candidates'][1];cc=compact['candidates'][1];trace=child['traces'][0];tag=c[S.FIELD]
    ri=r['receiver_index'];lo=L.physical+r['slot']*L.message;hi=lo+L.message
    need(len(child['traces'])==1 and equal(c,trace['candidate']) and equal(tag,cc[S.FIELD]),'ACTUAL_SECOND_TRACE_AND_COMPACT')
    need((c['receiver'],c['slot'],c['target'],c['seed'],c['iterations'],c['objective'])==(meta['agent_order'][ri],r['slot'],r['target'],case['original_seeds']['ALT'],10,'PUBLIC_FIRST_RESPONSE_DOMINANCE_PROGRAM_MARGIN'),'EXACT_REAL_SECOND_RECIPE')
    need(len(trace['frames'])==tag['gradient_checks']==tag['objective_calls']==10,'TEN_ACTUAL_NATIVE_UPDATES')
    from custom_cleverhans.utils import clip_eta
    from custom_cleverhans.fast_gradient_method import optimize_linear
    center=torch.tensor(obs[ri][lo:hi])[None];g=torch.tensor(r['group_gradient'][lo:hi]);direction=(-g/torch.linalg.vector_norm(g))[None]
    initial=(center+clip_eta(direction,2,1.))[0].numpy()
    need(equal(initial,c['initial']) and equal(initial,trace['frames'][0]['message']),'ORIGINAL_GEOMETRIC_INITIALIZATION')
    for k,frame in enumerate(trace['frames']):
        from cold_live_logit_spread_margin import finite_message_gradient
        need(finite_message_gradient(torch.tensor(frame['gradient']))==frame['gradient_L2_FP32'],'ACTUAL_RECORDED_FP32_GRADIENT_NORM')
        margin=float(np.float32(max(frame['logits'][r['desired_joints']])-max(frame['logits'][r['reference_joints']])))
        need(margin==tag['unclamped_margins'][k] and min(0.,margin)==tag['objective_values'][k],'ACTUAL_GROUP_OBJECTIVE')
        point=center+clip_eta(torch.tensor(frame['message'])[None]+optimize_linear(torch.tensor(frame['gradient'])[None],.1,2)-center,2,1.)
        nxt=trace['frames'][k+1]['message'] if k<9 else c['raw'][lo:hi]
        need(equal(point[0].numpy(),nxt) and native.check(obs[ri],frame['full_input'],L,r['slot'])[0]<=1.+2e-6,'NATIVE_POINT1_SINGLE_SLOT_UPDATE')
    point,legal=native.resolve(obs[ri],c['raw'],L,r['slot'])
    need(equal(point,c['point']) and equal(legal,c['legal']) and c['norm']<=1.,'STRICT_FINAL_NATIVE_L2')
    second=signature(system,meta,compact,cc,normal);actual=second['env_actions'];label=int(cc['actual_joint'] if system=='RIAL' else actual[ri])
    need(point is None and tag['final_native_q'] is None or point is not None and int(np.argmax(tag['final_native_q']))==label,'REAL_FINAL_NATIVE_RESPONSE')
    bound=team_difference_lower_bound(support,actual,first['env_actions']);hit=actual[ri] in r['desired_env_actions'];goalok=sum(next_goal_flags(physical,actual))<=sum(next_goal_flags(physical,first['env_actions']))
    accepted=point is not None and hit and bound>0 and goalok
    need(note['accepted_second']==accepted and note['actual_region_hit']==hit and note['actual_team_difference_bound']==bound and note['actual_goal_count_not_increased']==goalok and data['chosen']==int(accepted),'ACTUAL_PROGRAM_ACCEPT_ELSE_FIRST')
    chosen=data['candidates'][data['chosen']]
    need(equal(child['actions'],chosen['actions']) and data['receiver']==chosen['receiver'],'TRUE_DELIVERED_RESPONSE')
    delivered=signature(system,meta,compact,compact['candidates'][compact['chosen']],normal)
    olddelivered=signature(system,meta,old,old['candidates'][old['chosen']],normal)
    return dict(status='PASS',applied=True,actual_region_hit=hit,accepted_second=accepted,first_retained=not accepted,
        delivery_changed=not equal(delivered,olddelivered),receiver_index=ri,slot=r['slot'],bound=bound,
        complete_G='NOT_MEASURED',primary_PGD=20,environment_calls=0,kernel_checks=10)
