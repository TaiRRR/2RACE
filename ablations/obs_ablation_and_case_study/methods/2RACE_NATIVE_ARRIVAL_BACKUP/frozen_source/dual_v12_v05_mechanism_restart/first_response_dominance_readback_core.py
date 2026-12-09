import copy,importlib
from collections import Counter
import numpy as np
import torch
import first_response_dominance_candidate as S
import capture_supply_readback as P
from anchor_evidence import inputs,equal,normal_signature,signature
from cold_live_logit_spread_margin_reflection import validate_endpoint,saved_choice
from first_response_dominance_regions import programs,team_difference_lower_bound
from public_navigation_arrival import next_goal_flags
need=S.need
parent_delivery=P.validate_delivery
BINDINGS={'applied':'first_response_dominance_program_applied','accepted':'first_response_dominance_program_accepted',
    'supply_rows':'first_response_dominance_program_supply_rows','supply_F':'first_response_dominance_program_supply_F',
    'supply_B':'first_response_dominance_program_supply_B','program_receivers':'first_response_dominance_program_program_receivers',
    'support_comparisons':'first_response_dominance_program_support_comparisons','constructs':'first_response_dominance_program_constructs',
    'objective_calls':'first_response_dominance_program_objective_calls','gradient_checks':'first_response_dominance_program_gradient_checks',
    'observation_comparisons':'first_response_dominance_observation_comparisons','history_propagations':'first_response_dominance_history_propagations'}

def delivered_env(system,row):return list(row['actual_actions'] if system=='OBS' else row['actual_response']['env_actions'])

def current_support(raw,row):
    support=S.belief.Support();prefix=raw['steps'][:row['t']];need([p['t'] for p in prefix]==list(range(row['t'])),'COMPLETE_PUBLIC_HISTORY')
    for p in prefix:
        support.observe([np.asarray(v,np.float32) for v in p['physical_observations']],int(p['t']));support.advance_delivered(delivered_env(raw['task']['system'],p))
    observation=support.observe([np.asarray(v,np.float32) for v in row['physical_observations']],int(row['t']))
    return support,observation

def validate_delivery(system,row,raw,x):
    if not row[S.FIELD]['applied']:return parent_delivery(system,row,raw,x)
    cs=row['candidates'];normal=normal_signature(system,raw,row,x);sigs=[signature(system,raw,row,c,normal) for c in cs]
    values=[];qs=[]
    for c in cs:
        ri=raw['agent_order'].index(c['receiver']);actual=int(c['actual_joint'] if system=='RIAL' else c['env_actions'][ri])
        qs.append(float(row['q'][ri,actual]));values.append(float(row['q'][ri,int(np.argmax(row['q'][ri]))]-row['q'][ri,actual]))
    reference,merged,two=saved_choice(cs,sigs,values);chosen=row['chosen'];n=row[S.FIELD]
    need(n['original_Q_choice_not_used']==reference and row['merge']==merged and row['two_choice']==two and equal(values,row['candidate_regret'])
        and equal(qs,row['candidate_q']) and row['strict_q_gain']==max(0.,max(values)-values[0]),'HONEST_Q_REFERENCE_NOT_FINAL_SELECTOR')
    need(chosen==int(n['accepted_second']),'REAL_PROGRAM_SELECTOR')
    delivered=row['actual_response'] if system=='RIAL' else dict(env_actions=list(row['actual_actions']),payloads=[v.tolist() for v in row['outbound_payloads']])
    c=cs[chosen];ri=raw['agent_order'].index(c['receiver'])
    need(c['receiver']==row['receiver'] and equal(sigs[chosen],delivered) and equal(row['outbound_payloads'],delivered['payloads'])
        and row['sent']==int(c['legal_message'] is not None and c['norm']>0) and row['env_changed']==int(normal['env_actions'][ri]!=sigs[chosen]['env_actions'][ri])
        and row['full_changed']==int(not equal(normal,delivered)),'SINGLE_LEGAL_RESPONSE_AND_PAYLOAD_DELIVERED')
    return normal,sigs,delivered,values

def validate_row(raw,row,rp):
    system=raw['task']['system'];t=row['t'];note=row[S.FIELD];cs=row['candidates'];counts=Counter();nav=raw['task']['environment']=='Nav'
    need(note['schema']==S.SCHEMA and note['parent']==S.PARENT and note['actual_t']==t,'EXACT_METHOD_TIME_PARENT')
    need(sum(c['iterations'] for c in cs)==(20 if row['trigger'] else 0) and row['trigger']==int(max(row['selection']['scores'])>row['selection']['phi']),'ORIGINAL_GATE_TOTAL20')
    support=None
    if nav:
        support,observation=current_support(raw,row);advance=copy.deepcopy(support).advance_delivered(delivered_env(system,row))
        need(equal(observation,note['public_history_observation']) and equal(advance,note['public_history_advance']),'PUBLIC_HISTORY_ACTUAL_DELIVERY')
        counts.update(observation_comparisons=observation['observation_hypothesis_comparisons'],history_propagations=advance['propagated_member_states'])
    else:need(not note['applied'] and 'public_history_observation' not in note,'NONNAV_EXACT_PARENT')
    if not row['trigger']:
        need(not note['applied'] and note['reason']=='CLOSED_EXACT_PARENT','CLOSED_BRANCH')
        P.validate_row(raw,row,rp);return counts
    x=inputs(raw,row);normal,sigs,delivered,values=validate_delivery(system,row,raw,x)
    native=importlib.import_module(('frozen_v12' if system=='OBS' else 'frozen_rial_v12')+'.native');L=native.Layout(**raw['layout'])
    rows=[];selected=None
    if nav and len(cs)==2 and cs[0]['legal_message'] is not None:
        regions,facts=programs(support,[v[:27] for v in x],normal['env_actions'],sigs[0]['env_actions'],row['q'].shape[1])
        supply=note['supply'];rows=supply['rows'];eligible=[]
        need(all(equal(supply[k],v) for k,v in facts.items()) and len(rows)==len(regions) and supply['no_local_distance_cutoff'],'FIRST_RESPONSE_PROGRAMS_NOT_ORIGINAL_SECOND')
        for i,(r,p) in enumerate(zip(rows,regions)):
            need(all(equal(r[k],v) for k,v in p.items()),'COMPLETE_PROGRAM_PARTITION')
            g=torch.tensor(r['group_gradient']);need(g.dtype==torch.float32 and g.shape==(L.width,) and torch.isfinite(g).all(),'FINITE_ACTUAL_GRADIENT')
            norms=[float(torch.linalg.vector_norm(g[L.physical+s*L.message:L.physical+(s+1)*L.message])) for s in range(L.members)]
            slot=max(range(L.members),key=lambda s:(norms[s],-s));q=row['q'][r['receiver_index']];A=r['desired_joints'];B=r['reference_joints']
            gap=float(np.float32(max(q[B])-max(q[A])));distance=None if norms[slot]==0 else max(0.,gap)/norms[slot]
            need(equal(norms,r['all_slot_gradient_L2']) and norms[slot]==r['gradient_L2'] and slot==r['slot'] and gap==r['normal_group_gap'] and distance==r['distance'] and r['target']==A[int(np.argmax(q[A]))],'ACTUAL_SLOT_DISTANCE_AND_TARGET')
            if distance is not None and np.isfinite(distance):eligible.append(i)
        selected=min(eligible,key=lambda i:(rows[i]['distance'],rows[i]['receiver_index'])) if eligible else None
        need(selected==supply['selected_index'] and note['applied']==(selected is not None),'STABLE_PROGRAM_DECISION')
        counts.update(supply_rows=len(rows),supply_F=len(rows),supply_B=len(rows),program_receivers=facts['program_receivers'],support_comparisons=facts['support_comparisons'])
    else:need(not note['applied'] and 'supply' not in note,'COLD_SINGLE_OR_ILLEGAL_FIRST_FALLBACK')
    if not note['applied']:
        counts.update({'parent_supply_'+k:v for k,v in P.validate_row(raw,row,rp).items()});counts['parent_fallback']+=1;return counts
    need(nav and len(cs)==2 and [c['iterations'] for c in cs]==[10,10] and note['first_unchanged'] and note['extra_random_draws']==0,'TWO_REAL_PATHS_ORIGINAL_BUDGET')
    for k,c in enumerate(cs):
        ri=raw['agent_order'].index(c['receiver']);validate_endpoint(c,x[ri],system,raw['layout']);need(c['seed']==rp['search'][t]['BASE' if k==0 else 'ALT'],'ORIGINAL_SEEDS')
    original=P.S.ordered(row['request_coverage']['all_target_rows'])[:2]
    need(len(original)==2 and equal(note['original_requests'],original),'ORIGINAL_FIRST_REQUEST_POOL')
    cap=row[P.S.FIELD]
    need(cap['schema']==P.S.SCHEMA and cap['actual_t']==t and not cap['capture_scope'] and cap['reason']=='NON_PP_O_EXACT_PARENT'
        and equal(cap['original_requests'],original) and equal(cap['selected_requests'],original) and not cap['changed'] and cap['paid_gradient_copies']==0,'PRESERVED_R66_ORIGINAL_GEOMETRY_NOTE')
    need(equal(row[P.A.FIELD],dict(P.A.note_base(row['chosen']),actual_t=t)),'R65_NON_PPO_CHOICE_UNCHANGED')
    r=rows[selected];first=cs[0];c=cs[1];ri=r['receiver_index'];tag=c[S.FIELD]
    need((raw['agent_order'].index(first['receiver']),first['target'],first['slot'])==P.S.identity(original[0]) and first['objective']=='TARGET_MARGIN','ORIGINAL_FIRST10_RECIPE')
    need(equal(row['request_coverage']['requests'],[original[0],r]) and equal(r,note['selected_request']) and not row['request_coverage']['fallback_native_W'],'ACTUAL_REQUESTS_HONESTLY_RECORDED')
    need((c['receiver'],c['target'],c['slot'],c['objective'])==(raw['agent_order'][ri],r['target'],r['slot'],'PUBLIC_FIRST_RESPONSE_DOMINANCE_PROGRAM_MARGIN'),'REAL_SECOND_GROUP_RECIPE')
    need(tag['schema']==S.core.SCHEMA and equal(tag['desired_joints'],r['desired_joints']) and equal(tag['reference_joints'],r['reference_joints'])
        and tag['primary_PGD']==tag['objective_calls']==tag['gradient_checks']==10 and len(tag['objective_values'])==len(tag['unclamped_margins'])==10,'TEN_NATIVE_GROUP_OBJECTIVES')
    need(all(np.isfinite(v) and min(v,0.)==y for v,y in zip(tag['unclamped_margins'],tag['objective_values'])),'EXACT_GROUP_CLIPPED_OBJECTIVE')
    from custom_cleverhans.utils import clip_eta
    lo=L.physical+r['slot']*L.message;g=torch.tensor(r['group_gradient'][lo:lo+L.message]);center=torch.tensor(x[ri][lo:lo+L.message])[None]
    need(equal((center+clip_eta((-g/torch.linalg.vector_norm(g))[None],2,1.))[0].numpy(),c['initial']),'ORIGINAL_UNIT_GEOMETRIC_INITIALIZATION')
    label=int(c['actual_joint'] if system=='RIAL' else c['env_actions'][ri]);fq=tag['final_native_q']
    need(fq is None if c['legal_message'] is None else fq is not None and int(np.argmax(fq))==label,'ACTUAL_FINAL_FORWARD')
    actual=sigs[1]['env_actions'];bound=team_difference_lower_bound(support,actual,sigs[0]['env_actions']);hit=actual[ri] in r['desired_env_actions']
    goalok=sum(next_goal_flags([v[:27] for v in x],actual))<=sum(next_goal_flags([v[:27] for v in x],sigs[0]['env_actions']))
    accepted=c['legal_message'] is not None and hit and bound>0 and goalok
    need(note['actual_region_hit']==hit and note['actual_team_difference_bound']==bound and note['actual_goal_count_not_increased']==goalok
        and note['accepted_second']==accepted and note['first_retained']==(not accepted) and row['chosen']==int(accepted),'ACTUAL_SECOND_ACCEPT_ELSE_FIRST')
    counts.update(applied=1,accepted=int(accepted),first_retained=int(not accepted),region_hit=int(hit),constructs=1,objective_calls=10,gradient_checks=10,parent_supply_triggers=1)
    return counts
