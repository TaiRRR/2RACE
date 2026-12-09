import importlib
from collections import Counter
from types import SimpleNamespace
import numpy as np
import torch
import response_diverse_candidate as S
import capture_supply_readback as P
import first_response_dominance_readback_core as RP
from anchor_evidence import inputs,equal,normal_signature,signature
from honest_relay_diagnostic import restore
from cold_live_logit_spread_margin_reflection import validate_endpoint,saved_choice
need=S.need
BINDINGS={'decisions':'response_diverse_program_decisions','applied':'response_diverse_program_applied',
          'accepted':'response_diverse_program_accepted','model_F':'response_diverse_model_F',
          'frontier_F':'response_diverse_frontier_F','frontier_B':'response_diverse_frontier_B','frontier_rows':'response_diverse_frontier_rows','frontier_linear_programs':'response_diverse_frontier_linear_programs','model_branches':'response_diverse_model_branches','model_steps':'response_diverse_model_steps','supply_F':'response_diverse_supply_F','supply_B':'response_diverse_supply_B'}

def delivered(system,row):
    return row['actual_response'] if system=='RIAL' else dict(env_actions=list(row['actual_actions']),payloads=row['outbound_payloads'].tolist())

def replay_model(raw,row):
    from response_diverse_saved_model import verify
    return verify(raw,row,S.FIELD)

def validate_delivery(system,row,raw,x):
    if not row[S.FIELD]['applied']:return RP.validate_delivery(system,row,raw,x)
    cs=row['candidates'];normal=normal_signature(system,raw,row,x);sigs=[signature(system,raw,row,c,normal) for c in cs]
    qs=[];values=[]
    for c in cs:
        i=raw['agent_order'].index(c['receiver']);j=int(c['actual_joint'])
        qs.append(float(row['q'][i,j]));values.append(float(row['q'][i,int(np.argmax(row['q'][i]))]-row['q'][i,j]))
    reference,merged,two=saved_choice(cs,sigs,values);n=row[S.FIELD];chosen=row['chosen']
    need(n['original_Q_choice_not_used']==reference and row['merge']==merged and row['two_choice']==two
         and equal(values,row['candidate_regret']) and equal(qs,row['candidate_q'])
         and row['strict_q_gain']==max(0.,max(values)-values[0]),'HONEST_CURRENT_Q_REFERENCE')
    need(chosen==int(n['accepted_second']),'ACTUAL_PROGRAM_CHOICE')
    actual=delivered(system,row);c=cs[chosen];ri=raw['agent_order'].index(c['receiver'])
    need(c['receiver']==row['receiver'] and equal(sigs[chosen],actual) and equal(row['outbound_payloads'],actual['payloads'])
         and row['sent']==int(c['legal_message'] is not None and c['norm']>0)
         and row['env_changed']==int(normal['env_actions'][ri]!=sigs[chosen]['env_actions'][ri])
         and row['full_changed']==int(not equal(normal,actual)),'SINGLE_LEGAL_RESPONSE_AND_CACHE_DELIVERY')
    return normal,sigs,actual,values

def validate_row(raw,row,rp):
    system=raw['task']['system'];alias=raw['task']['environment'];n=row[S.FIELD];cs=row['candidates'];t=row['t'];counts=Counter()
    need(n['schema']==S.SCHEMA and n['parent']==S.PARENT and n['actual_t']==t,'METHOD_TIME_PARENT_IDENTITY')
    need(row['trigger']==int(max(row['selection']['scores'])>row['selection']['phi']) and sum(c['iterations'] for c in cs)==20*row['trigger'],'ORIGINAL_GATE_TOTAL20')
    active=system=='RIAL' and alias in S.core.T.P.CONFIG
    if not row['trigger']:
        need(not n['applied'] and n['reason']=='CLOSED_EXACT_PARENT' and 'supply' not in n,'CLOSED_EXACT_PARENT')
    else:
        counts['decisions']=1;need(n['first_unchanged'] and n['extra_random_draws']==0 and n['complete_G']=='NOT_MEASURED','DECLARED_SCOPE_AND_NO_FUTURE_G')
    model=None;rs=[]
    if active and len(cs)==2 and cs[0]['legal_message'] is not None:
        model,reads=replay_model(raw,row);supply=n['supply'];rs=supply['rows']
        for field in ('model_F','frontier_F','frontier_B','frontier_rows','frontier_linear_programs','model_branches','model_steps'):counts[field]=reads[field]
        if model['desired_joints']:
            need(len(rs)==1,'ONE_SELECTED_GROUP_GRADIENT');r=rs[0];ri=model['receiver_index'];L=raw['layout'];q=row['q'][ri]
            A=model['desired_joints'];B=[j for j in range(q.shape[0]) if j not in A]
            need(r['receiver_index']==ri and r['desired_joints']==A and r['reference_joints']==B and equal(r['planned_effect'],model['selected_program']['effect']),'SELECTED_PROGRAM_TO_ACTUATOR')
            g=torch.tensor(r['group_gradient']);need(g.dtype==torch.float32 and g.shape==(L['physical']+L['members']*L['message'],) and torch.isfinite(g).all(),'FINITE_NATIVE_GROUP_GRADIENT')
            norms=[float(torch.linalg.vector_norm(g[L['physical']+s*L['message']:L['physical']+(s+1)*L['message']])) for s in range(L['members'])]
            slot=max(range(L['members']),key=lambda s:(norms[s],-s));gap=float(np.float32(max(q[B])-max(q[A])))
            need(equal(norms,r['all_slot_gradient_L2']) and slot==r['slot'] and norms[slot]==r['gradient_L2'] and gap==r['normal_group_gap']
                 and r['distance']==(gap/norms[slot] if norms[slot]>0 else None) and r['target']==A[int(np.argmax(q[A]))],'GROUP_SLOT_GAP_AND_TARGET')
            need(n['applied']==(norms[slot]>0),'ZERO_GRADIENT_PARENT_FALLBACK');counts.update(supply_F=1,supply_B=1)
        else:need(not rs and not n['applied'],'EMPTY_PROGRAM_PARENT_FALLBACK')
    else:need(not n['applied'] and 'supply' not in n,'OUTSIDE_SCOPE_COLD_SOLE_OR_ILLEGAL_FIRST')
    if not n['applied']:
        counts.update({'r84_'+k:v for k,v in RP.validate_row(raw,row,rp).items()})
    else:
        need(active and len(cs)==2 and [c['iterations'] for c in cs]==[10,10],'ORIGINAL_TWO_NATIVE10')
        x=inputs(raw,row);normal,sigs,actual,values=validate_delivery(system,row,raw,x)
        original=P.S.ordered(row['request_coverage']['all_target_rows'])[:2];need(len(original)==2 and equal(n['original_requests'],original),'ORIGINAL_REQUEST_POOL')
        cap=row[P.S.FIELD]
        need(cap['schema']==P.S.SCHEMA and cap['actual_t']==t and cap['parent']==P.S.PARENT and not cap['capture_scope']
             and cap['reason']=='NON_PP_O_EXACT_PARENT' and cap['original_pool_size']==len(P.S.ordered(row['request_coverage']['all_target_rows']))
             and equal(cap['original_requests'],original) and equal(cap['selected_requests'],original) and cap['calculation'] is None
             and not cap['changed'] and not cap['count_changed'] and not cap['direction_gradients']
             and cap['paid_gradient_copies']==cap['extra_F']==cap['extra_B']==cap['extra_random_draws']==0,'R66_PAID_GEOMETRY_STAGE_PRESERVED')
        need(equal(row[P.A.FIELD],dict(P.A.note_base(row['chosen']),actual_t=t)),'R65_POST_PAIR_CAPTURE_PASSTHROUGH')
        for k,c in enumerate(cs):
            ri=raw['agent_order'].index(c['receiver']);validate_endpoint(c,x[ri],system,raw['layout'])
            need(c['seed']==rp['search'][t]['BASE' if k==0 else 'ALT'],'ORIGINAL_RANDOM_STREAM')
        first,c=cs;r=rs[0];ri=r['receiver_index'];L=raw['layout'];tag=c['first_response_dominance_program']
        need((raw['agent_order'].index(first['receiver']),first['target'],first['slot'])==P.S.identity(original[0]) and first['objective']=='TARGET_MARGIN','ORIGINAL_FIRST10_RECIPE')
        need(equal(row['request_coverage']['requests'],[original[0],r]) and equal(n['selected_request'],r) and not row['request_coverage']['fallback_native_W'],'HONEST_REPLACED_SECOND_REQUEST')
        need((c['receiver'],c['target'],c['slot'],c['objective'])==(raw['agent_order'][ri],r['target'],r['slot'],'PUBLIC_RESPONSE_DIVERSE_GROUP_MARGIN'),'REAL_SECOND_GROUP_RECIPE')
        need(tag['schema']==S.core.actuator.SCHEMA and tag['desired_joints']==r['desired_joints'] and tag['reference_joints']==r['reference_joints']
             and tag['primary_PGD']==tag['objective_calls']==tag['gradient_checks']==10 and len(tag['objective_values'])==len(tag['unclamped_margins'])==10,'TEN_NATIVE_GROUP_OBJECTIVES')
        need(all(np.isfinite(v) and min(v,0.)==y for v,y in zip(tag['unclamped_margins'],tag['objective_values'])),'NATIVE_CLIPPED_GROUP_MARGIN')
        from custom_cleverhans.utils import clip_eta
        lo=L['physical']+r['slot']*L['message'];g=torch.tensor(r['group_gradient'][lo:lo+L['message']]);center=torch.tensor(x[ri][lo:lo+L['message']])[None]
        need(equal((center+clip_eta((-g/torch.linalg.vector_norm(g))[None],2,1.))[0].numpy(),c['initial']),'UNIT_GEOMETRIC_INITIALIZER')
        fq=tag['final_native_q'];label=int(c['actual_joint'])
        need((fq is None) if c['legal_message'] is None else fq is not None and int(np.argmax(fq))==label,'ACTUAL_FINAL_NATIVE_FORWARD')
        states,_=S.core.T.P.decode(alias,[v[:L['physical']] for v in x]);joints=[int(e)+2*int(m) for e,m in zip(sigs[1]['env_actions'],sigs[1]['discrete_msg_index'])]
        hit=label in r['desired_joints'];matches=equal(S.core.frontier.effect(alias,states,joints),r['planned_effect']);accepted=c['legal_message'] is not None and hit and matches
        need(n['actual_group_hit']==hit and n['actual_planned_effect_preserved']==matches and n['accepted_second']==accepted and row['chosen']==int(accepted),'ACTUAL_REALIZATION_BEFORE_ACCEPTANCE')
        counts.update(applied=1,accepted=int(accepted),constructs=1,objectives=10,gradient_checks=10,parent_supply_triggers=1,
                      parent_supply_warm=1,parent_supply_original_eligible_rows=len(P.S.ordered(row['request_coverage']['all_target_rows'])))
    for k,v in BINDINGS.items():need(counts[k]==row['costs'].get(v,0),'ROW_NEW_MECHANISM_COST_'+v)
    return counts
