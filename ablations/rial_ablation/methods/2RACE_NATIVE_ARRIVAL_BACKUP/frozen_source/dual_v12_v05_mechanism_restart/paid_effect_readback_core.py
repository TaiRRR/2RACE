import copy
import numpy as np
import paid_effect_program as S
import bounded_age_readback_core as parent
import capture_consistency_candidate as capture
from anchor_evidence import inputs,equal,normal_signature,signature
need=S.need
delivered=parent.delivered
BINDINGS=dict(parent.BINDINGS,effect_eligible='paid_effect_eligible',effect_changes='paid_effect_changes',
              effect_comparisons='paid_effect_program_comparisons',effect_age_comparisons='paid_effect_age_comparisons')

def validate_row(raw,row,rp,observation=None,propagations=None):
    n=row[S.FIELD];t=row['t'];system=raw['task']['system'];alias=raw['task']['environment']
    active=system=='RIAL' and alias in S.choice.T.P.CONFIG
    need(n['schema']==S.SCHEMA and n['parent']==S.PARENT and n['actual_t']==t,'ACTUAL_EFFECT_METHOD_IDENTITY')
    need(n['extra_F']==n['extra_B']==n['extra_PGD']==n['extra_random_draws']==0 and n['unselected_G']=='NOT_MEASURED','NO_EXTRA_QUERIES_OR_FUTURE_RETURN')
    shadow=row
    if n['changed']:
        need(active and row['trigger'] and n['eligible'] and n['original'] in (0,1) and n['chosen']==1-n['original'],'STRICT_CHANGED_ACTUAL_PAIR')
        shadow=copy.deepcopy(row);shadow.update(n['parent_final']);need(shadow['chosen']==n['original'],'ORIGINAL_SELECTION_REFERENCE')
        response=n['parent_response'];shadow['outbound_payloads']=np.asarray(response['payloads'],dtype=row['outbound_payloads'].dtype)
        shadow['actual_response']=response
        need(equal(row[capture.FIELD],dict(capture.note_base(row['chosen']),actual_t=t)),'HONEST_LATER_NON_PP_CAPTURE_NOTE')
        shadow[capture.FIELD]=dict(capture.note_base(n['original']),actual_t=t)
    else:need(n['parent_final'] is None and 'parent_response' not in n and n['chosen']==n['original'],'NO_HIDDEN_SELECTION_OVERRIDE')
    counts=parent.validate_row(raw,shadow,rp,observation,propagations)
    cs=row['candidates'];pair_eligible=active and row['trigger'] and row['two_choice'] and not row['merge'] and len(cs)==2 and all(c['legal_message'] is not None for c in cs)
    model=row.get(S.parent.parent.FIELD,{}).get('supply',{}).get('model',{})
    eligible=bool(pair_eligible and model.get('applied') and model.get('choice'))
    need(n['eligible']==eligible,'ACTUAL_PAID_MODEL_AND_LEGAL_PAIR_SCOPE')
    comparisons=members=0
    if eligible:
        need(observation is not None and equal(observation['bounds'],model['choice']['public_age_bounds']),'CURRENT_INDEPENDENT_AGE_VARIABLES')
        need(model['actual_t']==t and model['horizon']==min(3,raw['task']['horizon']-t-1),'CURRENT_SAME_FINITE_PAID_MODEL')
        states,reason=S.choice.T.P.decode(alias,[x[:raw['layout']['physical']] for x in inputs(raw,row)])
        need(states is not None,'APPLIED_PAID_MODEL_PUBLIC_STATE')
        chosen,calc=S.choice.choose(alias,states,[list(map(int,c['full_response']['joint_index'])) for c in cs],model['programs'],model['choice']['costs'],observation['bounds'],n['original'])
        need(equal(calc,n['calculation']) and n['reason']==calc['reason'] and chosen==n['chosen'] and n['changed']==calc['changed'],'EXACT_ALREADY_PAID_ACTUAL_EFFECT_CORRECTION')
        comparisons=calc['program_effect_comparisons'];members=calc['affine_member_comparisons']
    else:
        need(n['calculation'] is None and not n['changed'],'NO_EFFECT_OUTSIDE_SCOPE')
        reason='NONTRAFFIC_EXACT_PARENT' if not active else 'CLOSED_EXACT_PARENT' if not row['trigger'] else 'NO_PAID_MODEL_EXACT_PARENT' if pair_eligible else 'PRESERVE_PARENT_PAIR_SCOPE'
        need(n['reason']==reason,'ORIGINAL_SCOPE_REASON')
    need(row.get('chosen')==n['chosen'],'FINAL_NATIVE_CHOICE')
    if row['trigger']:
        x=inputs(raw,row);normal=normal_signature(system,raw,row,x);sigs=[signature(system,raw,row,c,normal) for c in cs];chosen=row['chosen'];c=cs[chosen];ri=raw['agent_order'].index(c['receiver'])
        if n['changed']:need(equal(sigs[n['original']],n['parent_response']),'REAL_PARENT_RESPONSE_NOT_SYNTHETIC')
        need(equal(delivered(system,row),sigs[chosen]) and equal(row['outbound_payloads'],sigs[chosen]['payloads']) and row['receiver']==c['receiver'],'ACTUAL_COMPLETE_SELECTED_DELIVERY')
        need(row['sent']==int(c['legal_message'] is not None and c['norm']>0) and row['env_changed']==int(normal['env_actions'][ri]!=sigs[chosen]['env_actions'][ri])
             and row['full_changed']==int(not equal(normal,sigs[chosen])),'ACTUAL_SELECTED_INPUT_FLAGS')
    counts.update(effect_eligible=int(eligible),effect_changes=int(n['changed']),effect_comparisons=comparisons,effect_age_comparisons=members)
    for k,v in BINDINGS.items():need(counts[k]==row['costs'].get(v,0),'ACTUAL_EFFECT_COST_'+v)
    return counts
