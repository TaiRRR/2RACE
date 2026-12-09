import importlib
from types import SimpleNamespace
import numpy as np
import public_navigation_memory_choice as S
import navigation_arrival_readback as P
from anchor_evidence import inputs,equal
from honest_relay_diagnostic import restore
need=S.need
set_delivery=P.set_delivery
key=P.key
science=P.science
BINDINGS=dict(P.BINDINGS)
ARRIVAL_BINDINGS=dict(P.ARRIVAL_BINDINGS)
MEMORY_BINDINGS={
    'memory_observed_steps':'observed_steps',
    'memory_observation_comparisons':'observation_hypothesis_comparisons',
    'memory_propagated_member_states':'propagated_member_states',
    'memory_candidate_support_evaluations':'candidate_support_evaluations',
    'memory_choice_changes':'choice_changes'}
def actual_actions(system,row):
    return list(row['actual_response']['env_actions'] if system=='RIAL' else row['actual_actions'])
def base_note(original,nav):
    return dict(original=original,chosen=original,changed=False,goal_counts=None,bounds=None,
                reason='CLOSED_EXACT_PARENT' if nav else 'NONNAV_EXACT_PARENT')
def validate_delivery(system,row,raw,x,support):
    nav=raw['task']['environment']=='Nav';old=row[S.FIELD]['choice']['original']
    need(type(old) is int and 0<=old<len(row['candidates']),'ACTUAL_PUBLIC_HISTORY_PARENT_CHOICE')
    base=set_delivery(system,row,raw,x,old)
    normal,sigs,parent_delivered,values=P.validate_delivery(system,base,raw,x)
    if nav:
        need(support is not None and support.observed and support.next_t==row['t'],'CURRENT_CHILD_PUBLIC_HISTORY_SUPPORT')
        obs,_,data=restore(system,raw,base)
        native=importlib.import_module('frozen_rial_v12.native' if system=='RIAL' else 'frozen_v12.native')
        public=SimpleNamespace(alias='Nav',agents=raw['agent_order'],layout=native.Layout(**raw['layout']))
        chosen,note=S.choose(public,obs,data,support)
    else:
        need(support is None,'NO_NONNAV_HISTORY');chosen=old;note=base_note(old,False)
    need(equal(note,row[S.FIELD]['choice']) and chosen==row['chosen'],'EXACT_PUBLIC_HISTORY_CHOICE_AND_TIE')
    actual=row['actual_response'] if system=='RIAL' else dict(env_actions=list(row['actual_actions']),payloads=[v.tolist() for v in row['outbound_payloads']])
    expected=set_delivery(system,row,raw,x,chosen)
    need(equal(actual,sigs[chosen]) and equal(row['outbound_payloads'],expected['outbound_payloads']),'ACTUAL_EXISTING_LEGAL_RESPONSE_ONLY')
    for k in ('receiver','sent','env_changed','full_changed'):need(equal(row[k],expected[k]),'PUBLIC_HISTORY_DELIVERY_METADATA_'+k)
    return normal,sigs,actual,values
def validate_row(raw,row,rp,support):
    n=row[S.FIELD];system=raw['task']['system'];nav=raw['task']['environment']=='Nav';t=row['t']
    need(n['schema']==S.SCHEMA and n['parent']==S.PARENT and n['actual_t']==t and n['navigation']==nav,'PUBLIC_HISTORY_SCHEMA_PARENT_TIME')
    need(n['extra_F']==n['extra_B']==n['extra_random_draws']==n['environment_queries']==0 and not n['full_belief_state'] and n['unselected_G']=='NOT_MEASURED','PUBLIC_HISTORY_PERMISSION_AND_NO_QUERY')
    observation=None
    if nav:
        need(support is not None,'NAV_HISTORY_REQUIRED')
        observation=support.observe([np.asarray(v,np.float32) for v in row['physical_observations']],t)
    else:need(support is None,'NONNAV_HISTORY_ABSENT')
    need(equal(n['observation'],observation),'EXACT_PUBLIC_OBSERVATION_FILTER')
    if row['trigger']:
        x=inputs(raw,row);base=set_delivery(system,row,raw,x,n['choice']['original'])
        counts=P.validate_row(raw,base,rp);validate_delivery(system,row,raw,x,support)
    else:
        counts=P.validate_row(raw,row,rp)
        need(equal(n['choice'],base_note(row.get('chosen'),nav)),'CLOSED_PUBLIC_HISTORY_EXACT_PARENT')
    advance=support.advance_delivered(actual_actions(system,row)) if nav else None
    need(equal(n['advance'],advance),'ONLY_ACTUAL_DELIVERED_ACTION_PROPAGATED')
    if nav:
        bounds=n['choice']['bounds']
        counts.update(memory_observed_steps=1,memory_observation_comparisons=observation['observation_hypothesis_comparisons'],
                      memory_propagated_member_states=advance['propagated_member_states'],
                      memory_candidate_support_evaluations=sum(b['evaluated_member_states'] for b in bounds) if bounds is not None else 0,
                      memory_choice_changes=int(n['choice']['changed']))
    return counts
