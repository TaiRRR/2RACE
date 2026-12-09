import importlib
from collections import Counter
from types import SimpleNamespace
import numpy as np
import torch
import public_navigation_successor_control as S
import navigation_arrival_readback as P
from public_navigation_memory_reader import MEMORY_BINDINGS,actual_actions,base_note
from anchor_evidence import inputs,equal,normal_signature,signature
from honest_relay_diagnostic import restore
need=S.need
SUCCESSOR_BINDINGS={'successor_decisions':'decisions','successor_choice_changes':'choice_changes',
                    'successor_extra_F':'F_calls','successor_public_advances':'public_advances'}

class Meter:
    def __init__(self):self.counts=Counter()
    def add(self,k,n=1):self.counts[k]+=n

def reference_public(raw,note):
    system=raw['task']['system'];native=importlib.import_module('frozen_rial_v12.native' if system=='RIAL' else 'frozen_v12.native')
    L=native.Layout(**raw['layout']);records=[]
    if note is not None and note['virtual_Q'] is not None:
        vv,qq=note['virtual_inputs'],note['virtual_Q']
        need(len(vv)==len(qq)==2,'TWO_RECORDED_REFERENCE_BRANCHES')
        for views,qs in zip(vv,qq):
            need(len(views)==len(qs)==3,'THREE_RECORDED_REFERENCE_MEMBERS')
            for x,q in zip(views,qs):
                need(x.dtype==q.dtype==np.float32 and x.shape==(L.width,) and q.shape==((L.q_outputs if system=='RIAL' else L.actions),)
                     and np.isfinite(x).all() and np.isfinite(q).all(),'RECORDED_REFERENCE_FP32_INPUT_Q')
                for old,prior in records:
                    if np.array_equal(x,old):need(np.array_equal(q,prior),'SAME_REFERENCE_INPUT_SAME_Q')
                records.append((x,q))
    def lookup(x):
        for old,q in records:
            if np.array_equal(x,old):return torch.from_numpy(q.copy())
        raise ValueError('UNRECORDED_RECONSTRUCTED_REFERENCE_INPUT')
    return SimpleNamespace(alias=raw['task']['environment'],agents=raw['agent_order'],layout=L,
        native=SimpleNamespace(get_action_logits=lookup),meter=Meter())

def validate_row(raw,row,rp,support):
    system=raw['task']['system'];nav=raw['task']['environment']=='Nav';t=row['t'];n=row[S.FIELD];m=row[S.MEMORY_FIELD]
    need(n['schema']==S.feedback.SCHEMA and n['parent']==S.PARENT and n['actual_t']==t and n['navigation']==nav,'SUCCESSOR_PARENT_SCHEMA_TIME')
    need(n['environment_queries']==0 and not n['virtual_inputs_delivered'],'NO_VIRTUAL_DELIVERY_OR_ENV_QUERY')
    need(m['schema']==S.SCHEMA and m['parent']==S.BASE_PARENT and m['actual_t']==t and m['navigation']==nav,'MEMORY_REFERENCE_PARENT_SCHEMA_TIME')
    need(m['extra_F']==m['extra_B']==m['extra_random_draws']==m['environment_queries']==0 and not m['full_belief_state'] and m['unselected_G']=='NOT_MEASURED','MEMORY_PERMISSION')
    observation=None
    if nav:
        need(support is not None,'ACTUAL_CHILD_PUBLIC_HISTORY_REQUIRED')
        observation=support.observe([np.asarray(v,np.float32) for v in row['physical_observations']],t)
    else:need(support is None,'NO_NONNAV_SUPPORT')
    need(equal(observation,m['observation']),'EXACT_PUBLIC_HISTORY_FILTER')
    successor=None
    if row['trigger']:
        x=inputs(raw,row);old=m['choice']['original'];need(type(old) is int and 0<=old<len(row['candidates']),'BASE_R60_CHOICE_INDEX')
        base=P.set_delivery(system,row,raw,x,old)
        counts=P.validate_row(raw,base,rp)
        obs,normal,data=restore(system,raw,base);public=reference_public(raw,n['choice'])
        if nav:parent_choice,memory_note=S.choose(public,obs,data,support)
        else:parent_choice,memory_note=old,base_note(old,False)
        need(equal(memory_note,m['choice']) and parent_choice==n['parent_choice'],'EXACT_R62_REFERENCE_ON_CHILD_HISTORY')
        chosen=parent_choice
        if nav:
            data['chosen']=parent_choice;data['public_physical_relay']=row['public_physical_relay']
            chosen,successor=S.feedback.choose(public,obs,data,support,t)
            need(equal(successor,n['choice']),'RECONSTRUCTED_FULL_SUCCESSOR_INPUT_Q_RULE_TIE')
            need(public.meter.counts.get('nav_successor_F_calls',0)==successor['extra_F'],'REFERENCE_QUERY_COUNT')
            need(public.meter.counts.get('nav_successor_public_advances',0)==successor['public_advances'],'REFERENCE_ARITHMETIC_COUNT')
            counts.update(successor_decisions=1,successor_choice_changes=int(successor['changed']),
                successor_extra_F=successor['extra_F'],successor_public_advances=successor['public_advances'])
        need(chosen==row['chosen']==n['final_choice'],'FINAL_SUCCESSOR_CHOICE')
        expected=P.set_delivery(system,row,raw,x,chosen)
        sig=signature(system,raw,row,row['candidates'][chosen],normal_signature(system,raw,row,x))
        actual=row['actual_response'] if system=='RIAL' else dict(env_actions=list(row['actual_actions']),payloads=[v.tolist() for v in row['outbound_payloads']])
        need(equal(actual,sig) and equal(row['outbound_payloads'],expected['outbound_payloads']),'ACTUAL_EXISTING_LEGAL_RESPONSE_ONLY')
        for k in ('receiver','sent','env_changed','full_changed'):need(equal(row[k],expected[k]),'SUCCESSOR_DELIVERY_METADATA_'+k)
    else:
        counts=P.validate_row(raw,row,rp)
        need(equal(m['choice'],base_note(row.get('chosen'),nav)) and n['parent_choice']==n['final_choice']==row.get('chosen'),'CLOSED_EXACT_PARENT')
    need(equal(successor,n['choice']),'SUCCESSOR_SCOPE_OR_CLOSED')
    advance=support.advance_delivered(actual_actions(system,row)) if nav else None
    need(equal(advance,m['advance']),'ONLY_FINAL_DELIVERED_ACTION_ADVANCES_HISTORY')
    if nav:
        bounds=m['choice']['bounds']
        counts.update(memory_observed_steps=1,memory_observation_comparisons=observation['observation_hypothesis_comparisons'],
            memory_propagated_member_states=advance['propagated_member_states'],
            memory_candidate_support_evaluations=sum(v['evaluated_member_states'] for v in bounds) if bounds is not None else 0,
            memory_choice_changes=int(m['choice']['changed']))
    return counts
