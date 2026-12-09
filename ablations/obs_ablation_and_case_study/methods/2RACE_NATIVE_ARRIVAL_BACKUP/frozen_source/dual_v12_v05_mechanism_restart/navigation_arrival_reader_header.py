import hashlib,json,statistics,time
from collections import Counter,defaultdict
from decimal import Decimal
from types import SimpleNamespace
import numpy as np
import context as C
import navigation_arrival_candidate as S
import navigation_progress_readback as P
from anchor_evidence import inputs,equal,normal_signature,signature
from reflection import write_csv
from evaluation import evaluate
from research_continuity import after_evaluation
need=S.need
key=P.key
BINDINGS=dict(P.BINDINGS)
ARRIVAL_BINDINGS={'triggers':'decisions','arrival_selection_changes':'changes','arrival_public_view_checks':'public_view_checks','arrival_goal_count_reduction':'goal_count_reduction'}

def set_delivery(system,row,raw,x,chosen):
    r=dict(row);normal=normal_signature(system,raw,row,x);cs=row['candidates'];c=cs[chosen]
    delivered=signature(system,raw,row,c,normal);ri=raw['agent_order'].index(c['receiver'])
    r.update(chosen=chosen,receiver=c['receiver'],sent=int(c['legal_message'] is not None and c['norm']>0),
        env_changed=int(normal['env_actions'][ri]!=delivered['env_actions'][ri]),full_changed=int(not equal(normal,delivered)),
        outbound_payloads=np.asarray(delivered['payloads'],np.float32))
    if system=='RIAL':r['actual_response']=delivered
    else:r['actual_actions']=list(delivered['env_actions'])
    return r

def validate_delivery(system,row,raw,x):
    n=row[S.FIELD];need(type(n['original_chosen']) is int and 0<=n['original_chosen']<len(row['candidates']),'ACTUAL_PARENT_CHOICE_INDEX')
    old=n['original_chosen'];base=set_delivery(system,row,raw,x,old)
    normal,sigs,parent_delivered,values=P.validate_delivery(system,base,raw,x)
    eligible=raw['task']['environment']=='Nav' and not row['merge'] and row['two_choice'] and len(sigs)==2 and all(c['legal_message'] is not None for c in row['candidates'])
    chosen=old;flags=None;counts=None;reduction=checks=0;reason='EXACT_PARENT_SCOPE'
    if eligible:
        flags=[S.next_goal_flags([v[:27] for v in x],s['env_actions']) for s in sigs];counts=list(map(sum,flags));minimum=min(counts)
        chosen=old if counts[old]==minimum else counts.index(minimum);reduction=counts[old]-counts[chosen];checks=6
        reason='STRICT_PUBLIC_ARRIVAL_MINIMUM' if chosen!=old else 'MINIMUM_OR_TIE_EXACT_PARENT'
    need(n['reason']==reason and n['applied']==eligible and n['chosen']==row['chosen']==chosen and n['changed']==(chosen!=old),'ACTUAL_ARRIVAL_CHOICE_SCOPE_AND_TIE')
    need(n['candidate_goal_flags']==flags and n['candidate_goal_counts']==counts and n['goal_count_reduction']==reduction and n['public_view_checks']==checks,'PUBLIC_CURRENT_ARRIVAL_ALGEBRA')
    actual=row['actual_response'] if system=='RIAL' else dict(env_actions=list(row['actual_actions']),payloads=[v.tolist() for v in row['outbound_payloads']])
    expected=set_delivery(system,row,raw,x,chosen)
    need(equal(sigs[chosen],actual) and equal(row['outbound_payloads'],expected['outbound_payloads']),'ONLY_ACTUAL_LEGAL_RESPONSE_DELIVERED')
    for k in ('receiver','sent','env_changed','full_changed'):need(equal(row[k],expected[k]),'ACTUAL_DELIVERY_METADATA_'+k)
    return normal,sigs,actual,values

def validate_row(raw,row,rp):
    n=row[S.FIELD];system=raw['task']['system'];t=row['t']
    need(n['schema']==S.SCHEMA and n['parent']==S.PARENT and n['actual_t']==t,'ACTUAL_PARENT_TIME_SCHEMA')
    need(n['extra_F']==n['extra_B']==n['extra_random_draws']==n['queried_environment_transitions']==0 and n['unselected_G']=='NOT_MEASURED','NO_NEW_QUERY_OR_FUTURE_LABEL')
    if not row['trigger']:
        need(n['reason']=='CLOSED_EXACT_PARENT' and not n['changed'] and not n['applied'] and n['chosen']==n['original_chosen']
            and n['candidate_goal_flags'] is None and n['candidate_goal_counts'] is None and n['public_view_checks']==n['goal_count_reduction']==0,'CLOSED_PARENT_EXACT')
        return P.validate_row(raw,row,rp)
    x=inputs(raw,row);base=set_delivery(system,row,raw,x,int(n['original_chosen']))
    counts=P.validate_row(raw,base,rp);validate_delivery(system,row,raw,x)
    counts.update(arrival_applied=int(n['applied']),arrival_selection_changes=int(n['changed']),arrival_public_view_checks=n['public_view_checks'],arrival_goal_count_reduction=n['goal_count_reduction'])
    return counts

def science(value):
    if isinstance(value,dict):return {k:science(v) for k,v in value.items() if 'seconds' not in k}
    if isinstance(value,(list,tuple)):return [science(v) for v in value]
    return value
