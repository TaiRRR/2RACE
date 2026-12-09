import hashlib,json,statistics,time,importlib
from collections import Counter,defaultdict
from decimal import Decimal
from types import SimpleNamespace
import numpy as np
import context as C
import clearance_cost_candidate as S
import physical_relay_readback as P
from navigation_arrival_readback import set_delivery,science
from anchor_evidence import inputs,equal,normal_signature,signature
from honest_relay_diagnostic import restore
from reflection import write_csv
from evaluation import evaluate
from research_continuity import after_evaluation
need=S.need
key=P.key
BINDINGS=dict(P.BINDINGS)
CLEARANCE_BINDINGS={'triggers':'decisions','clearance_choice_changes':'changes','clearance_member_updates':'public_member_updates','clearance_point_lookups':'public_point_lookups','clearance_steps':'public_steps'}

def validate_delivery(system,row,raw,x):
    n=row[S.FIELD];old=n['original_chosen']
    need(type(old) is int and 0<=old<len(row['candidates']),'ACTUAL_PARENT_CHOICE_INDEX')
    base=set_delivery(system,row,raw,x,old)
    normal,sigs,parent_delivered,values=P.validate_delivery(system,base,raw,x)
    obs,native_normal,data=restore(system,raw,base)
    native=importlib.import_module('frozen_v12.native' if system=='OBS' else 'frozen_rial_v12.native')
    public=SimpleNamespace(alias=raw['task']['environment'],layout=native.Layout(**raw['layout']),agents=raw['agent_order'])
    chosen,expected_note=S.choose(public,obs,native_normal,data,row['t']);expected_note['actual_t']=row['t']
    need(equal(n,expected_note) and row['chosen']==chosen,'EXACT_PUBLIC_CLEARANCE_CHOICE_NOTE')
    expected=set_delivery(system,row,raw,x,chosen)
    actual=row['actual_response'] if system=='RIAL' else dict(env_actions=list(row['actual_actions']),payloads=[v.tolist() for v in row['outbound_payloads']])
    need(equal(actual,sigs[chosen]) and equal(row['outbound_payloads'],expected['outbound_payloads']),'ONLY_ACTUAL_LEGAL_RESPONSE_DELIVERED')
    for k in ('receiver','sent','env_changed','full_changed'):need(equal(row[k],expected[k]),'DELIVERY_METADATA_'+k)
    return normal,sigs,actual,values

def validate_row(raw,row,rp):
    n=row[S.FIELD];t=row['t'];system=raw['task']['system']
    need(n['schema']==S.SCHEMA and n['parent']==S.PARENT and n['actual_t']==t,'ACTUAL_CLEARANCE_SCHEMA_PARENT_TIME')
    need(n['extra_F']==n['extra_B']==n['extra_random_draws']==n['queried_environment_transitions']==0 and n['unselected_G']=='NOT_MEASURED','NO_QUERY_FUTURE_OR_EVALUATOR_INPUT')
    if not row['trigger']:
        need(equal(n,dict(S.note_base(row.get('chosen'),'CLOSED_EXACT_PARENT'),actual_t=t)),'CLOSED_EXACT_PARENT')
        return P.validate_row(raw,row,rp)
    x=inputs(raw,row);base=set_delivery(system,row,raw,x,int(n['original_chosen']))
    counts=P.validate_row(raw,base,rp);validate_delivery(system,row,raw,x)
    counts.update(clearance_applied=int(n['applied']),clearance_choice_changes=int(n['changed']),
        clearance_member_updates=n['public_member_updates'],clearance_point_lookups=n['public_point_lookups'],clearance_steps=n['public_steps'])
    return counts
