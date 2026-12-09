import hashlib,json,statistics,time,importlib
from collections import Counter,defaultdict
from decimal import Decimal
from types import SimpleNamespace
import numpy as np
import context as C
import capture_consistency_candidate as S
from cold_live_logit_spread_margin_reflection import validate_endpoint,validate_cold,validate_delivery as parent_delivery
from navigation_arrival_readback import set_delivery,science
from anchor_evidence import inputs,equal,normal_signature,signature,ordered
from honest_relay_diagnostic import restore
from reflection import write_csv
from evaluation import evaluate
from research_continuity import after_evaluation
need=S.need
def key(r):return tuple(r['task'][k] for k in ('system','environment','model_id','q','episode_index','initial_id'))
P=SimpleNamespace(validate_delivery=parent_delivery)
BINDINGS={}
CAPTURE_BINDINGS={'triggers':'decisions','capture_choice_changes':'changes','capture_pair_checks':'pair_checks','capture_triple_checks':'triple_checks','capture_worlds':'compatible_worlds'}

def validate_delivery(system,row,raw,x):
    n=row[S.FIELD];old=n['original_chosen']
    need(type(old) is int and 0<=old<len(row['candidates']),'ACTUAL_PARENT_CHOICE_INDEX')
    base=set_delivery(system,row,raw,x,old)
    normal,sigs,parent_delivered,values=parent_delivery(system,base,raw,x)
    obs,native_normal,data=restore(system,raw,base)
    native=importlib.import_module('frozen_v12.native' if system=='OBS' else 'frozen_rial_v12.native')
    public=SimpleNamespace(alias=raw['task']['environment'],layout=native.Layout(**raw['layout']),agents=raw['agent_order'])
    chosen,expected_note=S.choose(public,obs,native_normal,data,row['t']);expected_note['actual_t']=row['t']
    need(equal(n,expected_note) and row['chosen']==chosen,'EXACT_PUBLIC_CAPTURE_CHOICE_NOTE')
    expected=set_delivery(system,row,raw,x,chosen)
    actual=row['actual_response'] if system=='RIAL' else dict(env_actions=list(row['actual_actions']),payloads=[v.tolist() for v in row['outbound_payloads']])
    need(equal(actual,sigs[chosen]) and equal(row['outbound_payloads'],expected['outbound_payloads']),'ONLY_ACTUAL_LEGAL_RESPONSE_DELIVERED')
    for k in ('receiver','sent','env_changed','full_changed'):need(equal(row[k],expected[k]),'DELIVERY_METADATA_'+k)
    return normal,sigs,actual,values

def validate_row(raw,row,rp):
    n=row[S.FIELD];t=row['t'];system=raw['task']['system'];cs=row['candidates'];counts=Counter()
    need(n['schema']==S.SCHEMA and n['parent']==S.PARENT and n['actual_t']==t,'ACTUAL_CAPTURE_SCHEMA_PARENT_TIME')
    need(n['extra_F']==n['extra_B']==n['extra_random_draws']==n['queried_environment_transitions']==0 and n['unselected_G']=='NOT_MEASURED','NO_QUERY_FUTURE_OR_EVALUATOR_INPUT')
    need(sum(c['iterations'] for c in cs)==(20 if row['trigger'] else 0),'ORIGINAL_TOTAL20')
    if not row['trigger']:
        need(equal(n,dict(S.note_base(row.get('chosen'),'CLOSED_EXACT_PARENT'),actual_t=t)),'CLOSED_EXACT_PARENT');return counts
    x=inputs(raw,row);validate_delivery(system,row,raw,x);req=row['request_coverage']['requests'];rows=row['request_coverage']['all_target_rows']
    need(equal(req,ordered(rows)[:2]),'EXACT_ORIGINAL_R31_REQUESTS')
    cold=not req;need(row['request_coverage']['fallback_native_W']==cold and len(cs)==max(1,len(req)),'ORIGINAL_COLD_AND_COUNT')
    for i,c in enumerate(cs):
        ri=raw['agent_order'].index(c['receiver']);validate_endpoint(c,x[ri],system,raw['layout']);need(c['seed']==rp['search'][t]['BASE' if i==0 else 'ALT'],'ORIGINAL_SEED')
        if cold:validate_cold(c,x[ri],system,t,raw['layout'],row['q'],rows,raw['agent_order'].index(row['selection']['native_receiver']))
        else:
            r=req[i];need((ri,c['target'],c['slot'])==tuple(r[k] for k in ('receiver_index','target','slot')) and c['iterations']==(20 if len(req)==1 else 10) and c['objective']=='TARGET_MARGIN','ORIGINAL_WARM_RECIPE')
    counts.update(triggers=1,capture_applied=int(n['applied']),capture_choice_changes=int(n['changed']),
        capture_pair_checks=n['pair_checks'],capture_triple_checks=n['triple_checks'],capture_worlds=n['compatible_worlds'])
    counts['cold' if cold else 'warm']+=1;counts['merged']+=int(row['merge'])
    if n['applied'] and 'reward' in row:
        lo,hi=n['calculation']['reward_ranges_twice'][int(n['changed'])]
        need(lo<=2*float(row['reward'])<=hi,'ACTUAL_CURRENT_NATIVE_REWARD_IN_PUBLIC_RANGE')
        counts['current_native_reward_in_public_range']+=1
    return counts
