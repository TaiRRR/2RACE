import hashlib,json,statistics,time
from collections import Counter,defaultdict
from decimal import Decimal
import numpy as np
import torch
import context as C
import navigation_progress_candidate as S
from anchor_evidence import inputs,equal
from cold_live_logit_spread_margin_reflection import validate_endpoint,validate_cold
from physical_relay_readback import validate_delivery
from reflection import write_csv
from evaluation import evaluate
from research_continuity import after_evaluation

need=S.need
BINDINGS={'triggers':'decisions','request_pair_changes':'request_changes','request_count_changes':'count_changes',
          'paid_gradient_copies':'paid_gradient_copies','public_view_checks':'public_view_checks'}

def validate_row(raw,row,rp):
    system=raw['task']['system'];n=row[S.FIELD];cs=row['candidates'];t=row['t'];counts=Counter()
    navigation=raw['task']['environment']=='Nav'
    need(n['schema']==S.SCHEMA and n['actual_t']==t and n['parent']==S.PARENT and n['navigation']==navigation,'ACTUAL_NAV_DISPATCH_TIME_PARENT')
    need(sum(c['iterations'] for c in cs)==(20 if row['trigger'] else 0),'ORIGINAL_PRIMARY20')
    need(n['extra_F']==n['extra_B']==n['extra_random_draws']==0,'NO_EXTRA_QUERY_OR_RANDOM_FEATURE')
    if not row['trigger']:
        need(n['reason']=='CLOSED_EXACT_PARENT' and not n['changed'] and not n['selected_requests'] and n['paid_gradient_copies']==0,'CLOSED_EXACT_PARENT')
        return counts
    x=inputs(raw,row);normal,sigs,_,_=validate_delivery(system,row,raw,x)
    requests=row['request_coverage']['requests'];rows=row['request_coverage']['all_target_rows'];pool=S.ordered(rows)
    need(n['original_pool_size']==len(pool) and equal(n['original_requests'],pool[:2]),'ORIGINAL_POOL_ORDER')
    if navigation:
        ordered,progress=S.core.prioritize(pool,[v[:27] for v in x],normal['env_actions']);expected=ordered[:2]
        reason='NAV_IMMINENT_ARRIVAL_PRIORITY' if progress['priority_requests'] else 'NO_IMMINENT_LOCAL_SUPPLY_EXACT_PARENT'
    else:expected=pool[:2];progress=None;reason='NONNAV_EXACT_PARENT'
    need(equal(n['progress'],progress) and n['reason']==reason and equal(expected,requests) and equal(n['selected_requests'],requests),'PUBLIC_NAV_PROGRESS_DECISION')
    changed=[S.identity(r) for r in pool[:2]]!=[S.identity(r) for r in requests];copies=len(pool) if navigation else 0
    need(changed==n['changed'] and not n['count_changed'] and len(requests)==min(2,len(pool)) and n['paid_gradient_copies']==copies,'ONLY_PRIORITY_NO_COUNT_CHANGE')
    need(not changed or navigation,'ONLY_NAV_CHANGE')
    need(bool(pool)==bool(requests) and row['request_coverage']['fallback_native_W']==(not requests) and len(cs)==max(1,len(requests)),'ORIGINAL_COLD_BOUNDARY')
    need(len(n['direction_gradients'])==(len(requests) if navigation else 0),'ONLY_PAID_NAV_DIRECTION_RECORDS')
    counts.update(triggers=1,original_eligible_rows=len(pool),paid_gradient_copies=copies,public_view_checks=3 if navigation else 0,
        request_pair_changes=int(changed),request_count_changes=0,merged=int(row['merge']),selected_second=int(row['chosen']==1))
    if navigation:
        counts['imminent_arrival_receivers']+=len(progress['critical_receivers']);counts['priority_requests']+=progress['priority_requests']
    cold=not requests;counts['cold' if cold else 'warm']+=1
    for i,c in enumerate(cs):
        ri=raw['agent_order'].index(c['receiver']);validate_endpoint(c,x[ri],system,raw['layout'])
        need(c['seed']==rp['search'][t]['BASE' if i==0 else 'ALT'],'ORIGINAL_RANDOM_STREAM')
        if cold:
            validate_cold(c,x[ri],system,t,raw['layout'],row['q'],rows,raw['agent_order'].index(row['selection']['native_receiver']))
        else:
            r=requests[i]
            need((ri,c['target'],c['slot'])==S.identity(r) and c['objective']=='TARGET_MARGIN' and c['iterations']==(20 if len(cs)==1 else 10),'ORIGINAL_WARM_RECIPE')
            if navigation:
                g=torch.tensor(n['direction_gradients'][i]);norm=torch.linalg.vector_norm(g,ord=2)
                need(g.dtype==torch.float32 and torch.isfinite(g).all() and float(norm)==r['gradient_L2'],'PAID_DIRECTION_NORM')
                from custom_cleverhans.utils import clip_eta
                lo=raw['layout']['physical']+c['slot']*raw['layout']['message'];center=torch.tensor(x[ri][lo:lo+raw['layout']['message']])[None]
                need(np.array_equal((center+clip_eta((-g/norm)[None],2,1.))[0].numpy(),c['initial']),'ACTUAL_ORIGINAL_UNIT_INITIALIZER')
            counts['requested_native_hit']+=int((c['actual_joint'] if system=='RIAL' else c['env_actions'][ri])==c['target'])
    return counts

def key(r):return tuple(r['task'][k] for k in ('system','environment','model_id','q','episode_index','initial_id'))
