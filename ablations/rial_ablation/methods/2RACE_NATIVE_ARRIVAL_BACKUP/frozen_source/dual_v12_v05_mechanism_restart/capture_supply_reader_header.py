import hashlib,json,statistics,time
from collections import Counter,defaultdict
from decimal import Decimal
import numpy as np
import torch
import context as C
import capture_consistency_supply as S
import capture_consistency_candidate as A
from anchor_evidence import inputs,equal,normal_signature
from cold_live_logit_spread_margin_reflection import validate_endpoint,validate_cold
from capture_consistency_readback import validate_delivery as parent_delivery
from reflection import write_csv
from evaluation import evaluate
from research_continuity import after_evaluation

need=S.need
BINDINGS={'triggers':'decisions','request_pair_changes':'changes','paid_gradient_copies':'paid_gradient_copies',
          'priority_requests':'priority_requests','unique_catch_flip_comparisons':'unique_catch_flip_comparisons',
          'pair_checks':'pair_checks','triple_checks':'triple_checks','compatible_worlds':'compatible_worlds'}

CAPTURE_BINDINGS={'triggers':'decisions','capture_choice_changes':'changes','capture_pair_checks':'pair_checks','capture_triple_checks':'triple_checks','capture_worlds':'compatible_worlds'}

def validate_delivery(system,row,raw,x):
    normal,sigs,delivered,values=parent_delivery(system,row,raw,x)
    need(equal(row['outbound_payloads'],delivered['payloads']),'ACTUAL_OUTBOUND_PAYLOAD_EQUALS_SELECTED_RESPONSE')
    return normal,sigs,delivered,values

def validate_row(raw,row,rp):
    system=raw['task']['system'];n=row[S.FIELD];cs=row['candidates'];t=row['t'];counts=Counter()
    active=raw['task']['environment']=='PP-O'
    need(n['schema']==S.SCHEMA and n['actual_t']==t and n['parent']==S.PARENT and n['capture_scope']==active,'ACTUAL_CAPTURE_PRIORITY_DISPATCH_TIME_PARENT')
    need(sum(c['iterations'] for c in cs)==(20 if row['trigger'] else 0),'ORIGINAL_PRIMARY20')
    need(n['extra_F']==n['extra_B']==n['extra_random_draws']==0 and n['continuation_G']=='NOT_MEASURED','NO_QUERY_RANDOM_OR_FUTURE_FEATURE')
    if not row['trigger']:
        need(equal(row[A.FIELD],dict(A.note_base(row.get('chosen'),'CLOSED_EXACT_PARENT'),actual_t=t)),'CLOSED_WHOLE_R65_NOTE')
        need(n['reason']=='CLOSED_EXACT_PARENT' and not n['changed'] and not n['selected_requests'] and n['paid_gradient_copies']==0,'CLOSED_EXACT_PARENT')
        normal=normal_signature(system,raw,row,inputs(raw,row))
        delivered=row['actual_response'] if system=='RIAL' else dict(env_actions=list(row['actual_actions']),payloads=[v.tolist() for v in row['outbound_payloads']])
        need(equal(delivered,normal) and equal(row['outbound_payloads'],normal['payloads']),'CLOSED_NORMAL_FULL_RESPONSE_AND_PAYLOAD')
        return counts
    x=inputs(raw,row);normal,_,_,_=validate_delivery(system,row,raw,x)
    cap=row[A.FIELD]
    counts.update(capture_choice_changes=int(cap['changed']),capture_pair_checks=cap['pair_checks'],
        capture_triple_checks=cap['triple_checks'],capture_worlds=cap['compatible_worlds'],capture_applied=int(cap['applied']))
    if cap['applied'] and 'reward' in row:
        lo,hi=cap['calculation']['reward_ranges_twice'][int(cap['changed'])]
        need(lo<=2*float(row['reward'])<=hi,'ACTUAL_NATIVE_CURRENT_REWARD_IN_PUBLIC_RANGE')
        counts['current_native_reward_in_public_range']+=1
    requests=row['request_coverage']['requests'];rows=row['request_coverage']['all_target_rows'];pool=S.ordered(rows)
    need(n['original_pool_size']==len(pool) and equal(n['original_requests'],pool[:2]),'ORIGINAL_ELIGIBLE_POOL_ORDER')
    if active:
        ranked,calc=S.core.prioritize(pool,[v[:27] for v in x],normal['env_actions']);expected=ranked[:2]
        reason='PUBLIC_CAPTURE_REQUEST_PRIORITY' if calc['priority_requests'] else 'NO_STRICT_PRIORITY_EXACT_PARENT'
    else:expected=pool[:2];calc=None;reason='NON_PP_O_EXACT_PARENT'
    need(equal(n['calculation'],calc) and n['reason']==reason and equal(expected,requests) and equal(n['selected_requests'],requests),'ACTUAL_PUBLIC_REQUEST_PRIORITY')
    changed=[S.identity(r) for r in pool[:2]]!=[S.identity(r) for r in requests];copies=len(pool) if active else 0
    need(changed==n['changed'] and not n['count_changed'] and len(requests)==min(2,len(pool)) and n['paid_gradient_copies']==copies,'ONLY_PRIORITY_NO_COUNT_CHANGE')
    need(not changed or active,'ONLY_PP_O_CHANGE')
    need(bool(pool)==bool(requests) and row['request_coverage']['fallback_native_W']==(not requests) and len(cs)==max(1,len(requests)),'ORIGINAL_COLD_BOUNDARY')
    need(len(n['direction_gradients'])==(len(requests) if active else 0),'ONLY_PAID_DIRECTION_RECORDS')
    counts.update(triggers=1,original_eligible_rows=len(pool),paid_gradient_copies=copies,
        request_pair_changes=int(changed),request_count_changes=0,merged=int(row['merge']),selected_second=int(row['chosen']==1))
    if calc is not None:
        for k in ('priority_requests','unique_catch_flip_comparisons','pair_checks','triple_checks','compatible_worlds'):counts[k]+=calc[k]
        priority={tuple(r['identity']) for r in calc['request_scores'] if r['strict_current_reward_priority']}
        counts['selected_priority_requests']+=sum(S.identity(r) in priority for r in requests)
    cold=not requests;counts['cold' if cold else 'warm']+=1
    for i,c in enumerate(cs):
        ri=raw['agent_order'].index(c['receiver']);validate_endpoint(c,x[ri],system,raw['layout'])
        need(c['seed']==rp['search'][t]['BASE' if i==0 else 'ALT'],'ORIGINAL_RANDOM_STREAM')
        if cold:
            validate_cold(c,x[ri],system,t,raw['layout'],row['q'],rows,raw['agent_order'].index(row['selection']['native_receiver']))
        else:
            r=requests[i]
            need((ri,c['target'],c['slot'])==S.identity(r) and c['objective']=='TARGET_MARGIN' and c['iterations']==(20 if len(cs)==1 else 10),'ORIGINAL_WARM_RECIPE')
            if active:
                g=torch.tensor(n['direction_gradients'][i]);norm=torch.linalg.vector_norm(g,ord=2)
                need(g.dtype==torch.float32 and torch.isfinite(g).all() and float(norm)==r['gradient_L2'],'PAID_DIRECTION_NORM')
                from custom_cleverhans.utils import clip_eta
                lo=raw['layout']['physical']+c['slot']*raw['layout']['message'];center=torch.tensor(x[ri][lo:lo+raw['layout']['message']])[None]
                need(np.array_equal((center+clip_eta((-g/norm)[None],2,1.))[0].numpy(),c['initial']),'ACTUAL_ORIGINAL_UNIT_INITIALIZER')
            hit=(c['actual_joint'] if system=='RIAL' else c['env_actions'][ri])==c['target']
            counts['requested_native_hit']+=int(hit)
            if active and S.identity(r) in priority:counts['priority_request_native_hit']+=int(hit)
    return counts

def key(r):return tuple(r['task'][k] for k in ('system','environment','model_id','q','episode_index','initial_id'))
