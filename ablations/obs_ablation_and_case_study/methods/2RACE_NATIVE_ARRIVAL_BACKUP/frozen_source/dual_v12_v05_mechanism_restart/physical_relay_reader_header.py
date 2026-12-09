import hashlib,json,statistics,time
from collections import Counter,defaultdict
from decimal import Decimal
from types import SimpleNamespace
import numpy as np
import torch
import context as C
import public_physical_relay_candidate as S
from anchor_evidence import inputs,equal,normal_signature,signature,ordered
from cold_live_logit_spread_margin_reflection import validate_endpoint,validate_cold,saved_choice
from cold_live_logit_spread_margin_reflection import validate_delivery as parent_delivery
from reflection import write_csv
from evaluation import evaluate
from research_continuity import after_evaluation
need=S.need
BINDINGS={'triggers':'decisions','selection_changes':'changes','extra_F':'F_calls','kinematic_predictions':'kinematic_predictions','pair_comparisons':'pair_comparisons'}

def validate_delivery(system,row,raw,x):
    if S.FIELD not in row:return parent_delivery(system,row,raw,x)
    cs=row['candidates'];normal=normal_signature(system,raw,row,x);sigs=[signature(system,raw,row,c,normal) for c in cs]
    values=[];candidate_q=[];L=SimpleNamespace(**raw['layout']);note=row[S.FIELD]
    for c in cs:
        ri=raw['agent_order'].index(c['receiver']);actual=int(c['actual_joint']) if system=='RIAL' else int(c['env_actions'][ri]);n=int(np.argmax(row['q'][ri]))
        values.append(float(row['q'][ri,n]-row['q'][ri,actual]));candidate_q.append(float(row['q'][ri,actual]))
    original,merged,two=saved_choice(cs,sigs,values)
    need(note['original_chosen']==original and row['merge']==merged and row['two_choice']==two and equal(row['candidate_regret'],values)
         and equal(row['candidate_q'],candidate_q) and row['strict_q_gain']==max(0.,max(values)-values[0]),'ORIGINAL_NORMAL_Q_MERGE_RETAINED_REFERENCE')
    alias=raw['task']['environment'];chosen=original;predictions=0;extra=0;reason='EXACT_PARENT_SCOPE'
    applicable=alias in S.P.CONFIG and not merged and two and len(cs)==2 and all(c['legal_message'] is not None for c in cs)
    if applicable:
        decoded,status=S.P.decode(alias,[v[:L.physical] for v in x]);need(note['decode_status']==status,'PUBLIC_DECODE_BINDING')
        if decoded is None:reason='AMBIGUOUS_PUBLIC_EXACT_PARENT';applicable=False
        else:
            current=[S.P.conflicts(S.P.next_points(alias,decoded,s['env_actions'])) for s in sigs];predictions=2
            need(note['current_collisions']==current,'ACTUAL_RESPONSE_PUBLIC_COLLISIONS')
            if current[0]!=current[1]:chosen=int(current[1]>current[0]);reason='STRICT_CURRENT_PHYSICAL_COLLISIONS'
            else:
                payloads=[np.asarray(s['payloads'],np.float32) for s in sigs]
                if equal(*payloads):reason='EQUAL_CURRENT_COLLISIONS_AND_PAYLOAD_EXACT_PARENT'
                else:
                    reason='FIXED_PUBLIC_PHYSICAL_RELAY_COLLISIONS';H=S.helpers();obs=dict(zip(raw['agent_order'],x));p=SimpleNamespace(layout=L,agents=raw['agent_order'])
                    views=[H.recompose(p,obs,m) for m in payloads]
                    need(equal(views,note['virtual_inputs']),'EXACT_FIXED_PHYSICAL_NATIVE_ROTATED_PAYLOAD')
                    cache=[[(xx,np.asarray(q,np.float32))] for xx,q in zip(x,row['q'])];joints=[]
                    need(len(note['virtual_Q'])==2,'TWO_REALIZED_RELAY_VIEWS')
                    K=L.q_outputs if system=='RIAL' else L.actions
                    for vv,qq in zip(views,note['virtual_Q']):
                        qq=np.asarray(qq);need(qq.dtype==np.float32 and qq.shape==(L.members,K) and np.isfinite(qq).all(),'NATIVE_SAVED_RELAY_Q')
                        for i,(xx,q) in enumerate(zip(vv,qq)):
                            hit=next((oldq for oldx,oldq in cache[i] if equal(oldx,xx)),None)
                            if hit is None:cache[i].append((xx,q));extra+=1
                            else:need(equal(q,hit),'CACHED_SAME_VIEW_SAME_Q')
                        joints.append(np.argmax(qq,axis=1).tolist())
                    need(joints==note['virtual_joints'] and extra<=2*L.members,'NATIVE_RELAY_ARGMAX_FINITE_FORWARD_BOUND')
                    actions=[[j%L.env_actions if system=='RIAL' else j for j in js] for js in joints]
                    scores=[S.P.conflicts(S.P.next_points(alias,decoded,a)) for a in actions];predictions=4
                    need(scores==note['relay_collisions'],'FIXED_PHYSICAL_RELAY_COLLISION_ALGEBRA')
                    chosen=0 if scores[0]>scores[1] else 1 if scores[1]>scores[0] else original
    need(note['reason']==reason and note['applied']==applicable and note['chosen']==row['chosen']==chosen
         and note['changed']==(chosen!=original) and note['extra_F']==extra and note['kinematic_predictions']==predictions,'ACTUAL_PHYSICAL_RELAY_BRANCH_CHOICE_COST')
    if reason!='FIXED_PUBLIC_PHYSICAL_RELAY_COLLISIONS':
        need(all(note[k] is None for k in ('virtual_inputs','virtual_Q','virtual_joints','relay_collisions')),'NO_UNDECLARED_RELAY')
    need(note['extra_B']==note['queried_environment_transitions']==0 and note['physical_held_fixed'] and not note['virtual_inputs_delivered'] and note['unselected_G']=='NOT_MEASURED','SURROGATE_NOT_TRUE_FUTURE_OR_DELIVERY')
    delivered=row['actual_response'] if system=='RIAL' else dict(env_actions=list(row['actual_actions']),payloads=[v.tolist() for v in row['outbound_payloads']])
    c=cs[chosen];ri=raw['agent_order'].index(c['receiver'])
    need(c['receiver']==row['receiver'] and equal(sigs[chosen],delivered)
         and row['sent']==int(c['legal_message'] is not None and c['norm']>0)
         and row['env_changed']==int(normal['env_actions'][ri]!=sigs[chosen]['env_actions'][ri])
         and row['full_changed']==int(not equal(normal,delivered)),'ONE_REAL_LEGAL_RESPONSE_DELIVERED')
    return normal,sigs,delivered,values

def validate_row(raw,row,rp):
    n=row[S.FIELD];cs=row['candidates'];t=row['t'];system=raw['task']['system'];counts=Counter();L=SimpleNamespace(**raw['layout'])
    need(n['schema']==S.SCHEMA and n['actual_t']==t and n['parent']==S.PARENT,'ACTUAL_TIME_PARENT_SCHEMA')
    need(sum(c['iterations'] for c in cs)==(20 if row['trigger'] else 0),'ORIGINAL_TOTAL20')
    if not row['trigger']:
        need(not n['changed'] and n['reason']=='CLOSED' and n['extra_F']==n['extra_B']==n['kinematic_predictions']==0,'CLOSED_EXACT_PARENT');return counts
    x=inputs(raw,row);validate_delivery(system,row,raw,x);req=row['request_coverage']['requests'];rows=row['request_coverage']['all_target_rows']
    need(equal(req,ordered(rows)[:2]),'EXACT_ORIGINAL_R31_REQUESTS')
    cold=not req;need(row['request_coverage']['fallback_native_W']==cold and len(cs)==max(1,len(req)),'ORIGINAL_COLD_AND_COUNT')
    for i,c in enumerate(cs):
        ri=raw['agent_order'].index(c['receiver']);validate_endpoint(c,x[ri],system,raw['layout']);need(c['seed']==rp['search'][t]['BASE' if i==0 else 'ALT'],'ORIGINAL_SEED')
        if cold:validate_cold(c,x[ri],system,t,raw['layout'],row['q'],rows,raw['agent_order'].index(row['selection']['native_receiver']))
        else:
            r=req[i];need((ri,c['target'],c['slot'])==tuple(r[k] for k in ('receiver_index','target','slot')) and c['iterations']==(20 if len(req)==1 else 10) and c['objective']=='TARGET_MARGIN','ORIGINAL_WARM_RECIPE')
    counts.update(triggers=1,selection_changes=int(n['changed']),extra_F=n['extra_F'],kinematic_predictions=n['kinematic_predictions'],pair_comparisons=n['kinematic_predictions']*L.members*(L.members-1)//2)
    counts['cold' if cold else 'warm']+=1;counts['merged']+=int(row['merge']);counts['selected_second']+=int(row['chosen']==1)
    counts['current_collision_changes']+=int(n['changed'] and n['reason']=='STRICT_CURRENT_PHYSICAL_COLLISIONS')
    counts['relay_collision_changes']+=int(n['changed'] and n['reason']=='FIXED_PUBLIC_PHYSICAL_RELAY_COLLISIONS')
    counts['relay_queries_steps']+=int(n['reason']=='FIXED_PUBLIC_PHYSICAL_RELAY_COLLISIONS')
    return counts

def key(r):return tuple(r['task'][k] for k in ('system','environment','model_id','q','episode_index','initial_id'))
