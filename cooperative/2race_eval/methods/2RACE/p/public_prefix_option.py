import copy
import numpy as np
import public_traffic_transition as T

SCHEMA='EXACT_PUBLIC_PREFIX_NATIVE_CONTINUATION_OPTION_V1'
need=T.P.need


def empty():return dict(last_t=-1,pending=None)


def expected_inputs(alias,branch):
    physical=T.observations(alias,branch['states_before'])
    payload=np.asarray(branch['inbound_payloads'],np.float32)
    need(payload.ndim==2 and len(payload)==len(physical),'PREFIX_PAYLOAD_MEMBERS')
    return [np.concatenate((p,payload[np.r_[i:len(payload),0:i]].reshape(-1))).astype(np.float32)
            for i,p in enumerate(physical)]


def transition(memory,alias,views,q,actual_joints,tail,t,gate,horizon):
    need(type(t) is int and 0<=t<horizon,'PREFIX_ACTUAL_ABSOLUTE_TIME')
    need(set(memory)=={'last_t','pending'} and memory['last_t']==t-1,'PREFIX_ADJACENT_PUBLIC_HISTORY')
    old=memory['pending'];pending=copy.deepcopy(old);used=False;choose=False
    reason='NO_PENDING_EXACT_PARENT';started=False;matched=False;root=None;h=None
    if pending is not None:
        need(alias in T.P.CONFIG and pending['alias']==alias,'PREFIX_MODEL_DOMAIN')
        root=pending['root_t'];h=t-root;branches=pending['branch']
        need(0<root+1<=t and 1<=h<=len(branches)<=3 and root+len(branches)<horizon,'FINITE_PENDING_PREFIX')
        pred=branches[h-1];need(pred['h']==h,'PREFIX_STEP_IDENTITY')
        xs=expected_inputs(alias,pred)
        matched=len(views)==len(xs) and all(np.array_equal(x,y) for x,y in zip(xs,views))
        if not matched:pending=None;reason='PUBLIC_INPUT_MISMATCH_TERMINATES'
        else:
            need(np.array_equal(np.asarray(q),np.asarray(pred['Q'])),'IDENTICAL_PUBLIC_INPUT_NATIVE_Q')
            normal=np.argmax(np.asarray(q),axis=1).astype(int).tolist()
            need(normal==pred['joints'],'PREFIX_NATIVE_GREEDY_LABELS')
            used=True;choose=actual_joints!=normal
            need(not choose or gate,'CLOSED_GATE_CANNOT_DEVIATE_FROM_NORMAL')
            reason='MATCHED_PREFIX_KNOWN_ZERO' if choose else 'MATCHED_PREFIX_PARENT_ALREADY_NORMAL'
            if h==len(branches):pending=None
    if not used and tail.get('changed',False):
        prediction=tail['prediction'];chosen=tail['chosen']
        need(alias in T.P.CONFIG and tail['applied'] and prediction['applied'] and tail['actual_t']==t,
             'ACTUAL_STRICT_PARENT_PLAN_START')
        branch=prediction['branches'][chosen]
        need(1<=len(branch)<=3 and t+len(branch)<horizon and gate,'FINITE_PLAN_START')
        pending=dict(alias=alias,root_t=t,branch=copy.deepcopy(branch));started=True
    after=dict(last_t=t,pending=pending)
    note=dict(schema=SCHEMA,actual_t=t,reason=reason,previous_root_t=root,model_h=h,
        matched=matched,used_pending=used,chosen_normal=choose,started=started,
        remaining_root_t=None if pending is None else pending['root_t'],
        extra_F=0,extra_B=0,extra_PGD=0,extra_random_draws=0,environment_queries=0,
        unselected_complete_G='NOT_MEASURED')
    return choose,after,note
