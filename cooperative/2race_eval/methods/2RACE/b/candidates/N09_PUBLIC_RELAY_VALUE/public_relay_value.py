import importlib
import numpy as np
import torch

def outbound(public,actions):
    L=public.layout
    if hasattr(L,'env_actions'):
        from frozen_rial_v12.native import payload
        values=[payload(actions[a],L) for a in public.agents]
    else:values=[np.asarray(actions[a][1],np.float32) for a in public.agents]
    arr=np.stack(values)
    if arr.dtype!=np.float32 or arr.shape!=(L.members,L.message) or not np.isfinite(arr).all():
        raise ValueError('RELAY_NATIVE_PAYLOAD_SHAPE_DTYPE_FINITE')
    return arr

def recompose(public,obs,messages):
    L=public.layout
    if messages.dtype!=np.float32 or messages.shape!=(L.members,L.message):
        raise ValueError('RELAY_MESSAGE_SHAPE')
    inputs=[]
    for i,a in enumerate(public.agents):
        old=np.asarray(obs[a],np.float32)
        if old.shape!=(L.width,) or not np.isfinite(old).all():raise ValueError('RELAY_NORMAL_INPUT')
        view=np.concatenate((old[:L.physical],messages[np.r_[i:L.members,0:i]].reshape(-1)))
        if view.shape!=old.shape or not np.array_equal(view[:L.physical],old[:L.physical]):
            raise ValueError('RELAY_PHYSICAL_COPY')
        inputs.append(view)
    return inputs

def greedy_value(public,obs,messages):
    inputs=recompose(public,obs,messages);values=[];greedy=[]
    outputs=public.layout.q_outputs if hasattr(public.layout,'env_actions') else public.layout.actions
    with torch.no_grad():
        for x in inputs:
            q=public.native.get_action_logits(x)
            public.meter.add('relay_scoring_F_calls')
            if q.dtype!=torch.float32 or q.shape!=(outputs,) or not torch.isfinite(q).all():
                raise ValueError('RELAY_NATIVE_Q_IDENTITY')
            j=int(torch.argmax(q));greedy.append(j);values.append(float(q[j]))

    return float(np.mean(np.asarray(values,np.float64))),values,greedy

def choose(public,obs,normal,cs,original_chosen):
    if any(hasattr(public,k) for k in ('env','snapshot','future','reward','private_state')):
        raise ValueError('RELAY_PUBLIC_PERMISSION')
    record=dict(rule='CURRENT_PHYSICAL_NATIVE_OUTBOUND_GREEDY_Q',original_chosen=original_chosen,
        chosen=original_chosen,physical_held_fixed=True,env_transition_queried=False,
        scores=None,member_max_Q=None,virtual_greedy_joint_or_action=None,
        not_conditional_return=True,tie='original complete-normal-Q regret')
    if len(cs)!=2 or any(c['point'] is None for c in cs):
        return original_chosen,dict(record,applied=False,reason='NOT_TWO_LEGAL_FINALS',extra_F=0)
    native=importlib.import_module('frozen_rial_v12.native' if hasattr(public.layout,'env_actions') else 'frozen_v12.native')
    for c in cs:
        base=np.asarray(obs[c['receiver']],np.float32)
        norm,_,_=native.check(base,c['point'],public.layout,c['slot'])
        if norm>1. or norm!=c['norm']:raise ValueError('RELAY_ORIGINAL_WITNESS_IDENTITY')
    messages=[outbound(public,c['actions']) for c in cs]
    if np.array_equal(messages[0],messages[1]):
        return original_chosen,dict(record,applied=False,reason='IDENTICAL_NATIVE_PAYLOADS',extra_F=0)
    scored=[greedy_value(public,obs,p) for p in messages]
    scores=[x[0] for x in scored]
    selected=0 if scores[0]<scores[1] else 1 if scores[1]<scores[0] else original_chosen
    return selected,dict(record,applied=True,reason='DISTINCT_NATIVE_PAYLOADS',chosen=selected,
        scores=scores,member_max_Q=[x[1] for x in scored],
        virtual_greedy_joint_or_action=[x[2] for x in scored],extra_F=2*public.layout.members)

def select_existing_pair(public,obs,normal,d):
    from frozen_rial_v12.runtime import equal
    original=int(d['chosen']);cs=d['candidates']
    if d['merge']:
        d['relay_selection']=dict(applied=False,reason='ORIGINAL_FULL_SIGNATURE_MERGE',chosen=original,original_chosen=original,extra_F=0)
        return cs[original]['actions'],d
    selected,record=choose(public,obs,normal,cs,original)
    c=cs[selected];receiver=c['receiver']
    d.update(chosen=selected,receiver=receiver,normal_receiver_input=obs[receiver],
        sent=int(c['point'] is not None and c['norm']>0),
        env_changed=int(normal[receiver][0]!=c['actions'][receiver][0]),
        full_changed=int(not equal(d['normal_signature'],c['signature']['response'])),
        strict_q_gain=max(0.,float(d['candidate_regret'][selected]-d['candidate_regret'][0])),
        relay_selection=record)
    return c['actions'],d
