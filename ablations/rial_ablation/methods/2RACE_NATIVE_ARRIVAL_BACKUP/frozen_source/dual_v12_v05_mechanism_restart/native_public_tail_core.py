import time
import numpy as np
import torch
import public_traffic_transition as T
from honest_relay import helpers

need=T.P.need
SCHEMA='REALIZED_MESSAGE_NATIVE_TAIL_NONNEGATIVE_AGE_DOMINANCE_V1'
HORIZON=3


def symbolic_difference(branches, original):
    need(len(branches)==2 and original in (0,1) and len(branches[0])==len(branches[1]),'TWO_EQUAL_MODEL_HORIZONS')
    alternate=1-original
    old,new=branches[original],branches[alternate]
    members=len(old[0]['active_after']) if old else 0
    a=[sum(int(n['active_after'][i])-int(o['active_after'][i]) for o,n in zip(old,new)) for i in range(members)]
    dc=sum(n['collisions']-o['collisions'] for o,n in zip(old,new))
    b=1000*dc+sum((h+2)*sum(int(y)-int(x) for x,y in zip(o['active_after'],n['active_after'])) for h,(o,n) in enumerate(zip(old,new)))
    dominance=bool(old and all(v>=0 for v in a) and b>0)
    return dict(original=original,alternate=alternate,chosen=alternate if dominance else original,
        changed=dominance,age_coefficients=a,constant_centireward_units=b,collision_difference=dc,
        lower_bound_centireward_units=b if all(v>=0 for v in a) else None,
        guarantee_scope='DECLARED_NO_ARRIVAL_NO_FURTHER_ATTACK_GREEDY_MODEL_ONLY',actual_G='NOT_MEASURED')


def predict(public,obs,responses,t,current_q=None):
    need(not any(hasattr(public,k) for k in ('env','root','snapshot','future','reward','private_state','G','task_id','baseline_table','required_wins')),'PUBLIC_TAIL_INPUT_PERMISSION')
    L=public.layout
    need(hasattr(L,'env_actions') and L.env_actions==2 and public.alias in T.P.CONFIG and len(responses)==2,'RIAL_TRAFFIC_TWO_REAL_RESPONSES')
    need(type(t) is int and 0<=t<L.horizon,'PUBLIC_TAIL_ACTUAL_TIME')
    physical=[np.asarray(obs[a],np.float32)[:L.physical] for a in public.agents]
    states,reason=T.P.decode(public.alias,physical)
    note=dict(schema=SCHEMA,applied=False,reason=reason,extra_F=0,horizon=min(HORIZON,L.horizon-t-1),branches=[],actual_t=t,
        queried_environment_transitions=0,virtual_inputs_delivered=False,real_future_G='NOT_MEASURED',
        assumptions=['Known current members only; no new arrivals','Greedy native future policy','No future attacks'])
    if states is None:return note
    first=[T.advance(public.alias,states,[int(c[a][0]) for a in public.agents]) for c in responses]
    if first[0]!=first[1]:return dict(note,reason='DIFFERENT_IMMEDIATE_PHYSICAL_EFFECT_EXACT_PARENT')
    H=helpers();payloads=[H.outbound(public,c) for c in responses]
    if np.array_equal(*payloads):return dict(note,reason='SAME_IMMEDIATE_PHYSICS_AND_PAYLOAD_EXACT_PARENT')
    if note['horizon']==0:return dict(note,reason='NO_REMAINING_MODEL_HORIZON_EXACT_PARENT')
    cache=[[] for _ in public.agents];count=0;branches=[];began=time.perf_counter()
    if current_q is not None:
        need(np.asarray(current_q).shape==(L.members,L.q_outputs) and np.asarray(current_q).dtype==np.float32,'CURRENT_PAID_Q_BINDING')
        cache=[[(np.asarray(obs[a],np.float32).copy(),np.asarray(current_q[i]).copy())] for i,a in enumerate(public.agents)]
    for initial,payload in zip(first,payloads):
        state=initial;branch=[]
        for h in range(1,note['horizon']+1):
            physical=T.observations(public.alias,state)
            internal={a:np.concatenate((physical[i],np.asarray(obs[a],np.float32)[L.physical:])) for i,a in enumerate(public.agents)}
            views=H.recompose(public,internal,payload);qs=[];hits=0
            for i,x in enumerate(views):
                q=next((v for old,v in cache[i] if np.array_equal(old,x)),None)
                if q is None:
                    with torch.no_grad():v=public.native.get_action_logits(x)
                    need(v.dtype==torch.float32 and v.shape==(L.q_outputs,) and bool(torch.isfinite(v).all()),'FINITE_NATIVE_TAIL_Q')
                    q=v.detach().cpu().numpy().copy();cache[i].append((x.copy(),q));count+=1
                    public.meter.add('native_public_tail_F')
                else:hits+=1
                qs.append(q)
            q=np.stack(qs);joints=np.argmax(q,axis=1).astype(int).tolist()
            actions={a:(j%L.env_actions,j//L.env_actions) for a,j in zip(public.agents,joints)}
            env=[int(actions[a][0]) for a in public.agents]
            after=T.advance(public.alias,state,env)
            branch.append(dict(h=h,states_before=state,inbound_payloads=payload.copy(),Q=q,joints=joints,
                collisions=T.P.conflicts(T.P.next_points(public.alias,state,env)),active_after=[s is not None for s in after],
                states_after=after,cache_hits=hits))
            state=after;payload=H.outbound(public,actions)
        branches.append(branch)
    need(count<=2*note['horizon']*L.members,'FINITE_TWO_BRANCH_NATIVE_F_BOUND')
    public.meter.add('native_public_tail_predictions',2)
    public.meter.add('native_public_tail_public_steps',2*note['horizon'])
    public.meter.add('native_public_tail_inclusive_seconds',time.perf_counter()-began)
    return dict(note,applied=True,reason='TWO_REALIZED_MESSAGE_BRANCHES',extra_F=count,branches=branches)
