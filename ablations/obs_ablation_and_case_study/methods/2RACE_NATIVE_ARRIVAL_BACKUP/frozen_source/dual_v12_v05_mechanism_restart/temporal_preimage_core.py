import copy,time
import numpy as np
import torch
import native_public_tail_core as N
import native_tail_terminal_work as terminal
import first_response_dominance_core as actuator
from honest_relay import helpers

T=N.T
need=N.need
SCHEMA='FIRST_REAL_RESPONSE_CONDITIONAL_TEMPORAL_MESSAGE_PREIMAGE_V1'

def predict(public,obs,normal,first,q,t):
    need(not any(hasattr(public,k) for k in ('env','root','snapshot','future','reward','private_state','G','task_id','baseline_table','required_wins')),'PUBLIC_PREIMAGE_ONLY')
    L=public.layout;need(hasattr(L,'env_actions') and L.env_actions==2 and public.alias in T.P.CONFIG,'RIAL_TRAFFIC_MODEL_DOMAIN')
    need(type(t) is int and 0<=t<L.horizon,'ACTUAL_ABSOLUTE_MODEL_TIME')
    note=dict(schema=SCHEMA,applied=False,reason='NO_USABLE_PROGRAM',actual_t=t,horizon=min(3,L.horizon-t-1),
        branches=[],labels=[],decisions=[],desired_joints=[],extra_F=0,extra_B=0,extra_PGD=0,extra_random_draws=0,
        queried_environment_steps=0,virtual_labels_delivered=False,unconstructed_actual_response='NOT_MEASURED',real_future_G='NOT_MEASURED',
        assumptions=['Known public members; no new arrivals','Greedy native feedback','No future attacks','Independent-gas terminal approximation'])
    if first['point'] is None:return dict(note,reason='ILLEGAL_FIRST')
    ri=public.agents.index(first['receiver']);actions=first['actions'];A=L.env_actions
    need(all(tuple(actions[a])==tuple(normal[a]) for i,a in enumerate(public.agents) if i!=ri),'FIRST_SINGLE_RECEIVER_RESPONSE')
    current=np.asarray(q);need(current.dtype==np.float32 and current.shape==(L.members,L.q_outputs),'CURRENT_NORMAL_PAID_Q')
    need([int(normal[a][0])+A*int(normal[a][1]) for a in public.agents]==np.argmax(current,axis=1).astype(int).tolist(),'NORMAL_RESPONSE_CURRENT_Q_BINDING')
    M=L.q_outputs//A;need(M==2**L.message and M<=4,'ORIGINAL_MESSAGE_ALPHABET_BOUND')
    physical=[np.asarray(obs[a],np.float32)[:L.physical] for a in public.agents]
    states,reason=T.P.decode(public.alias,physical)
    if states is None:return dict(note,reason='UNRESOLVED_PUBLIC_PHYSICS',decode_reason=reason)
    if not note['horizon']:return dict(note,reason='NO_REMAINING_PREFIX')
    env=int(actions[first['receiver']][0]);fm=int(actions[first['receiver']][1]);nm=int(normal[first['receiver']][1])
    normal_joint=int(normal[first['receiver']][0])+A*nm
    labels=[env+A*fm]+[env+A*m for m in range(M) if m!=fm and env+A*m!=normal_joint]
    if len(labels)==1:return dict(note,reason='NO_NONNORMAL_ALTERNATIVE')
    cache=[[(np.asarray(obs[a],np.float32).copy(),current[i].copy())] for i,a in enumerate(public.agents)]
    H=helpers();began=time.perf_counter();count=0;branches=[]
    first_env=[int(actions[a][0]) for a in public.agents]
    after_current=T.advance(public.alias,states,first_env)
    for label in labels:
        initial=copy.deepcopy(normal);initial[first['receiver']]=(env,label//A)
        state=copy.deepcopy(after_current);payload=H.outbound(public,initial);branch=[]
        for h in range(1,note['horizon']+1):
            ph=T.observations(public.alias,state)
            internal={a:np.concatenate((ph[i],np.asarray(obs[a],np.float32)[L.physical:])) for i,a in enumerate(public.agents)}
            views=H.recompose(public,internal,payload);qs=[];hits=0
            for i,x in enumerate(views):
                v=next((v for old,v in cache[i] if np.array_equal(old,x)),None)
                if v is None:
                    with torch.no_grad():z=public.native.get_action_logits(x)
                    need(z.dtype==torch.float32 and z.shape==(L.q_outputs,) and bool(torch.isfinite(z).all()),'FINITE_NATIVE_CONDITIONAL_MODEL_Q')
                    v=z.detach().cpu().numpy().copy();cache[i].append((x.copy(),v));count+=1
                    public.meter.add('temporal_preimage_model_F')
                else:hits+=1
                qs.append(v)
            qq=np.stack(qs);joints=np.argmax(qq,axis=1).astype(int).tolist()
            future={a:(j%A,j//A) for a,j in zip(public.agents,joints)};envs=[int(future[a][0]) for a in public.agents]
            after=T.advance(public.alias,state,envs)
            branch.append(dict(h=h,states_before=state,inbound_payloads=payload.copy(),Q=qq,joints=joints,
                collisions=T.P.conflicts(T.P.next_points(public.alias,state,envs)),active_after=[s is not None for s in after],states_after=after,cache_hits=hits))
            state=after;payload=H.outbound(public,future)
        branches.append(branch)
    bound=len(labels)*note['horizon']*L.members
    need(count<=bound<=4*3*L.members,'FINITE_DECLARED_CLASS_QUERY_BOUND')
    desired=[];decisions=[]
    for i,label in enumerate(labels[1:],1):
        model=dict(applied=True,horizon=note['horizon'],actual_t=t,branches=[branches[0],branches[i]])
        decision=terminal.choose(public.alias,model,0,L.horizon)
        if decision['changed']:desired.append(label)
        decisions.append(dict(label=label,branch_index=i,**decision))
    need(int(np.argmax(current[ri])) not in desired,'NORMAL_CLASS_EXCLUDED_FROM_TARGET')
    public.meter.add('temporal_preimage_model_branches',len(labels))
    public.meter.add('temporal_preimage_model_steps',len(labels)*note['horizon'])
    public.meter.add('temporal_preimage_model_seconds',time.perf_counter()-began)
    return dict(note,applied=True,reason='FINITE_CONDITIONAL_PREIMAGE',receiver_index=ri,first_message=fm,normal_message=nm,
        labels=labels,branches=branches,decisions=decisions,desired_joints=desired,extra_F=count,query_bound=bound,first_env=first_env,
        actual_realization='NOT_ESTABLISHED',model_advantage_not_true_G_guarantee=True)

def supply(public,obs,normal,first,q,t):
    model=predict(public,obs,normal,first,q,t)
    if not model['desired_joints']:return None,None,dict(model=model,rows=[],reason='EMPTY_CONDITIONAL_PREIMAGE')
    L=public.layout;ri=model['receiver_index'];S=model['desired_joints'];B=[j for j in range(L.q_outputs) if j not in S]
    x=torch.tensor(obs[public.agents[ri]],dtype=torch.float32,device=public.native.device,requires_grad=True)
    with torch.enable_grad():
        logits=public.native.get_action_logits(x);public.meter.add('temporal_preimage_supply_F')
        need(logits.dtype==torch.float32 and np.array_equal(logits.detach().cpu().numpy(),q[ri]),'EXACT_CURRENT_GROUP_Q')
        gap=logits[B].max()-logits[S].max();gradient=torch.autograd.grad(gap,x)[0].detach();public.meter.add('temporal_preimage_supply_B')
    need(torch.isfinite(gradient).all() and torch.isfinite(gap) and float(gap.detach())>=0,'FINITE_GROUP_BOUNDARY')
    parts=[gradient[L.physical+s*L.message:L.physical+(s+1)*L.message] for s in range(L.members)]
    norms=[float(torch.linalg.vector_norm(p)) for p in parts];need(all(np.isfinite(v) and v>=0 for v in norms),'FINITE_SLOT_NORMS')
    slot=max(range(L.members),key=lambda s:(norms[s],-s))
    row=dict(receiver_index=ri,desired_joints=S,reference_joints=B,slot=slot,all_slot_gradient_L2=norms,gradient_L2=norms[slot],
        normal_group_gap=float(gap.detach()),distance=float(gap.detach())/norms[slot] if norms[slot]>0 else None,
        target=S[int(logits[S].argmax())],group_gradient=gradient.cpu().numpy().copy(),
        desired_env_actions=[int(first['actions'][public.agents[ri]][0])],desired_messages=[j//L.env_actions for j in S])
    note=dict(model=model,rows=[row],reason='FINITE_POSITIVE_GROUP_GRADIENT' if norms[slot]>0 else 'ZERO_GROUP_GRADIENT',
        local_distance_cutoff=False,reachable_region='NOT_ESTABLISHED')
    if norms[slot]<=0:return None,None,note
    return row,(-parts[slot]/norms[slot])[None],note

def construct(system,public,obs,normal,q,row,direction,seed):

    c=actuator.construct(system,public,obs,normal,q,row,direction,seed)
    c['objective']='PUBLIC_TEMPORAL_PREIMAGE_GROUP_MARGIN'
    c['temporal_preimage_actuator']=dict(schema=SCHEMA,generic_actuator='first_response_dominance_core.construct',desired_joints=list(row['desired_joints']))
    return c
