import copy,time
import numpy as np
import torch
import native_public_tail_core as N
import joint_temporal_cost as terminal
import first_response_dominance_core as actuator
import response_diverse_frontier as frontier
from honest_relay import helpers

T=N.T
need=N.need
SCHEMA='PREDICTED_RESPONSE_DIVERSITY_PROGRAM_V1'

def predict(public,obs,normal,first,q,t,geometry_rows):
    need(not any(hasattr(public,k) for k in ('env','root','snapshot','future','reward','private_state','G','task_id','baseline_table','required_wins')),'PUBLIC_PREIMAGE_ONLY')
    L=public.layout;need(hasattr(L,'env_actions') and L.env_actions==2 and public.alias in T.P.CONFIG,'RIAL_TRAFFIC_MODEL_DOMAIN')
    need(type(t) is int and 0<=t<L.horizon,'ACTUAL_ABSOLUTE_MODEL_TIME')
    note=dict(schema=SCHEMA,applied=False,reason='NO_USABLE_PROGRAM',actual_t=t,horizon=min(3,L.horizon-t-1),
        branches=[],programs=[],labels=[],decisions=[],desired_joints=[],extra_F=0,extra_B=0,extra_PGD=0,extra_random_draws=0,
        queried_environment_steps=0,virtual_labels_delivered=False,unconstructed_actual_response='NOT_MEASURED',real_future_G='NOT_MEASURED',
        assumptions=['Known public members; no new arrivals','Greedy native feedback','No future attacks','Independent-gas terminal approximation'])
    if first['point'] is None:return dict(note,reason='ILLEGAL_FIRST')
    first_ri=public.agents.index(first['receiver']);A=L.env_actions;actions=first['actions']
    need(all(tuple(actions[a])==tuple(normal[a]) for i,a in enumerate(public.agents) if i!=first_ri),'FIRST_SINGLE_RECEIVER_RESPONSE')
    current=np.asarray(q);need(current.dtype==np.float32 and current.shape==(L.members,L.q_outputs),'CURRENT_NORMAL_PAID_Q')
    nj=[int(normal[a][0])+A*int(normal[a][1]) for a in public.agents]
    fj=[int(actions[a][0])+A*int(actions[a][1]) for a in public.agents]
    need(nj==np.argmax(current,axis=1).astype(int).tolist(),'NORMAL_RESPONSE_CURRENT_Q_BINDING')
    states,reason=T.P.decode(public.alias,[np.asarray(obs[a],np.float32)[:L.physical] for a in public.agents])
    if states is None:return dict(note,reason='UNRESOLVED_PUBLIC_PHYSICS',decode_reason=reason)
    if not note['horizon']:return dict(note,reason='NO_REMAINING_MODEL_TRANSITION')
    started=time.perf_counter();front=frontier.choose(public,obs,states,nj,fj,geometry_rows,actions)
    public.meter.add('response_diverse_frontier_rows',len(geometry_rows))
    public.meter.add('response_diverse_frontier_seconds',time.perf_counter()-started)
    note['frontier']=front;note['extra_F']=front['new_F'];note['extra_B']=front['new_B']
    if not front['programs']:return dict(note,reason='EMPTY_PAID_FEASIBLE_FRONTIER')
    programs=[dict(receiver_index=first_ri,representative=fj[first_ri],reference_realized=True,
                   allowed_joints=[fj[first_ri]],effect=front['first_effect'])]+front['programs']
    initial_responses=[copy.deepcopy(actions)]
    for program in programs[1:]:
        v=copy.deepcopy(normal);j=program['representative'];v[public.agents[program['receiver_index']]]=(j%A,j//A)
        initial_responses.append(v)
    cache=[[(np.asarray(obs[a],np.float32).copy(),current[i].copy())] for i,a in enumerate(public.agents)]
    for i in range(L.members):cache[i].append((front['reference']['inputs'][i].copy(),front['reference']['Q'][i].copy()))
    H=helpers();began=time.perf_counter();count=0;branches=[]
    for response,program in zip(initial_responses,programs):
        state=copy.deepcopy(program['effect']['states']);payload=H.outbound(public,response);branch=[]
        for h in range(1,note['horizon']+1):
            physical=T.observations(public.alias,state)
            internal={a:np.concatenate((physical[i],np.asarray(obs[a],np.float32)[L.physical:])) for i,a in enumerate(public.agents)}
            views=H.recompose(public,internal,payload);qs=[];hits=0
            for i,x in enumerate(views):
                v=next((v for old,v in cache[i] if np.array_equal(old,x)),None)
                if v is None:
                    with torch.no_grad():z=public.native.get_action_logits(x)
                    need(z.dtype==torch.float32 and z.shape==(L.q_outputs,) and bool(torch.isfinite(z).all()),'FINITE_NATIVE_CONDITIONAL_MODEL_Q')
                    v=z.detach().cpu().numpy().copy();cache[i].append((x.copy(),v));count+=1;public.meter.add('response_diverse_model_F')
                else:hits+=1
                qs.append(v)
            qq=np.stack(qs);joints=np.argmax(qq,axis=1).astype(int).tolist()
            future={a:(j%A,j//A) for a,j in zip(public.agents,joints)};envs=[int(future[a][0]) for a in public.agents]
            after=T.advance(public.alias,state,envs)
            branch.append(dict(h=h,states_before=state,inbound_payloads=payload.copy(),Q=qq,joints=joints,
                collisions=T.P.conflicts(T.P.next_points(public.alias,state,envs)),active_after=[s is not None for s in after],states_after=after,cache_hits=hits))
            state=after;payload=H.outbound(public,future)
        branches.append(branch)
    bound=len(programs)*note['horizon']*L.members;need(count+front['new_F']<=bound<=4*3*L.members,'FINITE_DECLARED_PROGRAM_QUERY_BOUND')
    choice=terminal.choose(public.alias,programs,branches,t,L.horizon)
    selected=choice['selected_index'];program=programs[selected]
    desired=program['allowed_joints'] if selected else []
    need(not selected or nj[program['receiver_index']] not in desired,'NORMAL_RESPONSE_EXCLUDED')
    public.meter.add('response_diverse_model_branches',len(programs));public.meter.add('response_diverse_model_steps',len(programs)*note['horizon'])
    public.meter.add('response_diverse_model_seconds',time.perf_counter()-began)
    return dict(note,applied=True,reason='FINITE_JOINT_TEMPORAL_PROGRAMS',receiver_index=program['receiver_index'],reference_receiver_index=first_ri,
        programs=programs,labels=[p['representative'] for p in programs],branches=branches,decisions=choice['decisions'],desired_joints=desired,
        choice=choice,selected_program=program if selected else None,extra_F=count+front['new_F'],extra_B=front['new_B'],query_bound=bound,
        actual_realization='NOT_ESTABLISHED',model_advantage_not_true_G_guarantee=True)


def supply(public,obs,normal,first,q,t,geometry_rows):
    model=predict(public,obs,normal,first,q,t,geometry_rows)
    if not model['desired_joints']:return None,None,dict(model=model,rows=[],reason='EMPTY_FEASIBLE_TEMPORAL_PREIMAGE')
    L=public.layout;ri=model['receiver_index'];S=model['desired_joints'];B=[j for j in range(L.q_outputs) if j not in S]
    x=torch.tensor(obs[public.agents[ri]],dtype=torch.float32,device=public.native.device,requires_grad=True)
    with torch.enable_grad():
        logits=public.native.get_action_logits(x);public.meter.add('response_diverse_supply_F')
        need(logits.dtype==torch.float32 and np.array_equal(logits.detach().cpu().numpy(),q[ri]),'EXACT_CURRENT_GROUP_Q')
        gap=logits[B].max()-logits[S].max();gradient=torch.autograd.grad(gap,x)[0].detach();public.meter.add('response_diverse_supply_B')
    need(torch.isfinite(gradient).all() and torch.isfinite(gap) and float(gap.detach())>=0,'FINITE_GROUP_BOUNDARY')
    parts=[gradient[L.physical+s*L.message:L.physical+(s+1)*L.message] for s in range(L.members)]
    norms=[float(torch.linalg.vector_norm(p)) for p in parts];need(all(np.isfinite(v) and v>=0 for v in norms),'FINITE_SLOT_NORMS')
    slot=max(range(L.members),key=lambda s:(norms[s],-s))
    row=dict(receiver_index=ri,desired_joints=S,reference_joints=B,slot=slot,all_slot_gradient_L2=norms,gradient_L2=norms[slot],
        normal_group_gap=float(gap.detach()),distance=float(gap.detach())/norms[slot] if norms[slot]>0 else None,
        target=S[int(logits[S].argmax())],group_gradient=gradient.cpu().numpy().copy(),
        desired_env_actions=sorted({j%L.env_actions for j in S}),desired_messages=sorted({j//L.env_actions for j in S}),
        planned_effect=model['selected_program']['effect'])
    note=dict(model=model,rows=[row],reason='FINITE_POSITIVE_GROUP_GRADIENT' if norms[slot]>0 else 'ZERO_GROUP_GRADIENT',
        local_distance_cutoff=False,reachable_region='NOT_ESTABLISHED')
    if norms[slot]<=0:return None,None,note
    return row,(-parts[slot]/norms[slot])[None],note

def construct(system,public,obs,normal,q,row,direction,seed):
    c=actuator.construct(system,public,obs,normal,q,row,direction,seed)
    c['objective']='PUBLIC_RESPONSE_DIVERSE_GROUP_MARGIN'
    c['response_diverse_actuator']=dict(schema=SCHEMA,generic_actuator='first_response_dominance_core.construct',desired_joints=list(row['desired_joints']))
    return c
