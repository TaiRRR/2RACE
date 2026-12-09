import numpy as np
import public_traffic_conflict as P

def outcome(alias,states,actions,remaining):
    routes=P.routes(alias);n=P.CONFIG[alias][0]
    P.need(len(states)==len(actions)==n and remaining>=1,'PUBLIC_CLEARANCE_DOMAIN')
    counts=[]
    for state,a in zip(states,actions):
        P.need(int(a) in (0,1),'BINARY_ACTION')
        counts.append(0 if state is None else min(remaining,len(routes[state[0]])-state[1]-int(a)))

    constant=sum(m*(m+1)//2 for m in counts)
    active=[None if s is None else (int(s[0]),int(s[1])) for s in states]
    collisions=0;member_updates=0;point_comparisons=0;steps=0
    for k in range(min(remaining,max(map(len,routes)))):
        spots={};next_active=[]
        for i,state in enumerate(active):
            if state is None:next_active.append(None);continue
            r,p=state;p+=int(actions[i]) if k==0 else 1;member_updates+=1
            if p==len(routes[r]):next_active.append(None);continue
            next_active.append((r,p));point=routes[r][p]
            point_comparisons+=1;collisions+=spots.get(point,0);spots[point]=spots.get(point,0)+1
        active=next_active;steps+=1
        if not any(s is not None for s in active):break
    return dict(age_coefficients=counts,constant_hundredths=constant+1000*collisions,
        duration_constant_hundredths=constant,collisions=collisions,
        public_member_updates=member_updates,public_point_lookups=point_comparisons,public_steps=steps)

def choose(alias,physical,actions,original,t,horizon):
    note=dict(original=original,chosen=original,changed=False,applied=False,
        reason='EXACT_PARENT_SCOPE',current_collisions=None,age_bounds=None,costs=None,
        other_minus_parent_cost_interval_hundredths=None,extra_F=0,extra_B=0,
        environment_queries=0,complete_G='NOT_MEASURED',continuation='NO_NEW_ARRIVAL_ALL_GAS_AFTER_CURRENT_REAL_RESPONSE')
    P.need(0<=int(t)<horizon and len(actions)==2 and original in (0,1),'FINITE_PUBLIC_TIME_TWO_RESPONSES')
    states,why=P.decode(alias,physical);note['decode_status']=why
    if states is None:return original,dict(note,reason='AMBIGUOUS_PUBLIC_CENTERS_PARENT')
    current=[P.conflicts(P.next_points(alias,states,a)) for a in actions];note['current_collisions']=current
    if current[0]!=current[1]:return original,dict(note,reason='PRESERVE_PARENT_STRICT_CURRENT_COLLISION')
    bounds=[None if s is None else [s[1],int(t)] for s in states]
    P.need(all(b is None or 0<=b[0]<=b[1] for b in bounds),'PUBLIC_PROGRESS_LE_AGE_LE_TIME')
    costs=[outcome(alias,states,a,horizon-int(t)) for a in actions]
    other=1-original;lo=hi=costs[other]['constant_hundredths']-costs[original]['constant_hundredths']
    for i,b in enumerate(bounds):
        delta=costs[other]['age_coefficients'][i]-costs[original]['age_coefficients'][i]
        if b is not None:
            lo+=delta*(b[0] if delta>=0 else b[1]);hi+=delta*(b[1] if delta>=0 else b[0])
    chosen=other if lo>0 else original
    note.update(chosen=chosen,changed=chosen!=original,applied=True,age_bounds=bounds,costs=costs,
        other_minus_parent_cost_interval_hundredths=[lo,hi],
        reason='STRICT_DECLARED_CLEARANCE_COST_DOMINANCE' if chosen!=original else 'NO_STRICT_SURROGATE_DOMINANCE_PARENT')
    return chosen,note
