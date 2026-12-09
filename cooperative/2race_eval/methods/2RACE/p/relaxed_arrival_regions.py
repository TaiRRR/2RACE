import numpy as np
import public_navigation_belief as B
from public_navigation_arrival import next_goal_flags
from first_response_dominance_regions import valid

SCHEMA='FINITE_IDEAL_ARRIVAL_REWARD_COUPLING_V1'

def waiting_shape(distances, remaining):
    B.need(type(remaining) is int and remaining>0, 'POSITIVE_ORIGINAL_REMAINING_HORIZON')
    d=np.asarray(distances)
    B.need(d.shape[-1]==3 and np.issubdtype(d.dtype,np.integer) and np.all(d>=0),'NONNEGATIVE_INTEGER_DISTANCES')
    e=np.sort(np.minimum(d,remaining),axis=-1)
    return e[...,0]+2*e[...,1]+3*e[...,2]

def difference_bound(support, alternative, first, remaining):
    goals=valid(support,alternative);valid(support,first)
    B.need(type(remaining) is int and remaining>0,'POSITIVE_ORIGINAL_REMAINING_HORIZON')
    _,_,_,trans,distance=B.tables();lower=None;worlds=0;states=0
    for g in np.flatnonzero(goals):
        paired=[]
        for i in range(3):
            ps=np.flatnonzero(support.mask[g,i]);states+=len(ps)

            d=np.stack((distance[g,trans[g,int(alternative[i]),ps]],
                        distance[g,trans[g,int(first[i]),ps]]),axis=1)
            paired.append(np.unique(np.minimum(d,remaining),axis=0))
        shape=tuple(len(v) for v in paired);worlds+=int(np.prod(shape))
        alt=np.broadcast_arrays(paired[0][:,0,None,None],paired[1][None,:,0,None],paired[2][None,None,:,0])
        base=np.broadcast_arrays(paired[0][:,1,None,None],paired[1][None,:,1,None],paired[2][None,None,:,1])
        delta=waiting_shape(np.stack(alt,axis=-1),remaining)-waiting_shape(np.stack(base,axis=-1),remaining)
        v=int(delta.min());lower=v if lower is None else min(lower,v)
    B.need(lower is not None,'NONEMPTY_SAME_WORLD_SUPPORT')
    return lower,dict(paired_value_worlds=worlds,member_states=states)

def programs(support, physical, normal, first, outputs, remaining):
    valid(support,normal);valid(support,first)
    B.need(outputs in (5,20) and len(physical)==3,'ORIGINAL_NAV_CAPABILITY')
    _,_,_,trans,distance=B.tables();rows=[];worlds=0;states=0;retreat_checks=0
    first_goals=sum(next_goal_flags(physical,first))
    for i in range(3):
        gs,ps=np.nonzero(support.mask[:,i,:]);actions=[];evidence=[]
        for action in range(5):
            alternative=list(map(int,normal));alternative[i]=action
            actual=int(np.min(distance[gs,trans[gs,action,ps]]-distance[gs,ps]))
            bound,cost=difference_bound(support,alternative,first,remaining)
            worlds+=cost['paired_value_worlds'];states+=cost['member_states'];retreat_checks+=len(gs)
            goal_count=sum(next_goal_flags(physical,alternative));allowed=bound>0 and goal_count<=first_goals
            if allowed:actions.append(action)
            evidence.append(dict(action=action,min_actual_receiver_distance_change=actual,
                min_relaxed_waiting_shape_change_from_first=bound,alternative_goal_count=goal_count,allowed=allowed))
        universal=len(actions)==5
        if universal:actions=[r['action'] for r in evidence if r['allowed'] and r['min_actual_receiver_distance_change']>0]
        if actions:
            wanted=[j for j in range(outputs) if j%5 in actions]
            rows.append(dict(receiver_index=i,desired_env_actions=actions,desired_joints=wanted,
                reference_joints=[j for j in range(outputs) if j not in wanted],action_bounds=evidence,
                universal_group_parent_fallback=universal))
    return rows,dict(schema=SCHEMA,first_env_actions=list(map(int,first)),first_goal_count=first_goals,
        normal_env_actions=list(map(int,normal)),program_receivers=len(rows),remaining_horizon=remaining,
        support_comparisons=states+retreat_checks,paired_value_worlds=worlds,
        bound_unit='integer D_alt-D_first; positive means lower ideal reward, NOT actual G bound',
        absolute_receiver_retreat_required=False,universal_groups_parent_fallback=True,
        original_unexecuted_second_G='NOT_MEASURED',complete_G='NOT_MEASURED')
