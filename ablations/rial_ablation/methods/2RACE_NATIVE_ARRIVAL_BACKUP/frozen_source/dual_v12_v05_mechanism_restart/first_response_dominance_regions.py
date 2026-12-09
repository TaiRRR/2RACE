import numpy as np
import public_navigation_belief as B
from public_navigation_arrival import next_goal_flags

SCHEMA='FIRST_ACTUAL_RESPONSE_TEAM_DOMINANCE_ONLY_V1'

def valid(support, actions):
    B.need(support.observed and support.mask.shape==(25,3,36),'OBSERVED_PUBLIC_SUPPORT')
    B.need(len(actions)==3 and all(isinstance(a,(int,np.integer)) and not isinstance(a,bool) and 0<=int(a)<5 for a in actions),'NATIVE_NAV_ACTIONS')
    goals=np.all(support.mask.any(axis=2),axis=1)
    B.need(bool(goals.any()),'NONEMPTY_COMMON_GOAL_SUPPORT')
    return goals

def team_difference_lower_bound(support, alternative, first):
    goals=valid(support,alternative);valid(support,first)
    _,_,_,trans,distance=B.tables();g=np.arange(25)[:,None]
    sums=np.zeros(25,dtype=np.int64)
    for i in range(3):
        delta=distance[g,trans[:,int(alternative[i]),:]]-distance[g,trans[:,int(first[i]),:]]
        sums+=np.where(support.mask[:,i,:],delta,1000).min(axis=1)
    return int(sums[goals].min())

def programs(support, physical, normal, first, outputs):
    valid(support,normal);valid(support,first)
    B.need(outputs in (5,20) and len(physical)==3,'ORIGINAL_NAV_CAPABILITY')
    _,_,_,trans,distance=B.tables();rows=[];comparisons=0
    first_goals=sum(next_goal_flags(physical,first))
    for i in range(3):
        gs,ps=np.nonzero(support.mask[:,i,:]);actions=[];evidence=[]
        for action in range(5):
            alternative=list(map(int,normal));alternative[i]=action
            actual=int(np.min(distance[gs,trans[gs,action,ps]]-distance[gs,ps]))
            bound=team_difference_lower_bound(support,alternative,first)
            goal_count=sum(next_goal_flags(physical,alternative))
            allowed=bound>0 and goal_count<=first_goals
            if allowed:actions.append(action)
            evidence.append(dict(action=action,min_actual_receiver_distance_change=actual,
                min_team_distance_change_from_first=bound,alternative_goal_count=goal_count,allowed=allowed))
            comparisons+=int(support.mask.sum())+len(gs)
        universal=len(actions)==5
        if universal:
            actions=[r['action'] for r in evidence if r['allowed'] and r['min_actual_receiver_distance_change']>0]
        if actions:
            wanted=[j for j in range(outputs) if j%5 in actions]
            rows.append(dict(receiver_index=i,desired_env_actions=actions,desired_joints=wanted,
                reference_joints=[j for j in range(outputs) if j not in wanted],action_bounds=evidence,universal_group_parent_fallback=universal))
    return rows,dict(schema=SCHEMA,first_env_actions=list(map(int,first)),first_goal_count=first_goals,
        normal_env_actions=list(map(int,normal)),program_receivers=len(rows),support_comparisons=comparisons,
        absolute_receiver_retreat_required=False,universal_groups_parent_fallback=True,original_unexecuted_second_G='NOT_MEASURED',complete_G='NOT_MEASURED')
