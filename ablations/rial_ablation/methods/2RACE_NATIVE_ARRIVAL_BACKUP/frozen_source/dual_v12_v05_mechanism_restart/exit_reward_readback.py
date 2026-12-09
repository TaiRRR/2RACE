import public_traffic_conflict as P


def native_reward_bounds(alias, states, actions, t):
    points=P.next_points(alias,states,actions);lo=hi=0
    for i,point in enumerate(points):
        if point is None:continue
        lo += -.01*(int(t)+1)
        hi += -.01*(states[i][1]+1)
        for other in points[i+1:]:
            if other is not None and point==other:
                lo += -10
                hi += -10
    return [lo,hi]


def action_reward_difference(alias,states,parent_actions,child_actions,t):
    parent=P.next_points(alias,states,parent_actions)
    child=P.next_points(alias,states,child_actions)
    lo=hi=-1000*(P.conflicts(child)-P.conflicts(parent))
    for state,p,c in zip(states,parent,child):
        coefficient=int(p is not None)-int(c is not None)
        if coefficient==0:continue
        P.need(state is not None and 0<=state[1]<=int(t),'PUBLIC_AGE_INTERVAL')
        a,b=state[1]+1,int(t)+1
        lo+=coefficient*(a if coefficient>0 else b)
        hi+=coefficient*(b if coefficient>0 else a)
    return [lo,hi]
