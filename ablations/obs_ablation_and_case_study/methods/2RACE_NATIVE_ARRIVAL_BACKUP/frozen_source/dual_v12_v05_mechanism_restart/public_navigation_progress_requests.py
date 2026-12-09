import numpy as np
from public_navigation_arrival import next_goal_flags
def prioritize(pool,physical,normal_actions):
    next_flags=next_goal_flags(physical,normal_actions)
    at_goal=[bool(np.asarray(x).reshape(3,3,3)[1,1,1]==1) for x in physical]
    critical=[i for i in range(3) if next_flags[i] and not at_goal[i]]
    flags=[r['receiver_index'] in critical and int(r['target'])%5!=int(normal_actions[r['receiver_index']]) for r in pool]
    ordered=[r for r,f in zip(pool,flags) if f]+[r for r,f in zip(pool,flags) if not f]
    return ordered,dict(critical_receivers=critical,current_at_goal=at_goal,normal_next_at_goal=next_flags,
                       original_pool_priority=flags,original_pool_size=len(pool),priority_requests=sum(flags))
