import numpy as np
MOVES=((-1,0),(1,0),(0,-1),(0,1),(0,0))
def next_goal_flags(physical,actions):
    if len(physical)!=3 or len(actions)!=3:raise ValueError('ORIGINAL_NAV_THREE_MEMBERS')
    result=[]
    for x,a in zip(physical,actions):
        x=np.asarray(x)
        if x.shape!=(27,) or not np.isfinite(x).all() or not np.all((x==-1)|(x==1)):raise ValueError('NATIVE_NAV_PUBLIC_GRID')
        if not isinstance(a,(int,np.integer)) or not 0<=int(a)<5:raise ValueError('ORIGINAL_NAV_FIVE_ACTIONS')
        prey=x.reshape(3,3,3)[:,:,1]==1
        if int(prey.sum())>1:raise ValueError('ORIGINAL_NAV_ONE_STATIONARY_PREY')
        if prey[1,1]:result.append(True);continue
        dx,dy=MOVES[int(a)];result.append(bool(prey[1+dx,1+dy]))
    return result
def count(physical,actions):return sum(next_goal_flags(physical,actions))
