import numpy as np
CATCH=5
def possible_catchers(physical):
    if len(physical)!=3:raise ValueError('ORIGINAL_PPO_THREE_MEMBERS')
    flags=[]
    for x in physical:
        x=np.asarray(x)
        if x.shape!=(27,) or not np.isfinite(x).all() or not np.all((x==-1)|(x==1)):raise ValueError('NATIVE_PPO_PUBLIC_GRID')
        p=x.reshape(3,3,3)[:,:,1]==1
        flags.append(any(bool(p[i,j]) for i,j in ((1,1),(0,1),(2,1),(1,0),(1,2))))
    return flags
def compare(physical,a,b):
    if len(a)!=3 or len(b)!=3 or any(not isinstance(v,(int,np.integer)) or not 0<=int(v)<=5 for v in (*a,*b)):raise ValueError('NATIVE_PPO_SIX_ACTIONS')
    possible=possible_catchers(physical)
    uncertain=[[i for i in range(3) if possible[i] and acts[i]==CATCH] for acts in (a,b)]
    failed=[sum(not possible[i] and acts[i]==CATCH for i in range(3)) for acts in (a,b)]
    identified=uncertain[0]==uncertain[1]
    return dict(identified=identified,possibly_successful_catchers=uncertain,certain_failed_counts=failed,
                reward_a_minus_b=(-.5*(failed[0]-failed[1]) if identified else None))
