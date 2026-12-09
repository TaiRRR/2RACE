import itertools
from functools import lru_cache
import numpy as np
from public_navigation_belief import tables, need, observed_code

@lru_cache(maxsize=1)
def occupancy_tables():
    positions=tables()[0]
    offsets=np.asarray(list(itertools.product((-1,0,1),repeat=2)))
    cells=positions[:,None,:]+offsets[None,:,:]
    inside=np.all((cells>=0)&(cells<=5),axis=-1)
    bits=np.zeros((36,9),dtype=np.uint64)
    bits[inside]=np.left_shift(np.uint64(1),(cells[:,:,0]*6+cells[:,:,1])[inside].astype(np.uint64))
    visible=np.bitwise_or.reduce(bits,axis=1)
    centers=np.left_shift(np.uint64(1),np.arange(36,dtype=np.uint64))
    for x in (bits,visible,centers):x.setflags(write=False)
    return bits,visible,centers

def compatible_worlds(support,physical):
    need(support.observed and len(physical)==3,'CURRENT_PUBLIC_SUPPORT_REQUIRED')
    codes=tables()[2];bits,visible,centers=occupancy_tables()
    target=[];valid_positions=[]
    for i,x in enumerate(physical):
        code=observed_code(x)
        need(np.all(~support.mask[:,i,:]|np.all(codes==code,axis=-1)),
             'SUPPORT_MUST_ALREADY_INCLUDE_CURRENT_WALL_AND_PREY')
        flags=np.asarray(x).reshape(9,3)[:,2]==1
        valid_positions.append(np.all((bits!=0)|~flags[None,:],axis=1))
        target.append(np.bitwise_or.reduce(bits[:,flags],axis=1) if flags.any() else np.zeros(36,np.uint64))
    worlds=[];checked=0
    for g in np.flatnonzero(support.mask.any(axis=(1,2))):
        domains=[np.flatnonzero(support.mask[g,i]&valid_positions[i]) for i in range(3)]
        for p0 in domains[0]:
            for p1 in domains[1]:
                p2=domains[2];union=centers[p0]|centers[p1]|centers[p2]
                ok=((union&visible[p0])==target[0][p0])&((union&visible[p1])==target[1][p1])&((union&visible[p2])==target[2][p2])
                checked+=len(p2)
                worlds.extend((int(g),int(p0),int(p1),int(p)) for p in p2[ok])
    need(bool(worlds),'PUBLIC_HISTORY_AND_ANONYMOUS_OCCUPANCY_EMPTY')
    return np.asarray(worlds,dtype=np.int64),dict(worlds=len(worlds),occupancy_triple_checks=checked,
        interpretation='CONSERVATIVE_HISTORY_SUPPORT_JOINED_WITH_CURRENT_ANONYMOUS_OCCUPANCY')

def render_many(worlds):
    need(worlds.ndim==2 and worlds.shape[1]==4 and len(worlds)>0,'FINITE_NONEMPTY_WORLDS')
    positions,goals,_,_,_=tables()
    team=positions[worlds[:,1:]];goal=goals[worlds[:,0]]
    offsets=np.asarray(list(itertools.product((-1,0,1),repeat=2)))
    cells=team[:,:,None,:]+offsets[None,None,:,:]
    out=np.full((len(worlds),3,9,3),-1.,np.float32)
    out[:,:,:,0]=np.where(np.any((cells<0)|(cells>=5),axis=-1),1.,-1.)
    out[:,:,:,1]=np.where(np.all(cells==goal[:,None,None,:],axis=-1),1.,-1.)
    out[:,:,:,2]=np.where(np.any(np.all(cells[:,:,:,None,:]==team[:,None,None,:,:],axis=-1),axis=-1),1.,-1.)
    return out.reshape(len(worlds),3,27)

def successor_image(worlds,actions):
    need(len(actions)==3 and all(isinstance(a,(int,np.integer)) and 0<=a<5 for a in actions),'THREE_NATIVE_ACTIONS')
    transition=tables()[3];distance=tables()[4];g=worlds[:,0]
    next_worlds=worlds.copy()
    for i,a in enumerate(actions):next_worlds[:,i+1]=transition[g,a,worlds[:,i+1]]
    views=render_many(next_worlds)
    consensus=np.all(views==views[:1],axis=(0,2)).tolist()


    flags=np.stack([np.stack([distance[g,transition[g,a,next_worlds[:,i+1]]]==0 for a in range(5)],axis=1) for i in range(3)],axis=1)
    constants=[];action_consensus=[]
    for i in range(3):
        f=flags[:,i,:]
        constants.append(int(f[0,0]) if np.all(f==f[0,0]) else None)
        action_consensus.append(bool(np.all(f==f[:1])))
    sufficient=[constants[i] is not None or (consensus[i] and action_consensus[i]) for i in range(3)]
    return dict(full_view_consensus=all(consensus),member_view_consensus=consensus,
        score_image_sufficient=all(sufficient),member_score_sufficient=sufficient,
        constant_arrival=constants,action_flag_consensus=action_consensus,
        representative_views=views[0],representative_action_flags=flags[0],
        query_members=[i for i in range(3) if constants[i] is None],
        next_worlds=next_worlds,world_count=len(worlds),
        native_queries=0,environment_queries=0,
        continuation='ONE_NATIVE_GREEDY_STEP_NO_NEXT_ATTACK',full_G='NOT_MEASURED')
