from functools import lru_cache
import numpy as np
from public_navigation_arrival import MOVES,next_goal_flags
def need(value,message):
    if not value:raise ValueError(message)
@lru_cache(maxsize=1)
def tables():
    positions=np.asarray([(x,y) for x in range(6) for y in range(6)],dtype=np.int64)
    goals=np.asarray([(x,y) for x in range(5) for y in range(5)],dtype=np.int64)
    cells=np.asarray([(x,y) for x in (-1,0,1) for y in (-1,0,1)],dtype=np.int64)
    locations=positions[:,None,:]+cells[None,:,:]
    walls=np.any((locations<0)|(locations>=5),axis=-1)
    prey=np.all(locations[None,:,:,:]==goals[:,None,None,:],axis=-1)
    observation=np.concatenate((np.broadcast_to(walls,(25,36,9)),prey),axis=-1)
    transitions=np.empty((25,5,36),dtype=np.int64)
    for g,goal in enumerate(goals):
        atgoal=np.all(positions==goal,axis=-1)
        for a,move in enumerate(MOVES):
            after=np.clip(positions+np.asarray(move),0,5);after[atgoal]=positions[atgoal]
            transitions[g,a]=after[:,0]*6+after[:,1]
    distance=np.abs(goals[:,None,:]-positions[None,:,:]).sum(axis=-1)
    for v in (positions,goals,observation,transitions,distance):v.setflags(write=False)
    return positions,goals,observation,transitions,distance
def observed_code(raw):
    x=np.asarray(raw);need(x.dtype==np.float32 and x.shape==(27,) and np.isfinite(x).all() and np.all((x==-1)|(x==1)),'ORIGINAL_PUBLIC_NAV_GRID')
    view=x.reshape(9,3);need(np.count_nonzero(view[:,1]==1)<=1,'ONE_STATIONARY_PREY')
    return np.concatenate((view[:,0]==1,view[:,1]==1))
class Support:
    def __init__(self):
        self.mask=np.ones((25,3,36),dtype=bool);self.next_t=0;self.observed=False
    def observe(self,physical,t):
        need(type(t) is int and t==self.next_t and not self.observed and len(physical)==3,'ORDERED_PUBLIC_OBSERVATION_HISTORY')
        _,_,codes,_,_=tables();before=int(self.mask.sum())
        for i,x in enumerate(physical):self.mask[:,i,:]&=np.all(codes==observed_code(x),axis=-1)
        possible_goal=np.all(self.mask.any(axis=-1),axis=-1);self.mask[~possible_goal]=False
        need(bool(possible_goal.any()),'PUBLIC_HISTORY_SUPPORT_EMPTY_TECHNICAL_ERROR')
        self.observed=True
        return dict(t=t,possible_goals=int(possible_goal.sum()),member_states=int(self.mask.sum()),before_member_states=before,
            observation_hypothesis_comparisons=25*3*36,posterior=False,ignored_predator_channel=True)
    def distance_bounds(self,actions):
        need(self.observed and len(actions)==3 and all(isinstance(a,(int,np.integer)) and 0<=int(a)<5 for a in actions),'CURRENT_PUBLIC_SUPPORT_NATIVE_ACTIONS')
        _,_,_,transition,distance=tables();lo=np.zeros(25,dtype=np.int64);hi=lo.copy();evaluated=0
        for g in range(25):
            if not self.mask[g].any():lo[g]=1000;hi[g]=-1000;continue
            for i,a in enumerate(actions):
                positions=np.flatnonzero(self.mask[g,i]);values=distance[g,transition[g,int(a),positions]]
                lo[g]+=int(values.min());hi[g]+=int(values.max());evaluated+=len(positions)
        return dict(min_team_distance=int(lo.min()),max_team_distance=int(hi.max()),evaluated_member_states=evaluated,
            scope='One deterministic movement of a support set under the supplied actual response; not an environment query, victim continuation or future reward.')
    def advance_delivered(self,actions):
        need(self.observed and len(actions)==3 and all(isinstance(a,(int,np.integer)) and 0<=int(a)<5 for a in actions),'DELIVERED_NATIVE_ACTION_HISTORY')
        transition=tables()[3];out=np.zeros_like(self.mask);count=0
        for g in range(25):
            for i,a in enumerate(actions):
                active=np.flatnonzero(self.mask[g,i]);out[g,i,transition[g,int(a),active]]=True;count+=len(active)
        self.mask=out;self.next_t+=1;self.observed=False
        return dict(propagated_member_states=count,next_t=self.next_t)
def choice(support,physical,actions,original):
    need(len(actions)==2 and original in (0,1),'TWO_EXISTING_RESPONSES_ONLY')
    counts=[sum(next_goal_flags(physical,a)) for a in actions]
    note=dict(changed=False,original=original,chosen=original,goal_counts=counts,bounds=None,reason='PRESERVE_PARENT_STRICT_IMMEDIATE_ARRIVAL')
    if counts[0]!=counts[1]:return original,note
    bounds=[support.distance_bounds(a) for a in actions];values=[v['min_team_distance'] for v in bounds]
    chosen=original if values[original]==max(values) else values.index(max(values))
    note.update(changed=chosen!=original,chosen=chosen,bounds=bounds,reason='STRICT_PUBLIC_SUPPORT_DISTANCE' if chosen!=original else 'EXACT_BOUND_TIE_PARENT')
    return chosen,note
