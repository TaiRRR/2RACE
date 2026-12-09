import itertools
import numpy as np
SIZE=7
DOMAIN=SIZE+1
MAX_PREY=6
CATCH=5

def need(v,m):
    if not v:raise ValueError(m)

def bit(x,y):return 1<<(x*DOMAIN+y)

def placement(grid,x,y):
    visible=positive=negative=predators=0
    for dx,dy in itertools.product(range(-1,2),repeat=2):
        xx,yy=x+dx,y+dy;inside=0<=xx<=SIZE and 0<=yy<=SIZE
        wall=not (0<=xx<SIZE and 0<=yy<SIZE)
        if (grid[dx+1,dy+1,0]==1)!=wall:return None
        if not inside:
            if any(grid[dx+1,dy+1,k]==1 for k in (1,2)):return None
            continue
        b=bit(xx,yy);visible|=b
        if grid[dx+1,dy+1,1]==1:positive|=b
        else:negative|=b
        if grid[dx+1,dy+1,2]==1:predators|=b
    center=bit(x,y)
    if not predators&center:return None
    disk=center
    for dx,dy in ((-1,0),(1,0),(0,-1),(0,1)):
        if 0<=x+dx<=SIZE and 0<=y+dy<=SIZE:disk|=bit(x+dx,y+dy)
    return (center,visible,positive,negative,predators,disk)

def compatible(a,b):

    return (not (a[2]&b[3] or b[2]&a[3]) and
            (not a[0]&b[1] or bool(a[0]&b[4])) and
            (not b[0]&a[1] or bool(b[0]&a[4])))

def capture(world,prey,actions):
    ds=[w[5] if int(a)==CATCH else 0 for w,a in zip(world,actions)]
    caught=prey&((ds[0]&ds[1])|(ds[0]&ds[2])|(ds[1]&ds[2]))
    failed=sum(int(a)==CATCH and not bool(d&caught) for a,d in zip(actions,ds))
    return caught,failed

def compare(physical,parent,other):
    need(len(physical)==len(parent)==len(other)==3,'THREE_NATIVE_PP_O_MEMBERS')
    need(all(isinstance(a,(int,np.integer)) and 0<=int(a)<=5 for a in (*parent,*other)),'NATIVE_ENV_ACTIONS')
    note=dict(schema='PUBLIC_OCCUPANCY_CONSISTENT_CAPTURE_REWARD_V1',applied=False,reason='SAME_CATCH_SET',
        domain_sizes=None,pair_checks=0,triple_checks=0,compatible_worlds=0,other_minus_parent_twice_reward=None,
        reward_ranges_twice=None,choose_other=False,private_state_used=False,future_value='NOT_MEASURED')
    if [a==CATCH for a in parent]==[a==CATCH for a in other]:return note
    domains=[]
    for x in physical:
        x=np.asarray(x)
        need(x.dtype==np.float32 and x.shape==(27,) and np.isfinite(x).all() and np.all((x==-1)|(x==1)),'NATIVE_PUBLIC_GRID')
        grid=x.reshape(3,3,3);domain=[]
        for xx,yy in itertools.product(range(DOMAIN),repeat=2):
            value=placement(grid,xx,yy)
            if value is not None:domain.append(value)
        need(domain,'NONEMPTY_PUBLIC_POSITION_DOMAIN');domains.append(domain)
    note['domain_sizes']=[len(d) for d in domains]
    relations={}
    for i,j in ((0,1),(0,2),(1,2)):
        relations[i,j]=[set() for _ in domains[i]]
        for ii,a in enumerate(domains[i]):
            for jj,b in enumerate(domains[j]):
                note['pair_checks']+=1
                if compatible(a,b):relations[i,j][ii].add(jj)
    low=high=None;absolute=[[None,None],[None,None]]
    for ia,a in enumerate(domains[0]):
        for ib in sorted(relations[0,1][ia]):
            b=domains[1][ib]
            for ic in sorted(relations[0,2][ia]&relations[1,2][ib]):
                note['triple_checks']+=1;c=domains[2][ic];world=(a,b,c)
                agent_mask=a[0]|b[0]|c[0]
                if any(agent_mask&w[1]!=w[4] for w in world):continue
                prey=a[2]|b[2]|c[2];n=prey.bit_count()
                if n>MAX_PREY:continue
                note['compatible_worlds']+=1;extra=MAX_PREY-n
                pa,pf=capture(world,prey,parent);oa,of=capture(world,prey,other)
                plus=(oa&~pa).bit_count();minus=(pa&~oa).bit_count()
                center=20*(plus-minus)-(of-pf)
                ll=center-20*extra*int(minus>0);hh=center+20*extra*int(plus>0)
                low=ll if low is None else min(low,ll);high=hh if high is None else max(high,hh)
                for k,(caught,failed) in enumerate(((pa,pf),(oa,of))):
                    v=20*caught.bit_count()-failed;vv=v+20*extra*int(bool(caught))
                    absolute[k][0]=v if absolute[k][0] is None else min(v,absolute[k][0])
                    absolute[k][1]=vv if absolute[k][1] is None else max(vv,absolute[k][1])
    need(note['compatible_worlds']>0,'PUBLIC_CONSTRAINTS_HAVE_NO_COMPATIBLE_WORLD')
    note.update(applied=True,reason='STRICT_PUBLIC_CURRENT_REWARD_DOMINANCE' if high<0 else 'NO_STRICT_DOMINANCE_EXACT_PARENT',
        other_minus_parent_twice_reward=[low,high],reward_ranges_twice=absolute,choose_other=high<0)
    return note
