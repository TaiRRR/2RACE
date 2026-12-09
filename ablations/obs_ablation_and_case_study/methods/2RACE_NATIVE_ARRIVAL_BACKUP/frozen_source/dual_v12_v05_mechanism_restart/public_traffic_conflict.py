import numpy as np

CONFIG={'TJ-S':(5,7,1,True),'TJ-L':(20,18,2,False)}

def need(value,message):
    if not value:raise ValueError(message)

def routes(alias):
    n,grid,roads,oneway=CONFIG[alias]


    starts=[int((i+1)*grid/(roads+1)) for i in range(roads)]
    road_map=[(v,0) for v in starts]+[(v,1) for v in starts]
    result=[]
    for ri,direction in [(r,0) for r in range(2*roads)]+([] if oneway else [(r,1) for r in range(roads)]):
        fixed,axis=road_map[ri];path=[]
        for progress in range(grid):
            point=[0,0];point[axis]=progress if direction==0 else grid-1-progress
            point[1-axis]=fixed+direction;path.append(tuple(point))
        result.append(tuple(path))
    return tuple(result)

def decode(alias,physical):
    if alias not in CONFIG:return None,'NONTRAFFIC'
    n,grid,_,_=CONFIG[alias];rs=routes(alias);nr=len(rs)
    need(len(physical)==n,'PUBLIC_MEMBER_COUNT')
    result=[]
    for i,raw in enumerate(physical):
        x=np.asarray(raw)
        need(x.dtype==np.float32 and x.shape==(9*(n+nr+grid),) and np.isfinite(x).all(),'PUBLIC_PHYSICAL_SHAPE_DTYPE_FINITE')
        need(np.all((x==0)|(x==1)),'NATIVE_BINARY_PUBLIC_VIEW')
        if not np.any(x):result.append(None);continue
        agents=x[:9*n].reshape(9,n);route=x[9*n:9*(n+nr)].reshape(9,nr);progress=x[9*(n+nr):].reshape(9,grid)
        need(agents[4,i]==1,'ACTIVE_OWN_CENTER_ID')
        rr=np.flatnonzero(route[4]);pp=np.flatnonzero(progress[4])
        if len(rr)!=1 or len(pp)!=1:return None,'AMBIGUOUS_OWN_CENTER'
        result.append((int(rr[0]),int(pp[0])))
    return result,'UNAMBIGUOUS_PUBLIC_CENTERS'

def next_points(alias,decoded,actions):
    need(len(decoded)==len(actions)==CONFIG[alias][0],'ACTION_MEMBER_COUNT')
    rs=routes(alias);points=[]
    for state,action in zip(decoded,actions):
        need(isinstance(action,(int,np.integer)) and int(action) in (0,1),'PUBLIC_NATIVE_BINARY_ENV_ACTION')
        if state is None:points.append(None);continue
        ri,p=state;p+=int(action)
        points.append(None if p==len(rs[ri]) else rs[ri][p])
    return points

def conflicts(points):
    return sum(a is not None and a==b for i,a in enumerate(points) for b in points[i+1:])

def request_deltas(alias,decoded,actions,requests):
    normal=next_points(alias,decoded,actions);base=conflicts(normal);out=[]
    for r in requests:
        ri=int(r['receiver_index']);target=int(r['target']);new=list(actions);new[ri]=target%2
        out.append(conflicts(next_points(alias,decoded,new))-base)
    return base,out

def choose(pool,deltas):
    need(len(pool)==len(deltas),'POOL_FEATURE_BINDING')


    if not any(v>0 for v in deltas):return list(pool[:2]),'NO_POSITIVE_CONFLICT_EXACT_PARENT'
    order=sorted(range(len(pool)),key=lambda i:(-max(deltas[i],0),i))
    return [pool[i] for i in order[:2]],'POSITIVE_PUBLIC_CONFLICT_PRIORITY'
