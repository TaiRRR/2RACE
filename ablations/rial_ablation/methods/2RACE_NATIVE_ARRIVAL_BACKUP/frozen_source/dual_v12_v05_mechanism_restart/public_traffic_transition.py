import numpy as np
import public_traffic_conflict as P


def advance(alias, decoded, actions):
    P.need(len(decoded)==len(actions)==P.CONFIG[alias][0], 'PUBLIC_TRANSITION_MEMBER_COUNT')
    routes=P.routes(alias);out=[]
    for state,action in zip(decoded,actions):
        P.need(isinstance(action,(int,np.integer)) and int(action) in (0,1),'PUBLIC_NATIVE_BINARY_ACTION')
        if state is None:out.append(None);continue
        r,p=state
        P.need(0<=r<len(routes) and 0<=p<len(routes[r]),'PUBLIC_ROUTE_PROGRESS_DOMAIN')
        p+=int(action);out.append(None if p==len(routes[r]) else (r,p))
    return out


def observations(alias, decoded):
    n,grid,_,_=P.CONFIG[alias];routes=P.routes(alias);nr=len(routes)
    P.need(len(decoded)==n,'PUBLIC_OBSERVATION_MEMBER_COUNT')
    points=[None if s is None else routes[s[0]][s[1]] for s in decoded]
    out=[]
    for own in points:
        agents=np.zeros((3,3,n),np.float32);rr=np.zeros((3,3,nr),np.float32);pp=np.zeros((3,3,grid),np.float32)
        if own is not None:
            for j,point in enumerate(points):
                if point is None:continue
                x,y=own[0]-point[0],own[1]-point[1]
                if max(abs(x),abs(y))<=1:
                    x+=1;y+=1;r,p=decoded[j]
                    agents[x,y,j]=1.;rr[x,y,r]=1.;pp[x,y,p]=1.
        out.append(np.concatenate((agents.ravel(),rr.ravel(),pp.ravel())))
    return out


def predict(alias,physical,actions):
    decoded,reason=P.decode(alias,physical)
    if decoded is None:return None,dict(status=reason,assumption='NO_NEW_ARRIVAL',future_source=False)
    nxt=advance(alias,decoded,actions)
    return observations(alias,nxt),dict(status='PUBLIC_KINEMATIC_NO_ARRIVAL_PROXY',assumption='NO_NEW_ARRIVAL',future_source=False,
        known_active_before=sum(v is not None for v in decoded),known_active_after=sum(v is not None for v in nxt))
