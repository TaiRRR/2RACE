import time,hashlib
import numpy as np
import context as C
import public_traffic_conflict as P

def views(alias,states):
    n,grid,_,_=P.CONFIG[alias];nr=len(P.routes(alias));out=[]
    for i,state in enumerate(states):
        a=np.zeros((9,n),np.float32);r=np.zeros((9,nr),np.float32);p=np.zeros((9,grid),np.float32)
        if state is not None:a[4,i]=1;r[4,state[0]]=1;p[4,state[1]]=1
        out.append(np.concatenate((a.ravel(),r.ravel(),p.ravel())))
    return out

def main():
    start=time.perf_counter();checks=[]
    def check(name,condition):P.need(condition,name);checks.append(name)
    rs=P.routes('TJ-S');check('TJS_ROUTES',len(rs)==2 and rs[0][2]==(2,3) and rs[1][2]==(3,2))
    rl=P.routes('TJ-L');check('NATIVE_REVERSE_ROUTE_COUNT_AND_ORDER',len(rl)==6 and rl[4][0]==(17,7) and rl[5][17]==(0,13))
    state=[(0,2),(1,2),None,None,None];x=views('TJ-S',state);decoded,why=P.decode('TJ-S',x)
    check('PUBLIC_DECODE',decoded==state and why=='UNAMBIGUOUS_PUBLIC_CENTERS')
    check('INACTIVE_NO_QUERY',P.decode('TJ-S',views('TJ-S',[None]*5))[0]==[None]*5)
    check('NORMAL_CROSSING_COLLISION',P.conflicts(P.next_points('TJ-S',state,[1,1,0,0,0]))==1)
    check('BRAKE_AVOIDS_CROSSING',P.conflicts(P.next_points('TJ-S',state,[0,1,0,0,0]))==0)
    pool=[dict(receiver_index=0,target=1,slot=0),dict(receiver_index=0,target=5,slot=1)]
    base,delta=P.request_deltas('TJ-S',state,[0,1,0,0,0],pool)
    check('RIAL_JOINT_ENV_FACTOR',base==0 and delta==[1,1])
    ended=[(0,6),None,None,None,None];check('NATIVE_EXIT_BEFORE_COLLISION',P.next_points('TJ-S',ended,[1,0,0,0,0])==[None]*5)
    ambiguous=[v.copy() for v in x];ambiguous[0][9*5+4*2+1]=1
    check('AMBIGUOUS_ROUTE_FALLBACK',P.decode('TJ-S',ambiguous)==(None,'AMBIGUOUS_OWN_CENTER'))
    unknown=[v.copy() for v in x];unknown[0][9*(5+2)+4*7+3]=1
    check('AMBIGUOUS_PROGRESS_FALLBACK',P.decode('TJ-S',unknown)==(None,'AMBIGUOUS_OWN_CENTER'))
    candidates=[dict(receiver_index=i,target=1,slot=0) for i in range(3)]
    check('NO_POSITIVE_EXACT_ORDER',P.choose(candidates,[0,-1,0])[0]==candidates[:2])
    check('STRICT_POSITIVE_STABLE_PRIORITY',P.choose(candidates,[0,1,1])[0]==candidates[1:])
    check('SINGLE_COUNT_PRESERVED',P.choose(candidates[:1],[1])[0]==candidates[:1])
    check('EMPTY_COLD_PRESERVED',P.choose([],[])[0]==[])
    check('NONTRAFFIC_FALLBACK',P.decode('Nav',[])==(None,'NONTRAFFIC'))
    try:P.decode('TJ-S',[v.astype(np.float64) for v in x])
    except ValueError as e:check('DTYPE_GUARD',str(e)=='PUBLIC_PHYSICAL_SHAPE_DTYPE_FINITE')
    else:raise ValueError('DTYPE_NOT_REJECTED')
    dest=C.ROOT/'diagnostics/PUBLIC_TRAFFIC_CONFLICT/PURE_CHECK.json';P.need(not dest.exists(),'PRESERVE_PURE_RECEIPT')
    r=dict(status='PASS',checks=checks,count=len(checks),seconds=time.perf_counter()-start,utc=C.utc(),
        helper_sha256=hashlib.sha256((C.ROOT/'public_traffic_conflict.py').read_bytes()).hexdigest(),
        test_sha256=hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),
        model_F=0,model_B=0,PGD=0,environment_calls=0,synthetic_only=True)
    C.atomic(dest,r);C.append(C.ROOT/'TIMING.jsonl',dict(kind='PUBLIC_CONFLICT_PURE_CHECK',seconds=r['seconds'],model_calls=0,environment_calls=0))
    print('PUBLIC_CONFLICT_PURE_PASS',len(checks))
if __name__=='__main__':main()
