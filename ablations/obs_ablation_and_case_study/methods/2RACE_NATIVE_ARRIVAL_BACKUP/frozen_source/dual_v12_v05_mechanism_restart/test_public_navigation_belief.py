import hashlib,time
import numpy as np
import context as C
import public_navigation_belief as S
OUT=C.ROOT/'diagnostics/PUBLIC_NAVIGATION_BELIEF'
def render(position,goal):
    x=np.full((3,3,3),-1,np.float32);x[1,1,2]=1
    for i in range(3):
        for j in range(3):
            p=(position[0]+i-1,position[1]+j-1)
            if not 0<=p[0]<5 or not 0<=p[1]<5:x[i,j,0]=1
            if p==tuple(goal):x[i,j,1]=1
    return x.ravel()
def move(position,goal,a):
    if tuple(position)==tuple(goal):return tuple(position)
    d=S.MOVES[a];return tuple(min(5,max(0,position[k]+d[k])) for k in range(2))
def main():
    start=time.perf_counter();OUT.mkdir(exist_ok=True);assert not (OUT/'PURE_TEST.json').exists();checks=[];positions,goals,codes,transitions,distances=S.tables()
    for gi,g in enumerate(goals):
        for pi,p in enumerate(positions):
            assert np.array_equal(codes[gi,pi],S.observed_code(render(p,g)))
            for a in range(5):
                actual=move(p,g,a);assert transitions[gi,a,pi]==actual[0]*6+actual[1]
                assert distances[gi,transitions[gi,a,pi]]==sum(abs(actual[k]-g[k]) for k in range(2))
    checks.append('ALL900_PUBLIC_CODES_AND4500_NATIVE_BOUNDED_ABSORBING_MOVEMENTS')
    observed=propagated=0
    for gi,g in enumerate(goals):
        for offset in range(6):
            p=[(offset,(gi+i)%6) for i in range(3)];belief=S.Support()
            for t in range(20):
                views=[render(v,g) for v in p];note=belief.observe(views,t);observed+=note['observation_hypothesis_comparisons']
                assert all(belief.mask[gi,i,v[0]*6+v[1]] for i,v in enumerate(p))
                actions=[(t+i)%5 for i in range(3)];after=[move(v,g,a) for v,a in zip(p,actions)]
                bounds=belief.distance_bounds(actions);actual=sum(sum(abs(v[k]-g[k]) for k in range(2)) for v in after)
                assert bounds['min_team_distance']<=actual<=bounds['max_team_distance']
                chosen,n=S.choice(belief,views,[actions,actions],1);assert chosen==1 and not n['changed']
                propagated+=belief.advance_delivered(actions)['propagated_member_states'];p=after
    checks.append('150_SYNTHETIC20_STEP_HISTORIES_RETAIN_TRUE_SUPPORT_AND_BOUNDS_TIES')
    C.atomic(OUT/'PURE_TEST.json',dict(status='PASS_FINITE_PUBLIC_SUPPORT_ARITHMETIC',checks=checks,
        primitive_observation_cases=900,primitive_movement_cases=4500,synthetic_histories=150,synthetic_steps=3000,
        observation_comparisons=observed,propagated_member_states=propagated,model_F=0,model_B=0,PGD=0,environment_calls=0,
        sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in ('public_navigation_belief.py','test_public_navigation_belief.py')},seconds=time.perf_counter()-start,utc=C.utc()))
    print('NAV_PUBLIC_SUPPORT_PURE_PASS',checks)
if __name__=='__main__':main()
