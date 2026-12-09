import itertools,time
import numpy as np
import context as C
import public_capture_consistency as P
from prepare_contingent_witness import sha
OUT=C.ROOT/'diagnostics/PUBLIC_CAPTURE_CONSISTENCY/revision_001'

def views(predators,prey):
    result=[]
    for own in predators:
        grid=np.full((3,3,3),-1.,np.float32)
        for i,j in itertools.product(range(3),repeat=2):
            point=(own[0]+i-1,own[1]+j-1)
            grid[i,j,0]=1. if any(v<0 or v>=7 for v in point) else -1.
            grid[i,j,1]=1. if point in prey else -1.
            grid[i,j,2]=1. if point in predators else -1.
        result.append(grid.ravel())
    return result

def reward(predators,prey,actions):
    catch=[i for i,a in enumerate(actions) if a==5];success=set();caught=0
    for pp in prey:
        near=[i for i in catch if sum((predators[i][k]-pp[k])**2 for k in (0,1))<=1]
        if len(near)>=2:caught+=1;success.update(near)
    return 10*caught-.5*(len(catch)-len(success))

def main():
    start=time.perf_counter();rng=np.random.default_rng(671207);checks=[];cases=[]


    fixtures=[([(2,2),(2,3),(6,6)],[(2,2)]*6), ([(0,0),(0,0),(1,0)],[(0,0),(1,1)]),
              ([(2,2),(2,4),(4,4)],[(2,3),(4,3)]), ([(1,1),(5,5),(3,3)],[(1,2),(5,4)]),
              ([(7,7),(6,7),(7,6)],[(7,7)]*6), ([(0,7),(1,7),(6,6)],[(0,7),(1,7)])]
    fixtures += [(list(map(tuple,rng.integers(0,8,(3,2)).tolist())),list(map(tuple,rng.integers(0,8,(int(rng.integers(1,7)),2)).tolist()))) for _ in range(20)]
    for idx,(pred,prey) in enumerate(fixtures):
        x=views(pred,prey)
        for mask in (1,3,5,7):
            a=[5 if mask>>i&1 else 4 for i in range(3)];b=a.copy();b[idx%3]=4 if a[idx%3]==5 else 5
            result=P.compare(x,a,b);lo,hi=result['other_minus_parent_twice_reward']
            ra,rb=reward(pred,prey,a),reward(pred,prey,b)
            assert lo<=2*(rb-ra)<=hi
            for r,bounds in zip((ra,rb),result['reward_ranges_twice']):assert bounds[0]<=2*r<=bounds[1]
            if result['choose_other']:assert rb<ra
            cases.append(dict(fixture=idx,mask=mask,actual_difference=rb-ra,interval=[lo,hi],worlds=result['compatible_worlds']))


    x=views([(2,2),(2,3),(6,6)],[(2,2)]*6)
    n=P.compare(x,[5,5,4],[4,5,4]);assert n['choose_other'] and n['other_minus_parent_twice_reward'][0]<=-121
    same=P.compare(x,[0,4,5],[4,0,5]);assert not same['applied'] and not same['choose_other']
    C.atomic(OUT/'SCOPE_TEST.json',dict(status='PASS_INDEPENDENT_SYNTHETIC',random_seed=671207,cases=cases,case_count=len(cases),
        checks=['UNRELATED_NATIVE_REWARD_LOOP_INTERVAL_CONTAINMENT','PREY_MULTIPLICITY','COINCIDENT_PREDATORS','BOUNDARIES','SAME_CATCH_SET_EXACT_FALLBACK'],
        sources={n:sha(C.ROOT/n) for n in ('public_capture_consistency.py','test_public_capture_consistency.py')},model_F=0,environment_calls=0,seconds=time.perf_counter()-start,utc=C.utc()))
    print('PUBLIC_CAPTURE_CONSISTENCY_SYNTHETIC',len(cases),'seconds',time.perf_counter()-start,flush=True)

if __name__=='__main__':main()
