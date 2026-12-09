import hashlib,itertools,time,traceback
from pathlib import Path
import numpy as np
import context as C
import public_navigation_belief as B
import first_response_retreat_regions as R

OUT=C.ROOT/'diagnostics/FIRST_RESPONSE_RETREAT_PROGRAM'

def main():
    start=time.perf_counter();target=OUT/'PURE_GEOMETRY_TEST.json';assert not target.exists()
    positions,goals,codes,transition,distance=B.tables();rng=np.random.default_rng(20261020);count=worlds=groups=0
    try:
        for _ in range(300):
            s=B.Support();s.mask[:]=False;s.observed=True
            for g in rng.choice(25,2,replace=False):
                for i in range(3):s.mask[g,i,rng.choice(36,2,replace=False)]=True
            a=rng.integers(0,5,3).tolist();f=rng.integers(0,5,3).tolist();values=[]
            for g in np.flatnonzero(s.mask.any(axis=(1,2))):
                for ps in itertools.product(*[np.flatnonzero(s.mask[g,i]) for i in range(3)]):
                    values.append(sum(int(distance[g,transition[g,a[i],ps[i]]]-distance[g,transition[g,f[i],ps[i]]]) for i in range(3)))
            assert R.team_difference_lower_bound(s,a,f)==min(values)
            count+=1;worlds+=len(values)

        for g in range(25):
            for _ in range(8):
                ps=rng.integers(0,36,3);s=B.Support();s.mask[:]=False;s.observed=True
                physical=[]
                for i,p in enumerate(ps):
                    s.mask[g,i,p]=True;view=np.full((9,3),-1,dtype=np.float32)
                    view[:,0]=2*codes[g,p,:9].astype(np.float32)-1
                    view[:,1]=2*codes[g,p,9:].astype(np.float32)-1
                    physical.append(view.reshape(-1))
                normal=rng.integers(0,5,3).tolist();first=normal.copy();first[int(rng.integers(0,3))]=int(rng.integers(0,5))
                rows,note=R.programs(s,physical,normal,first,20)
                fp=[int(transition[g,first[i],ps[i]]) for i in range(3)]
                for row in rows:
                    i=row['receiver_index'];groups+=1
                    assert row['desired_joints']==[j for j in range(20) if j%5 in row['desired_env_actions']]
                    for a in row['desired_env_actions']:
                        aa=normal.copy();aa[i]=a;ap=[int(transition[g,aa[j],ps[j]]) for j in range(3)]
                        assert distance[g,ap[i]]>distance[g,ps[i]]
                        assert sum(int(distance[g,p]) for p in ap)>sum(int(distance[g,p]) for p in fp)
                        assert sum(bool(np.array_equal(positions[p],goals[g])) for p in ap)<=sum(bool(np.array_equal(positions[p],goals[g])) for p in fp)
                count+=1
        assert groups>0
        bad=B.Support()
        try:R.team_difference_lower_bound(bad,[0,0,0],[0,0,0])
        except ValueError:count+=1
        else:raise AssertionError('UNOBSERVED_HISTORY_ACCEPTED')
        C.atomic(target,dict(status='PASS',cases=count,independently_enumerated_worlds=worlds,program_groups_checked=groups,
            sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in ('first_response_retreat_regions.py','public_navigation_belief.py','public_navigation_arrival.py','test_first_response_retreat_regions.py')},
            model_F=0,model_B=0,PGD=0,environment_calls=0,physical_starts=0,seconds=time.perf_counter()-start,utc=C.utc()))
        print('FIRST_RESPONSE_RETREAT_GEOMETRY_PASS',count,worlds,groups,flush=True)
    except BaseException as e:
        n=len(list(OUT.glob('GEOMETRY_FAILURE_*.json')))
        C.atomic(OUT/f'GEOMETRY_FAILURE_{n:03d}.json',dict(error=repr(e),traceback=traceback.format_exc(),passed=count,model_F=0,model_B=0,environment_calls=0,seconds=time.perf_counter()-start,utc=C.utc()))
        C.atomic_bytes(OUT/f'GEOMETRY_FAILURE_{n:03d}_SOURCE.py',Path(__file__).read_bytes());raise

if __name__=='__main__':main()
