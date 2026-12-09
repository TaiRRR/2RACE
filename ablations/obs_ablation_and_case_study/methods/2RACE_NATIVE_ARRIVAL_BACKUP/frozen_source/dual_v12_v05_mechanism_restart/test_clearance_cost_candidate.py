import copy,itertools,time,traceback
from collections import Counter
import numpy as np
import torch
import context as C
import clearance_cost_candidate as S
from test_public_rendezvous_choice import positive,science
from anchor_evidence import equal
from dispatch_guard import verify
from prepare_contingent_witness import sha
OUT=C.ROOT/'diagnostics/PUBLIC_TRAFFIC_CLEARANCE_COST/REGISTERED_SCOPE'

def manual(alias,states,actions,age,remaining):
    paths=S.core.P.routes(alias);pos=[None if s is None else list(s) for s in states];dur=list(age);total=0
    for k in range(remaining):
        for i,s in enumerate(pos):
            if s is None:continue
            dur[i]+=1;s[1]+=actions[i] if k==0 else 1
            if s[1]==len(paths[s[0]]):pos[i]=None
        total+=sum(dur[i] for i,s in enumerate(pos) if s is not None)
        for i,a in enumerate(pos):
            for b in pos[i+1:]:
                if a is not None and b is not None and paths[a[0]][a[1]]==paths[b[0]][b[1]]:total+=1000
    return total

def main():
    start=time.perf_counter();assert not (OUT/'SCOPE_TEST.json').exists();C.inherited.initialize_cpu();checks=[];meters=[]
    sources={n:sha(C.ROOT/n) for n in ('clearance_cost_candidate.py','public_traffic_clearance_cost.py','test_clearance_cost_candidate.py','test_public_rendezvous_choice.py','test_public_rendezvous_priority.py')}
    try:
        rng=np.random.RandomState(6917);pure=0
        for alias,n,H in (('TJ-S',5,20),('TJ-L',20,60)):
            paths=S.core.P.routes(alias)
            for trial in range(60):
                t=int(rng.randint(1,H));states=[None]*n
                for i in range(3):states[i]=(int(rng.randint(len(paths))),int(rng.randint(min(t,len(paths[0])-1)+1)))
                actions=rng.randint(0,2,n).tolist();out=S.core.outcome(alias,states,actions,H-t)
                for ends in itertools.product((0,1),repeat=3):
                    age=[0]*n
                    for i,end in enumerate(ends):age[i]=states[i][1] if end==0 else t
                    assert out['constant_hundredths']+sum(m*a for m,a in zip(out['age_coefficients'],age))==manual(alias,states,actions,age,H-t)
                    pure+=1
        checks.append('INDEPENDENT_NATIVE_ORDER_INTEGER_REWARD_SUM_'+str(pure))
        for system in ('OBS','RIAL'):
            ms=S.install(system);verify(ms,'clearance_cost_candidate','install.<locals>.execute',C.ROOT/'clearance_cost_candidate.py')
            for branch in ('priority','Nav','closed','cold','equal','isolated','ambiguous'):
                p,obs=positive(system,branch);meters.append(p);outputs=[];fees=[];snapshot=copy.deepcopy(obs)
                for alg in (S.PARENT,S.PROPOSAL):
                    p.active_algorithm=alg;before=Counter(p.meter.counts);rng=(np.random.get_state(),torch.get_rng_state().clone())
                    outputs.append(ms['episode'].execute(p,obs,dict(BASE=7721,ALT=7722,SELECTION=7723),'V12',False,7));fees.append(Counter(p.meter.counts)-before)
                    assert equal(obs,snapshot) and equal(rng[0],np.random.get_state()) and torch.equal(rng[1],torch.get_rng_state()) and p.active_algorithm==alg
                a,b=outputs[0][1],outputs[1][1];note=b[S.FIELD]
                assert equal(science(a['candidates']),science(b['candidates'])) and equal(a.get('request_coverage'),b.get('request_coverage'))
                assert fees[0]['pgd_iterations']==fees[1]['pgd_iterations']==(0 if branch=='closed' else 20)
                assert fees[0]['synthetic_F_calls']==fees[1]['synthetic_F_calls'] and fees[0]['synthetic_B_calls']==fees[1]['synthetic_B_calls']
                assert note['actual_t']==7 and note['extra_F']==note['extra_B']==note['extra_random_draws']==0
                if a['trigger']:
                    expected,enote=S.choose(p,obs,a['normal_actions'],a,7)
                    assert expected==b['chosen'] and equal(note,dict(enote,actual_t=7))
                    assert equal(outputs[1][0],b['candidates'][expected]['actions'])
                else:assert not note['changed']
                cache={agent:np.zeros(p.layout.message,np.float32) for agent in p.agents};before=Counter(p.meter.counts)
                compact=ms['episode'].compact_step(p,obs,cache,outputs[1][0],b,7,0.,False,False,{}, {})
                assert Counter(p.meter.counts)==before and equal(compact[S.FIELD],note) and 'public_physical_relay' in compact
                checks.append(system+'_'+branch+'_NATIVE_SYNTHETIC_DISPATCH')
        C.atomic(OUT/'SCOPE_TEST.json',dict(status='PASS',checks=checks,sources=sources,synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),
            real_model_F=0,real_model_B=0,environment_queries=0,seconds=time.perf_counter()-start,utc=C.utc()))
        print('CLEARANCE_SYNTHETIC_PASS',len(checks),'independent_cost_sums',pure)
    except BaseException as e:
        C.atomic(OUT/f'SCOPE_FAILURE_{len(list(OUT.glob("SCOPE_FAILURE_*.json"))):03d}.json',dict(error=repr(e),traceback=traceback.format_exc(),checks=checks,sources=sources,
            synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),real_model_F=0,environment_queries=0,seconds=time.perf_counter()-start));raise

if __name__=='__main__':main()
