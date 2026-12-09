import copy,hashlib,time,traceback
from collections import Counter
import numpy as np
import torch
import context as C
import public_navigation_successor_choice as S
import public_navigation_belief as B
from test_navigation_progress_priority import fixture
from anchor_evidence import equal
OUT=C.ROOT/'diagnostics/PUBLIC_NAVIGATION_SUCCESSOR'

def main():
    start=time.perf_counter();assert not (OUT/'SYNTHETIC_CHOICE_TEST.json').exists()
    C.inherited.initialize_cpu();checks=[];meters=[]
    try:
        for system in C.SYSTEMS:
            p,_=fixture(system,'priority');meters.append(p);L=p.layout
            class Net(torch.nn.Module):
                def forward(self,x):
                    q=x.new_full((5 if system=='OBS' else 20,),-10.)
                    q[3 if float(x.reshape(-1)[16])==1. else 4]=1.
                    return (q,x[:L.message]) if system=='OBS' else q
            p.native.Q_1=Net().eval().requires_grad_(False)
            p.native.Q_1.register_forward_hook(lambda m,a,o:p.meter.add('synthetic_F_calls'))
            state=(12,(12,14,14));physical=S.geometry.observations(state)
            obs={a:np.concatenate((x,np.zeros(3*L.message,np.float32))) for a,x in zip(p.agents,physical)}
            support=B.Support();support.mask[:]=False;support.mask[12,range(3),[12,14,14]]=True;support.observed=True
            cs=[]
            for action in (3,0):
                aa={a:(4,physical[i].copy() if system=='OBS' else 0) for i,a in enumerate(p.agents)}
                aa['a']=(action,physical[0].copy() if system=='OBS' else 0)
                point=obs['a'].copy();point[27]=np.float32(.125)
                cs.append(dict(receiver='a',slot=0,point=point,norm=.125,actions=aa))
            data=dict(chosen=0,candidates=cs,merge=False,two_choice=True,q=np.zeros((3,5 if system=='OBS' else 20),np.float32))
            before=copy.deepcopy((obs,data,support.mask));rng=(np.random.get_state(),torch.get_rng_state().clone())
            i,n=S.choose(p,obs,data,support,3)
            assert i==1 and n['changed'] and n['current_goal_counts']==[2,2] and n['next_goal_counts']==[3,2]
            assert n['extra_F']<=6 and n['extra_B']==n['environment_queries']==0 and not n['virtual_inputs_delivered']
            assert p.meter.counts['synthetic_F_calls']==n['extra_F'] and equal((obs,data,support.mask),before)
            assert equal(rng[0],np.random.get_state()) and torch.equal(rng[1],torch.get_rng_state())
            checks.append(system+'_DIFFERENT_NATIVE_FEEDBACK_CHOICE_WITHOUT_SIDE_EFFECT')
            fee=Counter(p.meter.counts);data['chosen']=1;data['candidates'][0]=copy.deepcopy(data['candidates'][1])
            i,n=S.choose(p,obs,data,support,3);assert i==1 and n['reason']=='IDENTICAL_COMPLETE_SUCCESSOR_INPUTS_PARENT' and n['extra_F']==0
            ambiguous=B.Support();ambiguous.observed=True
            i,n=S.choose(p,obs,data,ambiguous,3);assert i==1 and n['reason']=='AMBIGUOUS_PUBLIC_SUPPORT_PARENT'
            i,n=S.choose(p,obs,data,support,19);assert i==1 and n['reason']=='NO_SECOND_TRANSITION_PARENT'
            assert p.meter.counts['synthetic_F_calls']==fee['synthetic_F_calls']
            checks.append(system+'_TIE_AMBIGUITY_FINAL_STEP_NO_EXTRA_MODEL_QUERY')
        rec=dict(status='PASS_SYNTHETIC_SUCCESSOR_CHOICE',checks=checks,real_model_F=0,real_model_B=0,PGD=0,environment_calls=0,
            synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),seconds=time.perf_counter()-start,utc=C.utc(),
            sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in ('public_navigation_successor_choice.py','public_navigation_successor_geometry.py','test_navigation_successor_choice.py')})
        C.atomic(OUT/'SYNTHETIC_CHOICE_TEST.json',rec);C.append(C.ROOT/'TIMING.jsonl',dict(kind='NAV_SUCCESSOR_SYNTHETIC_CHOICE',**rec))
        print('NAV_SUCCESSOR_SYNTHETIC_CHOICE',len(checks),'PASS',flush=True)
    except BaseException as e:
        dest=OUT/f'SYNTHETIC_CHOICE_FAILURE_{len(list(OUT.glob("SYNTHETIC_CHOICE_FAILURE_*.json"))):03d}.json'
        C.atomic(dest,dict(error=repr(e),traceback=traceback.format_exc(),checks=checks,real_model_calls=0,environment_calls=0,
            synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),seconds=time.perf_counter()-start));raise

if __name__=='__main__':main()
