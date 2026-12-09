import copy,hashlib,time,importlib
from collections import Counter
from unittest.mock import patch
import numpy as np
import torch
import context as C
import public_physical_relay_candidate as S
import test_public_conflict_second as T
from frozen_rial_v12.runtime import equal
from dispatch_guard import verify
OUT=C.ROOT/'diagnostics/PUBLIC_PHYSICAL_RELAY/REGISTERED_SCOPE'

def main():
    OUT.mkdir(parents=True,exist_ok=True);S.need(not (OUT/'SCOPE_TEST.json').exists(),'PRESERVE_SCOPE_TEST')
    start=time.perf_counter();checks=[];meters=[];C.inherited.initialize_cpu()
    sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in ('public_physical_relay_candidate.py','public_traffic_conflict.py','honest_relay.py','sources/N09_PUBLIC_RELAY_VALUE/public_relay_value.py','test_public_physical_relay_candidate.py')}
    try:
        for system in ('OBS','RIAL'):
            ms=S.install(system);verify(ms,'public_physical_relay_candidate','install.<locals>.execute',C.ROOT/'public_physical_relay_candidate.py')
            for branch in ('nontraffic','closed','traffic','ambiguous'):
                p,obs=T.fixture(system,ambiguous=branch=='ambiguous');meters.append(p)
                if branch=='nontraffic':p.alias='Nav'
                if branch=='closed':p.phis=dict(p.phis,weighted=1e30)
                snapshot=copy.deepcopy(obs);rng=torch.get_rng_state().clone();outputs=[]
                for algorithm in (S.PARENT,S.PROPOSAL):
                    p.active_algorithm=algorithm;outputs.append(ms['episode'].execute(p,obs,dict(BASE=7711,ALT=7712,SELECTION=7713),'V12',False,7))
                    assert equal(obs,snapshot) and torch.equal(rng,torch.get_rng_state()) and not hasattr(p,S.SCOPE)
                pd=outputs[0][1];nd=outputs[1][1];note=nd[S.FIELD]
                assert equal(T.science(pd['candidates']),T.science(nd['candidates']))
                assert equal(pd.get('request_coverage'),nd.get('request_coverage'))
                assert sum(c['iterations'] for c in nd['candidates'])==(0 if branch=='closed' else 20)
                assert note['actual_t']==7 and note['extra_B']==0
                if branch!='traffic':assert equal(outputs[0][0],outputs[1][0]) and not note['changed'] and note['extra_F']==0
                checks.append(system+'_'+branch+'_EXACT_CONSTRUCTION_RNG_TIME_SINGLE_DELIVERY')
            p,obs=T.fixture(system);meters.append(p);p.active_algorithm=S.PROPOSAL
            with patch.object(S,'choose',side_effect=ValueError('INJECTED')):
                try:ms['episode'].execute(p,obs,dict(BASE=7711,ALT=7712,SELECTION=7713),'V12',False,7)
                except ValueError as e:assert str(e)=='INJECTED'
                else:raise AssertionError('MISSING_EXCEPTION')
            assert p.active_algorithm==S.PROPOSAL and not hasattr(p,S.SCOPE)
            checks.append(system+'_EXCEPTION_RESTORE')


        p,obs=T.fixture('RIAL');meters.append(p);L=p.layout
        class RelayNet(torch.nn.Module):
            def forward(self,x):
                q=x.new_full((8,),-100.);receiver1=x[21]

                z=x[L.physical+2*L.message+1]
                q[0]=receiver1*(-z)+(1-receiver1)*(-2)
                q[1]=receiver1*z+(1-receiver1)*2
                return q
        p.native.Q_1=RelayNet().eval().requires_grad_(False)
        for v in obs.values():v[L.physical:]=-1
        normal={a:(0 if i==1 else 1,0) for i,a in enumerate(p.agents)}
        qs=np.stack([p.native.get_action_logits(obs[a]).detach().numpy() for a in p.agents])
        point=obs['d'].copy();point[L.physical]+=.25
        cs=[]
        for message in (0,1):
            acts=dict(normal);acts['d']=(1,message)
            cs.append(dict(receiver='d',slot=0,point=point.copy(),norm=.25,actions=acts))
        d=dict(chosen=0,candidates=cs,merge=False,two_choice=True,q=qs)
        saved=copy.deepcopy(d);chosen,n=S.choose(p,obs,normal,d)
        assert chosen==1 and n['current_collisions']==[0,0] and n['relay_collisions']==[0,1]
        assert n['extra_F']<=10 and n['extra_B']==0 and equal(d,saved)
        assert all(cs[k]['actions']['b'][0]==0 for k in (0,1)) and n['virtual_joints'][1][1]%2==1
        checks.append('RELAY_COLLISION_CHOICE_NEVER_DELIVERS_VIRTUAL_ACTIONS')
        same=copy.deepcopy(d);same['candidates'][1]['actions']=dict(same['candidates'][0]['actions'])
        chosen,n=S.choose(p,obs,normal,same);assert chosen==0 and n['extra_F']==0
        checks.append('IDENTICAL_PAYLOAD_EXACT_PARENT_WITHOUT_QUERIES')
        collision=copy.deepcopy(d);collision['candidates'][1]['actions']['b']=(1,0)
        chosen,n=S.choose(p,obs,normal,collision);assert chosen==1 and n['current_collisions']==[0,1] and n['extra_F']==0
        checks.append('CURRENT_COLLISION_STRICT_PRIORITY_WITHOUT_RELAY_QUERIES')
        result=dict(status='PASS',checks=checks,sources=sources,synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),
                    real_model_queries=0,environment_queries=0,seconds=time.perf_counter()-start,utc=C.utc())
        C.atomic(OUT/'SCOPE_TEST.json',result);print('PUBLIC_PHYSICAL_RELAY_SCOPE_PASS',len(checks))
    except BaseException as error:
        failure=OUT/f'SCOPE_FAILURE_{len(list(OUT.glob("SCOPE_FAILURE*.json"))):03d}.json'
        C.atomic(failure,dict(error=repr(error),checks=checks,sources=sources,
            synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),real_model_queries=0,environment_queries=0,seconds=time.perf_counter()-start));raise
if __name__=='__main__':main()
