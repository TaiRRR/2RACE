import copy,hashlib,importlib,time
from collections import Counter
from unittest.mock import patch
import numpy as np
import torch
import context as C
import public_conflict_second as S
import test_cold_nearest_target_margin as T
import test_cold_global_nearest_margin as R29
from test_public_traffic_conflict import views
from frozen_rial_v12.runtime import equal
from dispatch_guard import verify

OUT=C.ROOT/'diagnostics/PUBLIC_CONFLICT_SECOND'
def science(x):
    if isinstance(x,dict):return {k:science(v) for k,v in x.items() if k!=S.FIELD and 'seconds' not in k}
    if isinstance(x,(list,tuple)):return [science(v) for v in x]
    return x

def fixture(system,ambiguous=False,no_opportunity=False):
    p,_=T.public_fixture(system,warm=True)
    native=importlib.import_module(('frozen_v12' if system=='OBS' else 'frozen_rial_v12')+'.native')
    message=126 if system=='OBS' else 2;width=126+5*message
    L=native.Layout(width,126,message,5,2,20) if system=='OBS' else native.Layout(width,126,message,5,2,8,20)
    p.layout=L;p.agents=tuple('abcde');p.alias='TJ-S';p.native.env_action_space=2;p.native.msg_space=message
    class Net(torch.nn.Module):
        def forward(self,x):
            z=x[L.physical];a=x[20];b=x[21];inactive=1-a-b
            q=x.new_full((2 if system=='OBS' else 8,),-100.)
            q[0]=a*2+b*(-1+4*z)+inactive*2
            q[1]=a*(-1+.1*z+4*z*z)+b*2+inactive*(-3+8*z if system=='OBS' else -100.)
            if system=='RIAL':q[2]=(a+b)*(-100.)+inactive*(-3+8*z)
            return (q,x[:message]) if system=='OBS' else q
    net=Net().eval().requires_grad_(False);p.native.Q_1=net;p.parameter_versions=();p.phis=dict(p.phis,weighted=-1.)
    def hook(mod,args,out):
        q=out[0] if isinstance(out,tuple) else out;p.meter.add('synthetic_F_calls')
        if q.requires_grad:q.register_hook(lambda v:p.meter.add('synthetic_B_calls'))
    net.register_forward_hook(hook)
    phys=views('TJ-S',[(0,0 if no_opportunity else 2),(1,2),None,None,None])
    if ambiguous:phys[0][9*5+4*2+1]=1
    obs={a:np.concatenate((v,np.zeros(5*message,np.float32))) for a,v in zip(p.agents,phys)}
    return p,obs

def main():
    OUT.mkdir(parents=True,exist_ok=True);S.need(not (OUT/'SCOPE_TEST.json').exists(),'PRESERVE_SCOPE_RECEIPT')
    C.inherited.initialize_cpu();started=time.perf_counter();checks=[];meters=[]
    sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in ('public_conflict_second.py','public_conflict_second_core.py','public_traffic_conflict.py','test_public_conflict_second.py')}
    try:
        for system in ('OBS','RIAL'):
            ms=S.install(system);verify(ms,'public_conflict_second','install.<locals>.execute',C.ROOT/'public_conflict_second.py')
            pair=importlib.import_module(('frozen_v12' if system=='OBS' else 'frozen_rial_v12')+'.request_coverage')
            geom=importlib.import_module(pair.__package__+'.boundary_geometry');row_fn=geom.geometry_row;geometry=pair.select_geometry
            seeds=dict(BASE=7721,ALT=7722,SELECTION=7723)
            for branch in ('nontraffic','closed','cold','ambiguous','no_opportunity','nonlocal_response'):
                p,obs=R29.fixture(system) if branch=='cold' else fixture(system,ambiguous=branch=='ambiguous',no_opportunity=branch=='no_opportunity')
                if branch in ('cold','nontraffic'):p.alias='Nav'
                if branch=='closed':p.phis=dict(p.phis,weighted=1e30)
                meters.append(p);outputs=[];fees=[]
                for algorithm in (S.PARENT,S.PROPOSAL):
                    p.active_algorithm=algorithm;before=Counter(p.meter.counts);snapshot=copy.deepcopy(obs);rng=torch.get_rng_state().clone()
                    outputs.append(ms['episode'].execute(p,obs,seeds,'V12',False,7));fees.append(Counter(p.meter.counts)-before)
                    assert equal(snapshot,obs) and torch.equal(rng,torch.get_rng_state())
                    assert not hasattr(p,S.SCOPE) and geom.geometry_row is row_fn and pair.select_geometry is geometry
                parent=outputs[0][1];child=outputs[1][1];note=child[S.FIELD]
                assert note['actual_t']==7 and note['extra_F']==note['extra_B']==note['extra_random_draws']==0
                for key in ('pgd_iterations','synthetic_B_calls','boundary_F_calls','boundary_B_calls'):
                    assert fees[0][key]==fees[1][key],(branch,key,fees)
                assert fees[1]['pgd_iterations']==(0 if branch=='closed' else 20)
                if branch!='nonlocal_response':
                    assert not note['changed'] and equal(science(outputs[0]),science(outputs[1]))
                    assert fees[0]['synthetic_F_calls']==fees[1]['synthetic_F_calls']
                else:
                    assert note['changed'] and note['selected_requests'][0]==note['original_requests'][0]
                    selected=note['selected_requests'][1];assert selected['receiver_index']==0 and selected['target']==1 and not selected['locally_eligible'] and selected['distance']>=1
                    assert equal(parent['candidates'][0]['raw'],child['candidates'][0]['raw']) and equal(parent['candidates'][0]['signature'],child['candidates'][0]['signature'])
                    assert [c['iterations'] for c in child['candidates']]==[10,10]
                    assert child['candidates'][1]['signature']['response']['env_actions'][0]==1
                    assert not equal(parent['candidates'][1]['signature'],child['candidates'][1]['signature'])
                    assert child['request_coverage']['local_eligibility_claim'] is False
                    checks.append(system+'_NONLOCAL_INPUT_NATIVE_FULL_RESPONSE_AND_FIRST_EXACT')
                if parent['trigger']:assert equal(parent['request_coverage']['all_target_rows'],child['request_coverage']['all_target_rows'])
                for c in child['candidates']:assert c['norm']<=1
                checks.append(system+'_'+branch+'_SCOPE_COUNT_BUDGET_RNG')
            p,obs=fixture(system);meters.append(p);p.active_algorithm=S.PROPOSAL
            with patch.object(S.core,'choose',side_effect=ValueError('INJECTED')):
                try:ms['episode'].execute(p,obs,seeds,'V12',False,7)
                except ValueError as e:assert str(e)=='INJECTED'
                else:raise AssertionError('EXCEPTION_NOT_PROPAGATED')
            assert p.active_algorithm==S.PROPOSAL and not hasattr(p,S.SCOPE) and geom.geometry_row is row_fn and pair.select_geometry is geometry
            checks.append(system+'_EXCEPTION_RESTORE')
    except BaseException as error:
        C.atomic(OUT/'SCOPE_FAILURE.json',dict(error=repr(error),checks=checks,sources=sources,costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),
            real_model_queries=0,environment_queries=0,seconds=time.perf_counter()-started));raise
    C.atomic(OUT/'SCOPE_TEST.json',dict(status='PASS',checks=checks,sources=sources,costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),
        real_model_queries=0,environment_queries=0,seconds=time.perf_counter()-started,utc=C.utc()))
    print('PUBLIC_CONFLICT_SECOND_SCOPE_PASS',len(checks))
if __name__=='__main__':main()
