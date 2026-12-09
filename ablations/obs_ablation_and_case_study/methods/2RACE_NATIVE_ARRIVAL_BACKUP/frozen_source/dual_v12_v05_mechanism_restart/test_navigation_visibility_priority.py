import copy,hashlib,importlib,time,traceback
from collections import Counter
from unittest.mock import patch
import numpy as np
import torch
import context as C
import navigation_visibility_priority as S
import test_cold_nearest_target_margin as T
import public_navigation_successor_geometry as G
from frozen_rial_v12.runtime import equal
from dispatch_guard import verify
OUT=C.ROOT/'diagnostics/PUBLIC_NAVIGATION_VISIBILITY_REQUESTS'

def fixture(system,branch):
    p,_=T.public_fixture(system,warm=True)
    native=importlib.import_module(('frozen_v12' if system=='OBS' else 'frozen_rial_v12')+'.native')
    message=27 if system=='OBS' else 2;width=27+3*message
    p.layout=native.Layout(width,27,message,3,5,20) if system=='OBS' else native.Layout(width,27,message,3,5,20,20)
    p.agents=tuple('abc');p.alias='PP-O' if branch=='outside' else 'Nav'
    p.native.env_action_space=5;p.native.msg_space=message
    p.phis=dict(p.phis,weighted=1e30 if branch=='closed' else -1.)
    class Net(torch.nn.Module):
        def forward(self,x):
            K=5 if system=='OBS' else 20
            if branch=='cold':q=torch.arange(K,dtype=x.dtype,device=x.device)+0*x.sum()
            else:
                critical=(x[(2*3+2)*3+1]+1)/2;z=x[27]
                q=x.new_full((K,),-100.);q[1]=0*x.sum();q[0]=-.8+.2*critical+2*z;q[2]=-.1+2*z;q[3]=-.2+2*z
            return (q,x[:message]) if system=='OBS' else q
    p.native.Q_1=Net().eval().requires_grad_(False);p.parameter_versions=()
    def hook(module,args,out):
        q=out[0] if isinstance(out,tuple) else out;p.meter.add('synthetic_F_calls')
        if q.requires_grad:q.register_hook(lambda grad:p.meter.add('synthetic_B_calls'))
    p.native.Q_1.register_forward_hook(hook)
    state=(12,(7,14,28)) if branch!='all_goal' else (12,(14,14,14))
    obs={a:np.concatenate((v,np.zeros(3*message,np.float32))) for a,v in zip(p.agents,G.observations(state))}
    return p,obs

def science(value):
    if isinstance(value,dict):return {k:science(v) for k,v in value.items() if k!=S.FIELD and 'seconds' not in k}
    if isinstance(value,(list,tuple)):return [science(v) for v in value]
    return value

def main():
    start=time.perf_counter();assert not (OUT/'SCOPE_TEST.json').exists();C.inherited.initialize_cpu();checks=[];meters=[]
    names=('navigation_visibility_priority.py','public_navigation_visibility_requests.py','public_navigation_visibility.py','public_navigation_belief.py','test_navigation_visibility_priority.py')
    sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in names}
    try:
        for system in ('OBS','RIAL'):
            ms=S.install(system);verify(ms,'navigation_visibility_priority','install.<locals>.execute',C.ROOT/'navigation_visibility_priority.py')
            prefix='frozen_v12' if system=='OBS' else 'frozen_rial_v12';geom=importlib.import_module(prefix+'.boundary_geometry');savedrow=geom.geometry_row
            for branch in ('priority','outside','closed','all_goal','cold'):
                p,obs=fixture(system,branch);meters.append(p);outputs=[];fees=[];snap=copy.deepcopy(obs)
                for alg in (S.PARENT,S.PROPOSAL):
                    p.active_algorithm=alg;rng=(np.random.get_state(),torch.get_rng_state().clone());before=Counter(p.meter.counts)
                    outputs.append(ms['episode'].execute(p,obs,dict(BASE=7721,ALT=7722,SELECTION=7723),'V12',False,0));fees.append(Counter(p.meter.counts)-before)
                    assert equal(obs,snap) and equal(rng[0],np.random.get_state()) and torch.equal(rng[1],torch.get_rng_state())
                    assert p.active_algorithm==alg and not hasattr(p,S.SCOPE) and geom.geometry_row is savedrow
                a,b=outputs[0][1],outputs[1][1];n=b[S.FIELD]
                assert n['actual_t']==0 and n['extra_F']==n['extra_B']==n['extra_random_draws']==0 and not n['count_changed']
                assert fees[0]['pgd_iterations']==fees[1]['pgd_iterations']==(0 if branch=='closed' else 20)
                assert fees[0]['synthetic_F_calls']==fees[1]['synthetic_F_calls'] and fees[0]['synthetic_B_calls']==fees[1]['synthetic_B_calls']
                assert len(a['candidates'])==len(b['candidates'])
                if b['trigger']:assert equal(a['request_coverage']['all_target_rows'],b['request_coverage']['all_target_rows'])
                if branch=='priority':
                    assert n['changed'] and n['selected_requests'][0]['receiver_index']==0 and n['selected_requests'][0]['target']%5==0
                    assert [c['iterations'] for c in b['candidates']]==[10,10]
                    assert all(c['norm']<=1. for c in b['candidates'])
                else:assert not n['changed'] and equal(science(outputs[0]),science(outputs[1]))
                if branch!='outside':assert getattr(p,S.MEMORY).next_t==1 and not getattr(p,S.MEMORY).observed
                checks.append(system+'_'+branch+'_SCOPE_HISTORY_TIME_COUNT_STREAM')
            p,obs=fixture(system,'priority');meters.append(p);p.active_algorithm=S.PROPOSAL
            with patch.object(S.core,'prioritize',side_effect=ValueError('INJECTED')):
                try:ms['episode'].execute(p,obs,dict(BASE=7721,ALT=7722,SELECTION=7723),'V12',False,0)
                except ValueError as e:assert str(e)=='INJECTED'
                else:raise AssertionError('MISSING_EXCEPTION')
            assert p.active_algorithm==S.PROPOSAL and not hasattr(p,S.SCOPE) and not hasattr(p,S.MEMORY) and geom.geometry_row is savedrow
            checks.append(system+'_EXCEPTION_RESTORES_SCOPE_WITHOUT_HISTORY_COMMIT')
        C.atomic(OUT/'SCOPE_TEST.json',dict(status='PASS',checks=checks,sources=sources,synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),real_model_queries=0,environment_queries=0,seconds=time.perf_counter()-start,utc=C.utc()))
        print('NAV_VISIBILITY_SCOPE_PASS',len(checks))
    except BaseException as e:
        C.atomic(OUT/f'SCOPE_FAILURE_{len(list(OUT.glob("SCOPE_FAILURE_*.json"))):03d}.json',dict(error=repr(e),traceback=traceback.format_exc(),checks=checks,sources=sources,
            synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),real_model_queries=0,environment_queries=0,seconds=time.perf_counter()-start));raise
if __name__=='__main__':main()
