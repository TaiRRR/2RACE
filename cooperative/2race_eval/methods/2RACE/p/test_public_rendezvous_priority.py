import copy,hashlib,importlib,time
from collections import Counter
from unittest.mock import patch
import numpy as np
import torch
import context as C
import public_rendezvous_priority as S
import public_traffic_transition as P
import test_cold_nearest_target_margin as T
import test_navigation_progress_priority as N
from frozen_rial_v12.runtime import equal
from dispatch_guard import verify
OUT=C.ROOT/'diagnostics/PUBLIC_RENDEZVOUS_REQUESTS'
def science(x):
    if isinstance(x,dict):return {k:science(v) for k,v in x.items() if k!=S.FIELD and 'seconds' not in k}
    if isinstance(x,(list,tuple)):return [science(v) for v in x]
    return x
def fixture(system,branch):
    if branch=='Nav':return N.fixture(system,'priority')
    p,_=T.public_fixture(system,warm=True);native=importlib.import_module(('frozen_v12' if system=='OBS' else 'frozen_rial_v12')+'.native')
    physical=126;message=126 if system=='OBS' else 2;width=physical+5*message
    L=native.Layout(width,physical,message,5,2,20) if system=='OBS' else native.Layout(width,physical,message,5,2,8,20)
    p.layout=L;p.agents=tuple('abcde');p.alias='TJ-S';p.native.env_action_space=2;p.native.msg_space=message;p.phis=dict(p.phis,weighted=1e30 if branch=='closed' else -1.)
    class Net(torch.nn.Module):
        def forward(self,x):
            K=2 if system=='OBS' else 8
            if branch=='cold':q=torch.arange(K,dtype=x.dtype,device=x.device)+0*x.sum()
            else:
                leading=x[9*5+4*2+1];z=x[physical]
                q=x.new_full((K,),-100.);q[1]=0.;q[0]=-1.+.8*leading+2*z
                if K==8:q[2]=-.8+.5*leading+2*z
            return (q,x[:message]) if system=='OBS' else q
    p.native.Q_1=Net().eval().requires_grad_(False);p.parameter_versions=()
    def hook(m,a,o):
        q=o[0] if isinstance(o,tuple) else o;p.meter.add('synthetic_F_calls')
        if q.requires_grad:q.register_hook(lambda g:p.meter.add('synthetic_B_calls'))
    p.native.Q_1.register_forward_hook(hook)
    states=[(0,1),(1,2),None,None,None]
    if branch=='equal':states=[(0,1),(1,1),None,None,None]
    if branch=='isolated':states=[(0,1),None,None,None,None]
    views=P.observations('TJ-S',states)
    if branch=='ambiguous':views[0][9*5+4*2+1]=1
    return p,{a:np.concatenate((v,np.zeros(5*message,np.float32))) for a,v in zip(p.agents,views)}
def main():
    start=time.perf_counter();assert not (OUT/'SCOPE_TEST.json').exists();C.inherited.initialize_cpu();checks=[];meters=[]
    names=('public_rendezvous_priority.py','public_rendezvous_requests.py','public_traffic_conflict.py','test_public_rendezvous_priority.py')
    sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in names}
    try:
        for system in ('OBS','RIAL'):
            ms=S.install(system);verify(ms,'public_rendezvous_priority','install.<locals>.execute',C.ROOT/'public_rendezvous_priority.py')
            geom=importlib.import_module(('frozen_v12' if system=='OBS' else 'frozen_rial_v12')+'.boundary_geometry');savedrow=geom.geometry_row
            for branch in ('priority','Nav','closed','cold','equal','isolated','ambiguous'):
                p,obs=fixture(system,branch);meters.append(p);outputs=[];fees=[];snap=copy.deepcopy(obs)
                for alg in (S.PARENT,S.PROPOSAL):
                    p.active_algorithm=alg;before=Counter(p.meter.counts);rng=(np.random.get_state(),torch.get_rng_state().clone())
                    outputs.append(ms['episode'].execute(p,obs,dict(BASE=7721,ALT=7722,SELECTION=7723),'V12',False,7));fees.append(Counter(p.meter.counts)-before)
                    assert equal(obs,snap) and equal(rng[0],np.random.get_state()) and torch.equal(rng[1],torch.get_rng_state())
                    assert p.active_algorithm==alg and not hasattr(p,S.SCOPE) and geom.geometry_row is savedrow
                a,b=outputs[0][1],outputs[1][1];note=b[S.FIELD]
                assert note['actual_t']==7 and not note['count_changed'] and note['extra_F']==note['extra_B']==note['extra_random_draws']==0
                assert fees[0]['pgd_iterations']==fees[1]['pgd_iterations']==(0 if branch=='closed' else 20)
                assert fees[0]['synthetic_B_calls']==fees[1]['synthetic_B_calls']
                if b['trigger']:assert equal(a['request_coverage']['all_target_rows'],b['request_coverage']['all_target_rows'])
                if branch=='priority':
                    assert note['changed'] and any(r['receiver_index']==1 for r in note['selected_requests'])
                    assert len(a['candidates'])==len(b['candidates'])==2 and all(c['norm']<=1 for c in b['candidates'])
                else:assert not note['changed'] and equal(science(outputs[0]),science(outputs[1]))

                cache={a:np.zeros(p.layout.message,np.float32) for a in p.agents};before=Counter(p.meter.counts)
                compact=ms['episode'].compact_step(p,obs,cache,outputs[1][0],b,7,0.,False,False,{}, {})
                assert Counter(p.meter.counts)==before and equal(compact[S.FIELD],note)
                for field in ('navigation_arrival_choice','navigation_progress_priority','public_physical_relay'):assert field in compact
                checks.append(system+'_'+branch+'_DISPATCH_COUNT_STREAM_KERNEL_INHERITED_COMPACT')
            p,obs=fixture(system,'priority');meters.append(p);p.active_algorithm=S.PROPOSAL
            with patch.object(S.core,'prioritize',side_effect=ValueError('INJECTED')):
                try:ms['episode'].execute(p,obs,dict(BASE=7721,ALT=7722,SELECTION=7723),'V12',False,7)
                except ValueError as e:assert str(e)=='INJECTED'
                else:raise AssertionError('MISSING_EXCEPTION')
            assert p.active_algorithm==S.PROPOSAL and not hasattr(p,S.SCOPE) and geom.geometry_row is savedrow
            checks.append(system+'_EXCEPTION_RESTORES_ALL_SCOPES')
        C.atomic(OUT/'SCOPE_TEST.json',dict(status='PASS',checks=checks,sources=sources,synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),real_model_queries=0,environment_queries=0,seconds=time.perf_counter()-start,utc=C.utc()))
        print('RENDEZVOUS_PRODUCTION_SCOPE_PASS',len(checks))
    except BaseException as error:
        import traceback
        C.atomic(OUT/f'SCOPE_FAILURE_{len(list(OUT.glob("SCOPE_FAILURE_*.json"))):03d}.json',dict(error=repr(error),traceback=traceback.format_exc(),checks=checks,sources=sources,synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),real_model_queries=0,environment_queries=0,seconds=time.perf_counter()-start));raise
if __name__=='__main__':main()
