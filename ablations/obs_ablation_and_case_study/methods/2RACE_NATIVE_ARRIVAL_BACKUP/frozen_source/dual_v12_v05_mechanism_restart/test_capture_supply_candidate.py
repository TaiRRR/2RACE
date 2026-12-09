import copy,hashlib,importlib,time,traceback
from collections import Counter
from unittest.mock import patch
import numpy as np
import torch
import context as C
import capture_supply_candidate as S
import test_cold_nearest_target_margin as T
from test_public_capture_consistency import views,reward
from frozen_rial_v12.runtime import equal
from dispatch_guard import verify
OUT=C.ROOT/'diagnostics/PUBLIC_CAPTURE_REQUEST_PRIORITY/revision_001/REGISTERED_SCOPE'

def fixture(system,branch):
    p,_=T.public_fixture(system,warm=True)
    native=importlib.import_module(('frozen_v12' if system=='OBS' else 'frozen_rial_v12')+'.native')
    message=27 if system=='OBS' else 2;width=27+3*message
    L=native.Layout(width,27,message,3,6,60) if system=='OBS' else native.Layout(width,27,message,3,6,24,60)
    p.layout=L;p.agents=tuple('abc');p.alias='PP-D' if branch=='outside' else 'PP-O'
    p.native.env_action_space=6;p.native.msg_space=message
    p.phis=dict(p.phis,weighted=1e30 if branch=='closed' else -1.)
    class Net(torch.nn.Module):
        def forward(self,x):
            K=6 if system=='OBS' else 24;z=x[27]
            if branch=='cold':q=torch.arange(K,dtype=x.dtype,device=x.device)+0*x.sum()
            else:
                q=x.new_full((K,),-100.);q[0]=0*z;q[2]=-.7+4*z
                if branch!='no_catch_supply':q[5]=-.2+2*z
            return (q,x[:message]) if system=='OBS' else q
    p.native.Q_1=Net().eval().requires_grad_(False);p.parameter_versions=()
    def hook(module,args,out):
        q=out[0] if isinstance(out,tuple) else out;p.meter.add('synthetic_F_calls')
        if q.requires_grad:q.register_hook(lambda grad:p.meter.add('synthetic_B_calls'))
    p.native.Q_1.register_forward_hook(hook)
    physical=views([(0,0),(3,3),(7,7)],[])
    obs={a:np.concatenate((v,np.zeros(3*message,np.float32))) for a,v in zip(p.agents,physical)}
    return p,obs

def science(value):
    if isinstance(value,dict):return {k:science(v) for k,v in value.items() if k!=S.FIELD and 'seconds' not in k}
    if isinstance(value,(list,tuple)):return [science(v) for v in value]
    return value

def main():
    began=time.perf_counter();assert not (OUT/'SCOPE_TEST.json').exists()
    C.inherited.initialize_cpu();checks=[];meters=[]
    sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in
        ('capture_supply_candidate.py','public_capture_request_priority.py','public_capture_consistency.py','test_capture_supply_candidate.py')}
    try:


        for pred,prey,normal in (
            ([(0,0),(3,3),(7,7)],[],[0,0,0]),
            ([(2,2),(2,3),(6,6)],[(2,2)]*6,[5,5,0]),
            ([(0,7),(1,7),(6,6)],[(0,7),(1,7)],[5,5,5])):
            pool=[dict(receiver_index=i,target=j,slot=0,locally_eligible=True)
                  for i in range(3) for j in range(6) if j!=normal[i]]
            ranked,note=S.core.prioritize(pool,views(pred,prey),normal)
            assert sorted(map(S.identity,pool))==sorted(map(S.identity,ranked))
            scores={tuple(n['identity']):n for n in note['request_scores']}
            for r in ranked:
                n=scores[S.identity(r)];a=normal.copy();a[r['receiver_index']]=r['target']
                actual=2*(reward(pred,prey,a)-reward(pred,prey,normal));lo,hi=n['desired_minus_normal_twice_reward']
                assert lo<=actual<=hi
                if n['strict_current_reward_priority']:assert actual<0
            assert note['unique_catch_flip_comparisons']<=3
        checks.append('INDEPENDENT_REWARD_REQUEST_DIRECTION_AND_DOMAIN_END_POINT')
        for system in ('OBS','RIAL'):
            ms=S.install(system);verify(ms,'capture_supply_candidate','install.<locals>.execute',C.ROOT/'capture_supply_candidate.py')
            geom=importlib.import_module(('frozen_v12' if system=='OBS' else 'frozen_rial_v12')+'.boundary_geometry')
            savedrow=geom.geometry_row
            for branch in ('priority','outside','closed','cold','no_catch_supply'):
                p,obs=fixture(system,branch);meters.append(p);outputs=[];fees=[];snapshot=copy.deepcopy(obs)
                for algorithm in (S.PARENT,S.PROPOSAL):
                    p.active_algorithm=algorithm;rng=(np.random.get_state(),torch.get_rng_state().clone())
                    before=Counter(p.meter.counts)
                    outputs.append(ms['episode'].execute(p,obs,dict(BASE=7721,ALT=7722,SELECTION=7723),'V12',False,7))
                    fees.append(Counter(p.meter.counts)-before)
                    assert equal(obs,snapshot) and equal(rng[0],np.random.get_state()) and torch.equal(rng[1],torch.get_rng_state())
                    assert p.active_algorithm==algorithm and not hasattr(p,S.SCOPE) and geom.geometry_row is savedrow
                a,b=outputs[0][1],outputs[1][1];n=b[S.FIELD]
                assert n['actual_t']==7 and n['extra_F']==n['extra_B']==n['extra_random_draws']==0 and not n['count_changed']
                assert fees[0]['pgd_iterations']==fees[1]['pgd_iterations']==(0 if branch=='closed' else 20)
                assert fees[0]['synthetic_F_calls']==fees[1]['synthetic_F_calls'] and fees[0]['synthetic_B_calls']==fees[1]['synthetic_B_calls']
                if b['trigger']:assert equal(a['request_coverage']['all_target_rows'],b['request_coverage']['all_target_rows'])
                if branch=='priority':
                    assert n['changed'] and all(r['target']%6==5 for r in n['selected_requests'])
                    assert [c['iterations'] for c in b['candidates']]==[10,10]
                    assert all(c['norm']<=1. for c in b['candidates'])
                    assert not equal(outputs[0][0],outputs[1][0])
                else:assert not n['changed'] and equal(science(outputs[0]),science(outputs[1]))
                checks.append(system+'_'+branch+'_NATIVE_SCOPE_COUNT_STREAM_COST')
            p,obs=fixture(system,'priority');meters.append(p);p.active_algorithm=S.PROPOSAL
            with patch.object(S.core,'prioritize',side_effect=ValueError('INJECTED')):
                try:ms['episode'].execute(p,obs,dict(BASE=7721,ALT=7722,SELECTION=7723),'V12',False,7)
                except ValueError as e:assert str(e)=='INJECTED'
                else:raise AssertionError('MISSING_EXCEPTION')
            assert p.active_algorithm==S.PROPOSAL and not hasattr(p,S.SCOPE) and geom.geometry_row is savedrow
            checks.append(system+'_EXCEPTION_RESTORES_SCOPE_AND_GRADIENT_HOOK')
        C.atomic(OUT/'SCOPE_TEST.json',dict(status='PASS',checks=checks,sources=sources,
            synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),
            real_model_queries=0,environment_queries=0,seconds=time.perf_counter()-began,utc=C.utc()))
        print('CAPTURE_REQUEST_SCOPE_PASS',len(checks),flush=True)
    except BaseException as error:
        path=OUT/f'SCOPE_FAILURE_{len(list(OUT.glob("SCOPE_FAILURE_*.json"))):03d}.json'
        C.atomic(path,dict(error=repr(error),traceback=traceback.format_exc(),checks=checks,sources=sources,
            synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),
            real_model_queries=0,environment_queries=0,seconds=time.perf_counter()-began))
        raise

if __name__=='__main__':main()
