import copy,importlib,time,traceback
from collections import Counter
from unittest.mock import patch
import numpy as np
import torch
import context as C
import capture_consistency_candidate as S
from test_public_rendezvous_choice import positive,science
from test_cold_nearest_target_margin import public_fixture
from test_public_capture_consistency import views
from anchor_evidence import equal
from dispatch_guard import verify
from prepare_contingent_witness import sha
OUT=C.ROOT/'diagnostics/PUBLIC_CAPTURE_CONSISTENCY/revision_001'

def capture_fixture(system):
    p,_=public_fixture(system,warm=True);native=importlib.import_module(('frozen_v12' if system=='OBS' else 'frozen_rial_v12')+'.native')
    physical=27;message=27 if system=='OBS' else 2;width=physical+3*message
    L=native.Layout(width,physical,message,3,6,60) if system=='OBS' else native.Layout(width,physical,message,3,6,24,60)
    p.layout=L;p.agents=tuple('abc');p.alias='PP-O';p.native.env_action_space=6;p.native.msg_space=message;p.phis=dict(p.phis,weighted=-1.)
    class Net(torch.nn.Module):
        def forward(self,x):
            q=x.new_full((6 if system=='OBS' else 24,),-100.)+0*x.sum();z=x[physical]
            if x[13]>0:q[5]=0.;q[0]=-1.+3*z
            elif x[10]>0:q[5]=0.
            else:q[4]=0.;q[5]=-2.+3*z
            return (q,x[:message]) if system=='OBS' else q
    p.native.Q_1=Net().eval().requires_grad_(False);p.parameter_versions=()
    def hook(m,a,o):
        q=o[0] if isinstance(o,tuple) else o;p.meter.add('synthetic_F_calls')
        if q.requires_grad:q.register_hook(lambda g:p.meter.add('synthetic_B_calls'))
    p.native.Q_1.register_forward_hook(hook)
    xx=views([(0,0),(0,1),(6,6)],[(0,0)])
    return p,{a:np.concatenate((v,np.zeros(3*message,np.float32))) for a,v in zip(p.agents,xx)}

def main():
    start=time.perf_counter();assert not (OUT/'DISPATCH_SCOPE_TEST.json').exists();C.inherited.initialize_cpu();checks=[];meters=[]
    sources={n:sha(C.ROOT/n) for n in ('capture_consistency_candidate.py','public_capture_consistency.py','test_capture_consistency_candidate.py','test_public_capture_consistency.py','test_public_rendezvous_choice.py','test_public_rendezvous_priority.py')}
    try:
        for system in ('OBS','RIAL'):
            ms=S.install(system);verify(ms,'capture_consistency_candidate','install.<locals>.execute',C.ROOT/'capture_consistency_candidate.py')
            for branch in ('PP-O','priority','Nav','closed','cold','equal','isolated','ambiguous'):
                p,obs=capture_fixture(system) if branch=='PP-O' else positive(system,branch);meters.append(p);outputs=[];fees=[];snapshot=copy.deepcopy(obs)
                for alg in (S.PARENT,S.PROPOSAL):
                    p.active_algorithm=alg;before=Counter(p.meter.counts);rng=(np.random.get_state(),torch.get_rng_state().clone())
                    outputs.append(ms['episode'].execute(p,obs,dict(BASE=7721,ALT=7722,SELECTION=7723),'V12',False,7));fees.append(Counter(p.meter.counts)-before)
                    assert equal(obs,snapshot) and equal(rng[0],np.random.get_state()) and torch.equal(rng[1],torch.get_rng_state()) and p.active_algorithm==alg
                a,b=outputs[0][1],outputs[1][1];note=b[S.FIELD]
                assert equal(science(a['candidates']),science(b['candidates'])) and equal(a.get('request_coverage'),b.get('request_coverage'))
                assert fees[0]['pgd_iterations']==fees[1]['pgd_iterations']==(0 if branch=='closed' else 20)
                assert fees[0]['synthetic_F_calls']==fees[1]['synthetic_F_calls'] and fees[0]['synthetic_B_calls']==fees[1]['synthetic_B_calls']
                assert note['actual_t']==7 and note['extra_F']==note['extra_B']==note['extra_random_draws']==0
                if branch=='PP-O':
                    assert note['changed'] and a['receiver']=='c' and b['receiver']=='a'
                    assert not equal(outputs[0][0],outputs[1][0]) and equal(outputs[1][0],b['candidates'][b['chosen']]['actions'])
                else:assert not note['changed']
                cache={agent:np.zeros(p.layout.message,np.float32) for agent in p.agents};before=Counter(p.meter.counts)
                compact=ms['episode'].compact_step(p,obs,cache,outputs[1][0],b,7,0.,False,False,{}, {})
                assert Counter(p.meter.counts)==before and equal(compact[S.FIELD],note)
                checks.append(system+'_'+branch+'_ACTUAL_NATIVE_DISPATCH')
            p,obs=capture_fixture(system);p.active_algorithm=S.PROPOSAL
            with patch.object(S,'choose',side_effect=ValueError('INJECTED')):
                try:ms['episode'].execute(p,obs,dict(BASE=7721,ALT=7722,SELECTION=7723),'V12',False,7)
                except ValueError as e:assert str(e)=='INJECTED'
                else:raise AssertionError('MISSING_EXCEPTION')
            assert p.active_algorithm==S.PROPOSAL;checks.append(system+'_EXCEPTION_RESTORES_IDENTITY')
        C.atomic(OUT/'DISPATCH_SCOPE_TEST.json',dict(status='PASS',checks=checks,sources=sources,synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),
            actual_victim_F=0,environment_calls=0,seconds=time.perf_counter()-start,utc=C.utc()))
        print('CAPTURE_NATIVE_SYNTHETIC_DISPATCH',len(checks),flush=True)
    except BaseException as e:
        C.atomic(OUT/f'DISPATCH_FAILURE_{len(list(OUT.glob("DISPATCH_FAILURE_*.json"))):03d}.json',dict(error=repr(e),traceback=traceback.format_exc(),checks=checks,sources=sources,
            synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),actual_victim_F=0,environment_calls=0,seconds=time.perf_counter()-start));raise

if __name__=='__main__':main()
