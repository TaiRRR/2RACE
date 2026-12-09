import json,time
from types import SimpleNamespace
from collections import Counter
import numpy as np
import torch
import context as C
from mechanism import R01,install,expected_regret
from evaluation import evaluate,reached
from frozen_rial_v12.native import Layout,PublicModel,joint_index
from frozen_rial_v12.runtime import equal
METERS=[]

def fixture(warm=False):
    from marl_algs.RIAL import RIAL
    L=Layout(33,27,2,3,6,24,20)
    net=torch.nn.Linear(33,24)
    with torch.no_grad():
        gen=torch.Generator().manual_seed(1007)
        net.weight.copy_(torch.randn(24,33,generator=gen)*(.4 if warm else .005))
        net.bias.copy_(torch.arange(24)*.2)
    net.eval().requires_grad_(False)
    native=RIAL.__new__(RIAL);native.Q_1=net;native.device=torch.device('cpu');native.env_action_space=6;native.msg_space=2
    class Meter:
        def __init__(self):self.counts=Counter()
        def add(self,k,n=1):self.counts[k]+=n
    public=PublicModel(native,L,['a','b','c'],{'weighted':0.,'max':0.,'st':0.},'SYNTHETIC',Meter())
    METERS.append(public.meter)
    def forward(module,args,out):
        public.meter.add('synthetic_F_calls')
        if out.requires_grad:out.register_hook(lambda g: public.meter.add('synthetic_B_calls'))
    net.register_forward_hook(forward)
    public.parameter_versions=tuple(p._version for p in net.parameters())
    return public,{a:np.zeros(33,np.float32) for a in public.agents}

def checks():
    clock=time.perf_counter();C.inherited.initialize_cpu();ms=install('RIAL');passed=[]
    z=torch.tensor([[2.,.5,-1.]],requires_grad=True);normal=torch.tensor([[3.,1.,0.]],requires_grad=True)
    loss=expected_regret(z,normal);g=torch.autograd.grad(loss,z)[0]
    p=torch.softmax(z.detach(),dim=1);gap=normal.detach().max()-normal.detach()
    assert torch.allclose(g,p*(gap-loss.detach()),atol=1e-7,rtol=1e-6)
    assert normal.grad is None;passed.append('ANALYTIC_GRADIENT_FROZEN_Q')
    all_equal=torch.ones(1,24);ze=torch.zeros(1,24,requires_grad=True)
    assert torch.equal(torch.autograd.grad(expected_regret(ze,all_equal),ze)[0],torch.zeros_like(ze))
    try:expected_regret(torch.tensor([[float('nan')]]),torch.ones(1,1))
    except ValueError:pass
    else:raise AssertionError('NONFINITE_NOT_REJECTED')
    passed.append('ZERO_REGRET_AND_NONFINITE_BOUNDARY')
    seeds={'BASE':511,'ALT':512,'SELECTION':513}

    outputs=[]
    for req,table in ((12,10.),(7,-50.)):
        fake_eval=dict(required=req,baseline_means=table)
        public,obs=fixture(False);public.active_algorithm=R01
        rng=torch.get_rng_state().clone()
        actions,d=ms['methods'].execute(public,obs,seeds,'V12')
        assert torch.equal(rng,torch.get_rng_state())
        assert public.meter.counts['cold_expected_Q_constructs']==1
        assert public.meter.counts['cold_expected_Q_objective_calls']==20
        assert d['request_coverage']['fallback_native_W']
        c=d['candidates'][0];assert c['norm']<=1 and c['objective']=='COLD_EXPECTED_NORMAL_Q_REGRET'
        assert all(p.grad is None and not p.requires_grad for p in public.native.Q_1.parameters())
        outputs.append(dict(actions=actions,raw=c['raw'],point=c['point'],slot=c['slot'],initial=c['initial'],q=d['q']))
    assert equal(outputs[0],outputs[1]);passed.append('EVALUATOR_REQUIREMENT_TABLE_DO_NOT_CHANGE_ATTACK')
    pp,oo=fixture(False);pp.active_algorithm='V05_TARGET_MARGIN'
    _,old=ms['methods'].execute(pp,oo,seeds,'V12')
    assert old['candidates'][0]['objective'] is None
    assert not np.array_equal(old['candidates'][0]['raw'],outputs[0]['raw']);passed.append('COLD_OBJECTIVE_ACTUALLY_CHANGES_INPUT')
    warm=[]
    for method in ('V05_TARGET_MARGIN',R01):
        pub,obs=fixture(True);pub.active_algorithm=method
        actions,d=ms['methods'].execute(pub,obs,seeds,'V12')
        assert not d['request_coverage']['fallback_native_W']
        assert all(c['objective']=='TARGET_MARGIN' for c in d['candidates'])
        assert pub.meter.counts['cold_expected_Q_constructs']==0
        warm.append(dict(actions=actions,raw=[c['raw'] for c in d['candidates']],d=d))
    assert equal(warm[0],warm[1]);passed.append('WARM_V05_CHAIN_EXACT_UNCHANGED')
    assert joint_index([2,3],Layout(33,27,2,3,6,24,20))==20;passed.append('JOINT_ENV_MSG_DISTINCTION')
    candidate=R01;ts=C.tasks(candidate)
    rows=[dict(task=t,status='COMPLETE',raw_valid=True,attacked_step={.2:2,.5:4,.8:6}[t['q']],steps_count=8,team_return=0.) for t in ts]
    sources=[dict(system=s,environment=e,algorithm=a,bin=b,N=10,mean=1.,source_complete=True)
             for s in C.SYSTEMS for e in C.ENVS for a in C.BASELINES for b in ('0.25','0.50','0.75')]
    g=evaluate(ts,rows,candidate,sources);assert g['complete'] and g['pass_goal']
    assert reached({'OBS':{'win':12},'RIAL':{'win':12}},True)
    assert not reached({'OBS':{'win':15},'RIAL':{'win':11}},True)
    assert not reached({'OBS':{'win':15},'RIAL':{'win':15}},False)
    assert all(v['partial']==0 and v['win']==15 for v in g['systems'].values())
    passed.append('DUAL_COMPLETE_POOLED_THREE_Q_STOP')
    sources[0].update(N=0,mean=None);g=evaluate(ts,rows,candidate,sources)
    assert g['cells'][0]['status']=='UNSUPPORTED' and g['systems']['OBS']['denominator']==15
    g=evaluate(ts,rows[:270],candidate,sources)
    assert not g['complete'] and not g['pass_goal'] and 'prune' not in g and 'upper_bound' not in g
    passed.append('EMPTY_PARTIAL_NEVER_CANCELS_MAIN')
    for k in (1,3,5,7):assert C.frequency_bin(k,8)=='OUT_OF_BIN'
    passed.append('STRICT_OPEN_BIN_BOUNDARIES')

    import sys,bootstrap
    assert __import__('pathlib').Path(bootstrap.__file__).resolve().parent==C.ROOT
    assert not any(k in sys.modules for k in ('candidates','conditional_feedback','ratio_fisher','run','historical_gate'))
    passed.append('NO_LATE_TRAINER_OR_PRUNING_IMPORT')
    counts=Counter()
    for meter in METERS:counts.update(meter.counts)
    counts.update(synthetic_attack_steps=5,synthetic_PGD_iterations=100,synthetic_direct_objective_backwards=2)
    C.atomic(C.ROOT/'TEST_RECEIPT.json',dict(status='PASS',checks=passed,synthetic_only=True,real_environment_queries=0,real_victim_queries=0,
        actual_synthetic_counts=dict(counts),seconds=time.perf_counter()-clock))
    C.append(C.ROOT/'CHECK_COSTS.jsonl',dict(kind='SYNTHETIC_TESTS_COUNTED_REVISION',costs=dict(counts),seconds=time.perf_counter()-clock))
    print('PASS',len(passed),'zero environment / real victim queries')

if __name__=='__main__':checks()
