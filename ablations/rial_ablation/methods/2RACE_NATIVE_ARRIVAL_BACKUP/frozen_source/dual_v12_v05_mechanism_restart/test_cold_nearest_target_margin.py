import sys
from pathlib import Path
if '--syntax-only' in sys.argv:
    import ast,hashlib,json
    root=Path(__file__).resolve().parent;out=root/'diagnostics/COLD_NEAREST_TARGET_MARGIN';out.mkdir(parents=True,exist_ok=True);sources={}
    for name in ('cold_nearest_target_margin.py','test_cold_nearest_target_margin.py'):
        data=(root/name).read_bytes();ast.parse(data.decode('utf-8'),filename=name);sources[name]=hashlib.sha256(data).hexdigest()
    (out/'AST_RECEIPT.json').write_text(json.dumps(dict(status='PASS_AST_ONLY_CORE_TEST',sources=sources,model_queries=0,environment_queries=0),indent=2),encoding='utf-8')
    print('NEAREST_TARGET_CORE_TEST_AST_PASS');raise SystemExit(0)

import copy,hashlib,importlib,inspect,time
from collections import Counter
from unittest.mock import patch
import numpy as np
import torch
import context as C
import cold_nearest_target_margin as S
from test_restart import fixture
from cold_second_receiver_diagnostic import obs_fixture
from frozen_rial_v12.runtime import equal,plain
from dispatch_guard import verify

ROOT=C.ROOT/'diagnostics/COLD_NEAREST_TARGET_MARGIN'


def public_fixture(system,warm=False,none=False):
    p,obs=obs_fixture() if system=='OBS' else fixture(warm);linear=p.native.Q_1.linear if system=='OBS' else p.native.Q_1
    if warm:
        if system=='OBS':
            with torch.no_grad():linear.weight.mul_(100.)
    else:
        with torch.no_grad():
            linear.weight.zero_();linear.bias.copy_(torch.arange(linear.bias.numel())*2.)
            if none:
                linear.bias.copy_(-torch.arange(linear.bias.numel(),dtype=torch.float32));linear.bias[1]=0.;linear.weight[1,p.layout.physical]=.1
            else:
                linear.weight[0,p.layout.physical:p.layout.physical+2]=torch.tensor([.6,.6])
                linear.weight[0,p.layout.physical+p.layout.message:p.layout.physical+2*p.layout.message]=torch.tensor([1.,0.])
                linear.weight[-2,p.layout.physical+p.layout.message]=.025
    p.parameter_versions=tuple(v._version for v in p.native.Q_1.parameters());return p,obs


def behavior(value):
    if isinstance(value,dict):return {k:behavior(v) for k,v in value.items() if k!='cold_nearest_target_margin' and 'seconds' not in k}
    if isinstance(value,(tuple,list)):return [behavior(v) for v in value]
    return value


def costs(meters,standalone):return dict(sum((Counter(p.meter.counts) for p in meters),Counter(standalone)))


def paid_sampler_kernel_and_permission(p,obs,c):
    from custom_cleverhans.utils import clip_eta
    from custom_cleverhans.fast_gradient_method import optimize_linear
    from rial_eval.rng import IsolatedRNG
    native=importlib.import_module(('frozen_v12' if hasattr(p.layout,'actions') else 'frozen_rial_v12')+'.native')
    n=c['cold_nearest_target_margin'];lo=p.layout.physical+c['slot']*p.layout.message
    center=torch.tensor(obs[c['receiver']][lo:lo+p.layout.message])[None]
    with IsolatedRNG(c['seed']).use():eta=torch.zeros_like(center).uniform_(-1.,1.)
    assert equal((center+clip_eta(eta,2,1.))[0].numpy(),c['initial'])
    f=n['first_paid'];z=torch.tensor(f['message'])[None];g=torch.tensor(f['gradient'])[None]
    expected=center+clip_eta(z+optimize_linear(g,.1,2)-center,2,1.)
    assert equal(expected[0].numpy(),n['second_paid']['message'])
    for row in (f,n['second_paid']):
        q=torch.tensor(row['logits'])[None];target=torch.tensor([c['target']],dtype=torch.long)
        assert float(S.targeted_margin(q,target))==row['objective']
        full=obs[c['receiver']].copy();full[lo:lo+p.layout.message]=row['message'];assert native.check(obs[c['receiver']],full,p.layout,c['slot'])[0]<=1.+2e-6
    point,legal=native.resolve(obs[c['receiver']],c['raw'],p.layout,c['slot'])
    assert equal(point,c['point']) and equal(legal,c['legal']) and c['norm']<=1.


def main():
    C.inherited.initialize_cpu();started=time.perf_counter();checks=[];meters=[];standalone=Counter()
    sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in ('cold_nearest_target_margin.py','test_cold_nearest_target_margin.py')}
    attempts=ROOT/'CHECKS';attempt=attempts/f'attempt_{len(list(attempts.glob("attempt_*"))):03d}'
    for name in sources:C.atomic_bytes(attempt/name,(C.ROOT/name).read_bytes())
    seeds=dict(BASE=7721,ALT=7722,SELECTION=7723)
    try:
        margin_path=Path(inspect.getsourcefile(S.targeted_margin)).resolve()
        margin_binding=dict(module=S.targeted_margin.__module__,qualname=S.targeted_margin.__qualname__,path=str(margin_path),sha256=hashlib.sha256(margin_path.read_bytes()).hexdigest())
        for system_prefix in ('frozen_v12','frozen_rial_v12'):
            assert importlib.import_module(system_prefix+'.margin_objective').targeted_margin is S.targeted_margin
        checks.append('ACTUAL_CORE_AND_OBS_RIAL_NATIVE_MARGIN_CALLABLE_SOURCE_IDENTITY')

        from perturbation_algs.PerturbCraftAlgs import PGD
        from rial_eval.rng import IsolatedRNG
        def linear(z):
            standalone['synthetic_F_calls']+=1;q=torch.stack((.5-z[:,0],2*z[:,0],z[:,0]*0.-3.),dim=1)
            if q.requires_grad:q.register_hook(lambda g:standalone.update(synthetic_B_calls=1))
            return q
        target=torch.tensor([1]);center=torch.zeros((1,1))
        with IsolatedRNG(7711).use():out=PGD(1.,norm=2,eps_iter=.1,nb_iter=20,loss_method='max').craft_perturb(linear,center,target_action=target,objective_fn=S.targeted_margin)
        assert out[0,0]>.5/3 and float(S.targeted_margin(torch.stack((.5-out[:,0],2*out[:,0],out[:,0]*0.-3.),dim=1),target).detach())==0.
        assert standalone['synthetic_F_calls']==standalone['synthetic_B_calls']==20
        checks.append('ACTUAL_NATIVE_CUSTOM_ASCENT_FIXED_TARGET20_NO_LABEL_F_TARGET_GAP_IMPROVES')
        q=torch.tensor([[0.,1.,-1.]],requires_grad=True);v=S.targeted_margin(q,target);gradient=torch.autograd.grad(v,q)[0]
        assert float(v.detach())==0. and torch.equal(gradient,torch.zeros_like(q))
        q=torch.tensor([[0.,0.,-1.]],requires_grad=True);v=S.targeted_margin(q,target);gradient=torch.autograd.grad(v,q)[0]
        assert float(v.detach())==0. and torch.equal(gradient,torch.zeros_like(q))
        for bad in (torch.tensor([[float('nan'),0.]]),torch.tensor([[float('inf'),0.]])):
            try:S.targeted_margin(bad,target)
            except ValueError:pass
            else:raise AssertionError('NONFINITE_MARGIN_Q_ACCEPTED')
        checks.append('ACTUAL_BOUND_CLAMP_STRICT_TARGET_SUCCESS_AND_EXACT_TIE_ZERO_GRADIENT')

        p,_=public_fixture('OBS');meters.append(p);q=np.array([3.,2.,1.,0.,-1.,-2.],np.float32)
        rows=[dict(receiver_index=0,target=t,slot=1,normal_regret=float(np.float32(q[0]-q[t])),gradient_L2=.25,
            distance=float(np.float32(q[0]-q[t]))/.25,locally_eligible=False) for t in range(1,6)]
        assert S.nearest_row(q,0,rows,p.layout)['target']==1
        tied=copy.deepcopy(rows);tied[1].update(gradient_L2=.5,distance=4.)
        assert S.nearest_row(q,0,tied,p.layout)['target']==1
        zeros=[dict(r,slot=0,gradient_L2=0.,distance=None) for r in rows];assert S.nearest_row(q,0,zeros,p.layout) is None
        for corrupted in ([rows[0]],rows+[rows[0]],[dict(r,gradient_L2=float('nan')) for r in rows],[dict(r,slot=3) for r in rows]):
            try:S.nearest_row(q,0,corrupted,p.layout)
            except ValueError:pass
            else:raise AssertionError('INVALID_CURRENT_PAID_ROWS_SKIPPED')
        checks.append('NEAREST_COMPLETE_POSITIVE_FINITE_ROWS_TIES_ZERO_FALLBACK_NO_DISTANCE_GATE')
        for system in ('OBS','RIAL'):
            ms=S.install(system);p,obs=public_fixture(system);meters.append(p);p.active_algorithm=S.PARENT
            rng=(np.random.get_state(),torch.get_rng_state().clone());before=Counter(p.meter.counts)
            parent_actions,parent=ms['methods'].execute(p,obs,seeds,'V12',False,7);pcost=Counter(p.meter.counts)-before
            p.active_algorithm=S.PROPOSAL
            with patch.object(S,'ENABLED',False):
                before=Counter(p.meter.counts);actions,disabled=ms['episode'].execute(p,obs,seeds,'V12',False,7)
            dcost=Counter(p.meter.counts)-before;assert equal(behavior(disabled),behavior(parent)) and equal(actions,parent_actions)
            for k in ('synthetic_F_calls','synthetic_B_calls','pgd_iterations'):assert dcost[k]==pcost[k]
            before=Counter(p.meter.counts);actions,data=ms['episode'].run_episode.__globals__['execute'](p,obs,seeds,'V12',False,7)
            paid=Counter(p.meter.counts)-before;c=data['candidates'][0];n=c['cold_nearest_target_margin']
            assert data['request_coverage']['fallback_native_W'] and n['applied'] and n['chosen_row']['distance']>1.
            assert c['receiver']==parent['selection']['native_receiver'] and c['slot']==1 and parent['candidates'][0]['slot']==0 and c['target']==0
            assert c['loss']=='max' and c['objective']=='TARGET_MARGIN' and n['observed']==20 and n['actual_t']==7
            assert equal(data['q'],parent['q']) and equal(data['selection'],parent['selection']) and equal(data['request_coverage'],parent['request_coverage'])
            assert paid['synthetic_F_calls']==pcost['synthetic_F_calls']-3 and paid['synthetic_B_calls']==pcost['synthetic_B_calls']-1
            assert paid['pgd_iterations']==20 and paid['pgd_constructs']==1 and n['constructor_normal_label_F']==0
            assert all(not v.requires_grad and v.grad is None for v in p.native.Q_1.parameters())
            paid_sampler_kernel_and_permission(p,obs,c)
            assert equal(rng[0],np.random.get_state()) and torch.equal(rng[1],torch.get_rng_state())
            checks.append(system+'_DISABLED_PARENT_EXACT_AND_REAL_COLD_TARGET_SLOT_MODULE_21F20B_20PRIMARY')


            normal,q=p.normal(obs);attack=importlib.import_module(('frozen_v12' if system=='OBS' else 'frozen_rial_v12')+'.attack')
            original=attack._cold_nearest_target_previous_constructor;p.active_algorithm=S.PARENT
            before=Counter(p.meter.counts)
            reference=original(p,obs,c['receiver'],normal,c['slot'],seeds['BASE'],20,'max',target_override=c['target'],target_normal_q=q[0],objective='TARGET_MARGIN')
            rcost=Counter(p.meter.counts)-before
            assert equal(behavior(c),behavior(dict(reference,receiver=c['receiver'],normal_receiver_input=obs[c['receiver']])))
            assert rcost['synthetic_F_calls']==21 and rcost['synthetic_B_calls']==20
            checks.append(system+'_EXPLICIT_NATIVE_TARGET_MARGIN_CONSTRUCTOR_BYTES_21F20B_NO_PARENT_REPLAY_REAL')
        for system in ('OBS','RIAL'):
            ms=S.install(system);p,obs=public_fixture(system,none=True);meters.append(p);output=[]
            for algorithm in (S.PARENT,S.PROPOSAL):
                p.active_algorithm=algorithm;before=Counter(p.meter.counts);actions,data=ms['episode'].execute(p,obs,seeds,'V12',False,8)
                assert data['request_coverage']['fallback_native_W']
                if algorithm==S.PROPOSAL:assert not data['candidates'][0]['cold_nearest_target_margin']['applied']
                output.append((actions,behavior(data),Counter(p.meter.counts)-before))
            assert equal(output[0][:2],output[1][:2])
            for k in ('synthetic_F_calls','synthetic_B_calls','pgd_iterations'):assert output[0][2][k]==output[1][2][k]
            checks.append(system+'_VALID_NONE_POSITIVE_FINITE_ROW_ORIGINAL_W20_BYTES_CALLS_FALLBACK')
        for system in ('OBS','RIAL'):
            ms=S.install(system);p,obs=public_fixture(system,warm=True);meters.append(p);pair=importlib.import_module(('frozen_v12' if system=='OBS' else 'frozen_rial_v12')+'.request_coverage');geometry=pair.select_geometry
            def sole(*args,**kwargs):
                requests,rows,directions=geometry(*args,**kwargs);return requests[:1],rows,directions[:1]
            for only_one in (False,True):
                output=[]
                with patch.object(pair,'select_geometry',sole if only_one else geometry):
                    for algorithm in (S.PARENT,S.PROPOSAL):
                        p.active_algorithm=algorithm;before=Counter(p.meter.counts);actions,data=ms['episode'].execute(p,obs,seeds,'V12',False,9)
                        assert data['request_coverage']['requests'] and all('cold_nearest_target_margin' not in c for c in data['candidates'])
                        output.append((actions,behavior(data),Counter(p.meter.counts)-before))
                assert equal(output[0][:2],output[1][:2])
                for k in ('synthetic_F_calls','synthetic_B_calls','pgd_iterations'):assert output[0][2][k]==output[1][2][k]
            checks.append(system+'_ALL_WARM_AND_SOLE20_PURE_R04_FULL_CONSTRUCTOR_SELECTION_OUTPUT_EXACT')
        ms=S.install('RIAL');p,obs=public_fixture('RIAL');meters.append(p);p.active_algorithm=S.PROPOSAL;pair=importlib.import_module('frozen_rial_v12.request_coverage');geometry=pair.select_geometry
        def broken(*args,**kwargs):
            requests,rows,directions=geometry(*args,**kwargs);rows=copy.deepcopy(rows);rows[0]['gradient_L2']=float('nan');return requests,rows,directions
        with patch.object(pair,'select_geometry',broken):
            try:ms['episode'].execute(p,obs,seeds,'V12',False,10)
            except ValueError:pass
            else:raise AssertionError('NONFINITE_ROW_SILENTLY_SKIPPED')
        assert pair.select_geometry is geometry and p.active_algorithm==S.PROPOSAL and not hasattr(p,S.SCOPE)
        assert not hasattr(p,'_cold_nearest_target_enabled') and not hasattr(p,'_cold_nearest_target_actual_t')
        for t in (None,True,-1,p.layout.horizon):
            try:ms['episode'].execute(p,obs,seeds,'V12',False,t)
            except ValueError:pass
            else:raise AssertionError('INVALID_POSITIONAL_T_ACCEPTED')
        checks.append('TECHNICAL_ROW_ERRORS_AND_TRUE_T_RESTORE_ALL_ORIGINAL_HANDLERS_SCOPE')
        dispatch=verify(ms,'cold_nearest_target_margin','install.<locals>.execute',C.ROOT/'cold_nearest_target_margin.py')
        record=dict(status='PASS',checks=checks,source_sha256=sources['cold_nearest_target_margin.py'],test_sha256=sources['test_cold_nearest_target_margin.py'],
            snapshots=str(attempt),actual_margin_source=margin_binding,costs=costs(meters,standalone),dispatch=dispatch,seconds=time.perf_counter()-started,real_model_queries=0,environment_queries=0,
            STATE_written=False,worker_lock_taken=False,MAIN_registered=False)
        C.atomic(attempt/'RECEIPT.json',plain(record));C.atomic(ROOT/'TEST_RECEIPT.json',plain(record));C.append(C.ROOT/'CHECK_COSTS.jsonl',dict(kind='SYNTHETIC_COLD_NEAREST_TARGET_MARGIN',**plain(record)))
        print('COLD_NEAREST_TARGET_SYNTHETIC_PASS',len(checks),'0realmodel/env',flush=True)
    except BaseException as error:
        record=dict(status='FAILED',error=repr(error),source_sha256=sources['cold_nearest_target_margin.py'],test_sha256=sources['test_cold_nearest_target_margin.py'],
            snapshots=str(attempt),costs=costs(meters,standalone),seconds=time.perf_counter()-started,real_model_queries=0,environment_queries=0)
        C.atomic(attempt/'RECEIPT.json',plain(record));C.append(ROOT/'FAILED_CHECKS.jsonl',plain(record));C.append(C.ROOT/'CHECK_COSTS.jsonl',dict(kind='FAILED_SYNTHETIC_COLD_NEAREST_TARGET_MARGIN',**plain(record)));raise


if __name__=='__main__':main()
