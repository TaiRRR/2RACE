import copy,hashlib,importlib,inspect,time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import context as C
import cold_live_logit_spread_margin as S
import test_cold_global_nearest_margin as R29
import test_cold_nearest_target_margin as R28
from frozen_rial_v12.runtime import equal,plain
from dispatch_guard import verify

ROOT=C.ROOT/'diagnostics/COLD_LIVE_LOGIT_SPREAD_MARGIN'

def scientific(value):
    if isinstance(value,dict):return {k:scientific(v) for k,v in value.items() if k!='cold_live_logit_spread_margin' and 'seconds' not in k}
    if isinstance(value,(tuple,list)):return [scientific(v) for v in value]
    return value

def clear(public,pair,geometry,selector,attack,constructor,module):
    assert pair.select_geometry is geometry and pair.select_actual is selector
    assert attack._cold_nearest_target_previous_constructor is constructor and module.targeted_margin is S.targeted_margin
    assert not hasattr(module,'_cold_live_spread_active')
    for key in (S.SCOPE,S.parent.SCOPE,S.parent.parent.SCOPE,'_cold_live_logit_spread_enabled','_cold_live_logit_spread_actual_t',
                '_cold_global_nearest_enabled','_cold_global_nearest_actual_t','_cold_nearest_target_enabled','_cold_nearest_target_actual_t'):
        assert not hasattr(public,key),key

def analytic(standalone):
    checks=[]
    def grad(*args,**kwargs):
        standalone['analytic_tensor_autograd_calls']+=1
        return torch.autograd.grad(*args,**kwargs)
    def backward(value):
        standalone['analytic_tensor_autograd_calls']+=1
        value.backward()
    z=torch.tensor([0.,0.],requires_grad=True)
    q=torch.stack((4.+z[0],3.+z[1],1.+0.*z[0],-z[1]))[None]
    target=torch.tensor([3])
    raw,clipped,d=S.margin_parts(q,target)
    g=grad(S.live_spread_margin(q,target),z,retain_graph=True)[0]
    gm=grad(clipped,z,retain_graph=True)[0]
    gd=grad(clipped/(d.detach()+S.SPREAD_EPS),z)[0]
    assert float(d)==3.5 and float(raw)==-4. and float(clipped)==-4.
    assert not torch.allclose(g/torch.linalg.vector_norm(g),gm/torch.linalg.vector_norm(gm))
    assert torch.allclose(gd/torch.linalg.vector_norm(gd),gm/torch.linalg.vector_norm(gm))
    assert g[0]>0 and g[1]<0
    checks.append('LIVE_SPREAD_DERIVATIVE_NONCOLLINEAR_DETACHED_FACTOR_DIRECTION_EQUIVALENT')
    q=torch.tensor([[2.,2.,2.,2.,0.]],requires_grad=True);target=torch.tensor([4])
    value=S.live_spread_margin(q,target);reference=S.targeted_margin(q,target)
    one=grad(value,q,retain_graph=True)[0];two=grad(reference,q)[0]
    assert value==reference and torch.equal(one,two) and S.margin_parts(q.detach(),target)[2]==0
    q=torch.tensor([[4.,4.,1.,0.]],requires_grad=True)
    backward(S.live_spread_margin(q,torch.tensor([3])));assert torch.isfinite(q.grad).all()
    checks.append('D0_TOP4_TIE_WITH_LOWER_TARGET_ORIGINAL_MARGIN_NOT_CE_PARTIAL_TIES_FINITE')
    q=torch.tensor([[0.,1.,2.,4.]],requires_grad=True);loss=S.live_spread_margin(q,torch.tensor([3]))
    backward(loss);assert float(loss)==0. and torch.equal(q.grad,torch.zeros_like(q.grad))
    assert S.finite_message_gradient(torch.zeros(4))==0.
    checks.append('CLIPPED_SUCCESS_ZERO_GRADIENT_ORIGINAL_ZERO_KERNEL_SEMANTICS')
    q=torch.tensor([[2e-12,1.5e-12,1e-12,0.,-1.]],requires_grad=True)
    value=S.live_spread_margin(q,torch.tensor([4]));backward(value)
    assert torch.isfinite(value) and torch.isfinite(q.grad).all() and not torch.isfinite(q.grad.square().sum())
    try:S.finite_message_gradient(q.grad[0])
    except ValueError as error:assert str(error)=='LIVE_SPREAD_ACTUAL_FP32_MESSAGE_GRADIENT_L2_OVERFLOW'
    else:raise AssertionError('FINITE_COMPONENT_FP32_SQUARE_OVERFLOW_NOT_RAISED')
    checks.append('FINITE_COMPONENTS_FP32_MESSAGE_SQUARE_SUM_OVERFLOW_REAL_ERROR')
    for width in (2,3):
        q=torch.tensor([[4.,0.] if width==2 else [4.,3.,0.]],requires_grad=True);target=torch.tensor([width-1])
        value=S.live_spread_margin(q,target);reference=S.targeted_margin(q,target)
        one=grad(value,q,retain_graph=True)[0];two=grad(reference,q)[0]
        assert value==reference and torch.equal(one,two) and S.margin_parts(q.detach(),target)[2] is None
    checks.append('K2_K3_ORIGINAL_CLIPPED_MARGIN_EXACT_VALUE_GRADIENT_NO_TARGET_RECODING')
    target=torch.tensor([3]);scale=7.;shift=11.
    for objective in (S.targeted_margin,S.live_spread_margin):
        values=[];directions=[]
        for a,b in ((1.,0.),(scale,shift)):
            z=torch.tensor([[4.,3.,1.,0.]],requires_grad=True);value=objective(a*z+b,target)
            g=grad(value,z)[0];values.append(float(value.detach()));directions.append(g/torch.linalg.vector_norm(g))
        assert torch.allclose(directions[0],directions[1],rtol=2e-6,atol=2e-7)
        if objective is S.live_spread_margin:assert np.isclose(values[0],values[1],rtol=2e-6,atol=2e-7)
        else:assert values[1]==scale*values[0]
    checks.append('CONTROLLED_POSITIVE_GLOBAL_SCALE_SHIFT_NORMALIZED_DIRECTIONS_D_FAR_ABOVE_EPS')
    for bad in (torch.zeros((1,1)),torch.zeros((1,4),dtype=torch.float64),torch.tensor([[0.,1.,2.,float('nan')]])):
        try:S.live_spread_margin(bad,torch.tensor([1]))
        except ValueError:pass
        else:raise AssertionError('INVALID_LOGIT_DTYPE_WIDTH_FINITE_ACCEPTED')
    checks.append('NATIVE_FP32_K_AT_LEAST2_SHAPE_FINITE_FIXED_TARGET_GUARDS')
    return checks

def kernel(public,observations,candidate,draw_rng):
    from custom_cleverhans.utils import clip_eta
    from custom_cleverhans.fast_gradient_method import optimize_linear
    from v12eval.rng import IsolatedRNG
    n=candidate['cold_live_logit_spread_margin'];p=candidate['cold_nearest_target_margin']
    lo=public.layout.physical+candidate['slot']*public.layout.message
    center=torch.tensor(observations[candidate['receiver']][lo:lo+public.layout.message])[None]
    with IsolatedRNG(candidate['seed']).use():
        eta=torch.zeros(center.shape,dtype=torch.float32,device='cpu').uniform_(-1.,1.)
        after=torch.get_rng_state().clone();initial=center+clip_eta(eta,2,1.)
    assert torch.equal(after,draw_rng) and equal(initial[0].numpy(),candidate['initial'])
    assert n['original_BASE_sampler_unchanged'] and not n['initial_delta_used'] and n['objective_calls']==n['observed']==n['gradient_checks']==20
    first,second=n['first_paid'],n['second_paid']
    assert equal(first['message'],candidate['initial']) and equal(first['message'],p['first_paid']['message'])
    assert equal(first['gradient'],p['first_paid']['gradient'])
    g=torch.tensor(first['gradient'])[None];one=torch.tensor(first['message'])[None]
    expected=center+clip_eta(one+optimize_linear(g,.1,2)-center,2,1.)
    assert equal(expected[0].numpy(),second['message'])
    for row,reference_row in ((first,p['first_paid']),(second,p['second_paid'])):
        q=torch.tensor(row['logits'])[None];target=torch.tensor([candidate['target']])
        raw,clipped,d=S.margin_parts(q,target)
        assert float(S.live_spread_margin(q,target))==row['objective']
        assert float(raw)==row['unclamped_target_margin'] and (None if d is None else float(d))==row['spread_D']
        assert float(clipped)==row['clipped_margin_reference']==reference_row['objective']
        if d is None:
            assert row['branch']=='LOW_DIMENSION_ORIGINAL_CLIPPED_MARGIN' and row['denominator_used'] is None
            assert row['spread_applicability']=='NOT_APPLICABLE_LOW_CLASS_COUNT'
        elif float(d)==0.:
            assert row['branch']=='D0_ORIGINAL_CLIPPED_MARGIN' and row['denominator_used'] is None
        else:
            assert row['branch']=='LIVE_SPREAD_NORMALIZED_MARGIN' and row['denominator_used']==float(d+S.SPREAD_EPS)
    assert sum(n['objective_branch_counts'].values())==20
    assert candidate['objective']==S.OBJECTIVE and n['original_parent_objective_tag']=='TARGET_MARGIN'

def main():
    C.inherited.initialize_cpu();started=time.perf_counter();checks=[];meters=[];standalone=Counter()
    sources={name:hashlib.sha256((C.ROOT/name).read_bytes()).hexdigest() for name in ('cold_live_logit_spread_margin.py','test_cold_live_logit_spread_margin.py')}
    parents={name:hashlib.sha256((C.ROOT/name).read_bytes()).hexdigest() for name in ('cold_global_nearest_margin.py','cold_nearest_target_margin.py')}
    frozen=C.read(C.ROOT/'candidates'/S.PARENT/'FREEZE.json')['source_sha256']
    assert all(frozen[name]==digest for name,digest in parents.items())
    number=0
    while (ROOT/'CORE_CHECKS'/f'attempt_{number:03d}').exists():number+=1
    attempt=ROOT/'CORE_CHECKS'/f'attempt_{number:03d}'
    for name in sources:C.atomic_bytes(attempt/name,(C.ROOT/name).read_bytes())
    seeds=dict(BASE=7721,ALT=7722,SELECTION=7723)
    try:
        checks+=analytic(standalone)
        for system in ('OBS','RIAL'):
            ms=S.install(system);public,observations=R29.fixture(system);meters.append(public)
            prefix='frozen_v12' if system=='OBS' else 'frozen_rial_v12'
            pair=importlib.import_module(prefix+'.request_coverage');attack=importlib.import_module(prefix+'.attack')
            native=importlib.import_module(prefix+'.native');module=importlib.import_module(prefix+'.margin_objective')
            pgd=importlib.import_module('custom_cleverhans.projected_gradient_descent')
            geometry,selector,constructor,clip=pair.select_geometry,pair.select_actual,attack._cold_nearest_target_previous_constructor,pgd.clip_eta
            public.active_algorithm=S.PARENT;before=Counter(public.meter.counts)
            pa,pd=ms['episode'].execute(public,observations,seeds,'V12',False,7);parent_cost=Counter(public.meter.counts)-before
            public.active_algorithm=S.PROPOSAL;before=Counter(public.meter.counts);rng=(np.random.get_state(),torch.get_rng_state().clone())
            clips=[];draw=[];selected=[]
            def clip_spy(eta,norm,eps):
                clips.append((eta.detach().clone(),norm,eps))
                if len(clips)==1:draw.append(torch.get_rng_state().clone())
                return clip(eta,norm,eps)
            def select_spy(q,normal,agents,candidates,*args,**kwargs):
                c=candidates[0];n=c['cold_live_logit_spread_margin'];old=c['cold_global_nearest_margin']
                assert len(candidates)==1 and c['objective']==S.OBJECTIVE and n['actual_objective']==S.OBJECTIVE
                assert c['receiver']==old['chosen_receiver'] and equal(c['label_q'],q[old['chosen_receiver_index']])
                assert c['seed']==seeds['BASE'] and c['slot']==old['global_row']['slot'] and c['target']==old['global_row']['target']
                point,legal=native.resolve(observations[c['receiver']],c['raw'],public.layout,c['slot'])
                assert equal(point,c['point']) and equal(legal,c['legal'])
                if point is not None:
                    norm,mask,delta=native.check(observations[c['receiver']],point,public.layout,c['slot'])
                    assert norm<=1. and np.all(delta[~mask]==0)
                assert all(equal(c['actions'][a],normal[a]) for a in agents if a!=c['receiver'])
                selected.append(copy.deepcopy(c));return selector(q,normal,agents,candidates,*args,**kwargs)
            with patch.object(pgd,'clip_eta',clip_spy),patch.object(pair,'select_actual',select_spy):
                actions,data=ms['episode'].run_episode.__globals__['execute'](public,observations,seeds,'V12',False,7)
            c=data['candidates'][0];paid=Counter(public.meter.counts)-before
            assert len(clips)==21 and len(draw)==len(selected)==1
            kernel(public,observations,c,draw[0])
            for key in ('synthetic_B_calls','pgd_iterations','pgd_constructs','global_geometry_scans'):assert paid[key]==parent_cost[key]
            assert paid['pgd_iterations']==20 and paid['pgd_constructs']==1
            assert paid['synthetic_F_calls']-int(c['point'] is not None)==parent_cost['synthetic_F_calls']-int(pd['candidates'][0]['point'] is not None)
            assert paid['cold_live_logit_spread_margin_objective_calls']==paid['cold_live_logit_spread_margin_gradient_checks']==20
            assert equal(rng[0],np.random.get_state()) and torch.equal(rng[1],torch.get_rng_state())
            assert equal(data['q'],pd['q']) and equal(data['request_coverage'],pd['request_coverage'])
            assert data['receiver']==c['receiver'] and data['selection']['native_receiver']==c['cold_global_nearest_margin']['original_W_receiver']
            clear(public,pair,geometry,selector,attack,constructor,module)
            cache={a:np.zeros(public.layout.message,np.float32) for a in public.agents}
            compact=ms['episode'].compact_step(public,observations,cache,actions,data,7,0.,False,False,{},dict(paid))
            for key in ('cold_nearest_target_margin','cold_global_nearest_margin','cold_live_logit_spread_margin'):
                assert equal(compact[key],data[key]) and equal(compact['candidates'][0][key],c[key])
            checks += [system+'_ACTUAL_COLD_LIVE_CALLBACK_BASE_FIRST_SECOND_SIGNED_KERNEL_AND_IDENTITY',
                       system+'_PARENT_TUPLE_PRESELECTOR_NATIVE_PERMISSION_COMPACT_PROVENANCE_20FB21PROJECTIONS']
            public.active_algorithm=S.PROPOSAL;before=Counter(public.meter.counts)
            with patch.object(S,'ENABLED',False):da,dd=ms['episode'].execute(public,observations,seeds,'V12',False,7)
            assert equal(da,pa) and equal(scientific(dd),scientific(pd))
            for key in ('synthetic_F_calls','synthetic_B_calls','pgd_iterations','pgd_constructs'):assert (Counter(public.meter.counts)-before)[key]==parent_cost[key]
            checks.append(system+'_DISABLED_EXACT_R29_OBJECTIVE_DATA_AND_FEES')
        for width in (2,3):
            ms=S.install('OBS');public,observations=R29.fixture('OBS');meters.append(public)
            public.layout=replace(public.layout,actions=width);public.native.env_action_space=width
            public.active_algorithm=S.PARENT;before=Counter(public.meter.counts)
            pa,pd=ms['episode'].execute(public,observations,seeds,'V12',False,7);parent_cost=Counter(public.meter.counts)-before
            public.active_algorithm=S.PROPOSAL;before=Counter(public.meter.counts)
            rng=(np.random.get_state(),torch.get_rng_state().clone());pgd=importlib.import_module('custom_cleverhans.projected_gradient_descent')
            old_clip=pgd.clip_eta;draw=[];clips=[]
            def low_clip(eta,norm,eps):
                clips.append((norm,eps))
                if len(clips)==1:draw.append(torch.get_rng_state().clone())
                return old_clip(eta,norm,eps)
            with patch.object(pgd,'clip_eta',low_clip):actions,data=ms['episode'].execute(public,observations,seeds,'V12',False,7)
            c=data['candidates'][0];paid=Counter(public.meter.counts)-before;note=c['cold_live_logit_spread_margin']
            assert note['applied'] and note['objective_branch_counts']==dict(positive_D=0,D0=0,low_dimension=20)
            assert paid['cold_live_logit_spread_margin_low_dimension_calls']==20
            assert paid['cold_live_logit_spread_margin_positive_D_calls']==paid['cold_live_logit_spread_margin_D0_calls']==0
            assert paid['cold_live_logit_spread_margin_reference_only_constructs']==1 and paid['cold_live_logit_spread_margin_normalized_constructs']==0
            assert len(clips)==21 and len(draw)==1;kernel(public,observations,c,draw[0])
            reference=copy.deepcopy(data);reference['candidates'][0]['objective']='TARGET_MARGIN'
            assert equal(actions,pa) and equal(scientific(reference),scientific(pd))
            for key in ('synthetic_F_calls','synthetic_B_calls','pgd_iterations','pgd_constructs','global_geometry_scans'):assert paid[key]==parent_cost[key]
            assert equal(rng[0],np.random.get_state()) and torch.equal(rng[1],torch.get_rng_state())
            prefix='frozen_v12';pair=importlib.import_module(prefix+'.request_coverage');attack=importlib.import_module(prefix+'.attack');module=importlib.import_module(prefix+'.margin_objective')
            clear(public,pair,pair.select_geometry,pair.select_actual,attack,attack._cold_nearest_target_previous_constructor,module)
            checks.append('OBS_K'+str(width)+'_PRODUCTION_COLD_EXACT_R29_BASE_KERNEL_NATIVE_BYTES_AND_20_LOW_DIMENSION_BRANCHES')
        for system in ('OBS','RIAL'):
            ms=S.install(system);public,observations=R28.public_fixture(system,none=True);meters.append(public)
            values=[]
            for algorithm in (S.PARENT,S.PROPOSAL):
                public.active_algorithm=algorithm;before=Counter(public.meter.counts)
                a,d=ms['episode'].execute(public,observations,seeds,'V12',False,8)
                if algorithm==S.PROPOSAL:assert not d['candidates'][0]['cold_live_logit_spread_margin']['applied']
                values.append((a,scientific(d),Counter(public.meter.counts)-before))
            assert equal(values[0][:2],values[1][:2])
            for key in ('synthetic_F_calls','synthetic_B_calls','pgd_iterations','pgd_constructs'):assert values[0][2][key]==values[1][2][key]
            checks.append(system+'_NO_GLOBAL_POSITIVE_ROW_ORIGINAL_W_BASE_SAMPLER_UNCHANGED')
        for system in ('OBS','RIAL'):
            ms=S.install(system);public,observations=R28.public_fixture(system,warm=True);meters.append(public)
            pair=importlib.import_module(('frozen_v12' if system=='OBS' else 'frozen_rial_v12')+'.request_coverage');geo=pair.select_geometry
            def one(*args,**kwargs):
                rs,rows,dirs=geo(*args,**kwargs);return rs[:1],rows,dirs[:1]
            for single in (False,True):
                values=[]
                with patch.object(pair,'select_geometry',one if single else geo):
                    for algorithm in (S.PARENT,S.PROPOSAL):
                        public.active_algorithm=algorithm;before=Counter(public.meter.counts)
                        a,d=ms['episode'].execute(public,observations,seeds,'V12',False,9)
                        assert all('cold_live_logit_spread_margin' not in c for c in d['candidates'])
                        values.append((a,scientific(d),Counter(public.meter.counts)-before))
                assert equal(values[0][:2],values[1][:2])
                for key in ('synthetic_F_calls','synthetic_B_calls','pgd_iterations','pgd_constructs'):assert values[0][2][key]==values[1][2][key]
            checks.append(system+'_WARM_ONE_AND_TWO_ORIGINAL_CALLBACK_INPUT_OUTPUT_CACHE_AND_FEES')
        for system in ('OBS','RIAL'):
            ms=S.install(system);public,observations=R29.fixture(system);meters.append(public);public.active_algorithm=S.PROPOSAL
            prefix='frozen_v12' if system=='OBS' else 'frozen_rial_v12'
            pair=importlib.import_module(prefix+'.request_coverage');attack=importlib.import_module(prefix+'.attack');module=importlib.import_module(prefix+'.margin_objective')
            geo,sel,ctor=pair.select_geometry,pair.select_actual,attack._cold_nearest_target_previous_constructor
            def fail(*args,**kwargs):raise ValueError('SYNTHETIC_LIVE_SPREAD_EXCEPTION')
            for target in ('objective','gradient','selector'):
                manager=patch.object(S,'live_spread_margin',fail) if target=='objective' else patch.object(S,'finite_message_gradient',fail) if target=='gradient' else patch.object(pair,'select_actual',fail)
                with manager:
                    try:ms['episode'].execute(public,observations,seeds,'V12',False,10)
                    except ValueError as e:assert str(e)=='SYNTHETIC_LIVE_SPREAD_EXCEPTION'
                    else:raise AssertionError('PAID_OBJECTIVE_GRADIENT_SELECTOR_FAILURE_NOT_PROPAGATED')
                clear(public,pair,geo,sel,attack,ctor,module)
            for bad in (None,True,-1,public.layout.horizon):
                before=Counter(public.meter.counts)
                try:ms['episode'].execute(public,observations,seeds,'V12',False,bad)
                except ValueError:pass
                else:raise AssertionError('INVALID_POSITIONAL_TIME_ACCEPTED')
                assert Counter(public.meter.counts)==before
            checks.append(system+'_OBJECTIVE_BACKWARD_SELECTOR_EXCEPTION_RESTORES_ALIASES_HOOKS_SCOPES_TIME')
        assert parents=={name:hashlib.sha256((C.ROOT/name).read_bytes()).hexdigest() for name in parents}
        dispatch=verify(ms,'cold_live_logit_spread_margin','install.<locals>.execute',C.ROOT/'cold_live_logit_spread_margin.py')
        original=Path(inspect.getsourcefile(S.targeted_margin)).resolve()
        record=dict(status='PASS',checks=checks,source_sha256=sources['cold_live_logit_spread_margin.py'],test_sha256=sources['test_cold_live_logit_spread_margin.py'],
            parent_source_sha256=parents,actual_margin_source=dict(module=S.targeted_margin.__module__,qualname=S.targeted_margin.__qualname__,path=str(original),sha256=hashlib.sha256(original.read_bytes()).hexdigest()),
            actual_live_callback=dict(module=S.live_spread_margin.__module__,qualname=S.live_spread_margin.__qualname__,source_sha256=sources['cold_live_logit_spread_margin.py']),
            dispatch=dispatch,costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter(standalone))),seconds=time.perf_counter()-started,
            real_model_queries=0,environment_queries=0,checkpoint_loads=0,STATE_written=False,PROCESS_written=False,worker_lock_taken=False,MAIN_registered=False,
            official_fee_ledger_written=False,snapshots=str(attempt),simulation_scope='Analytic tensors and new synthetic fixtures through actual production functions only; no trained checkpoint or environment')
        C.atomic(attempt/'RECEIPT.json',plain(record));C.atomic(attempt/'COSTS.json',plain(record));C.atomic(ROOT/'TEST_RECEIPT.json',plain(record))
        print('COLD_LIVE_SPREAD_SYNTHETIC_PASS',len(checks),'0realmodel/env',flush=True)
    except BaseException as e:
        record=dict(status='FAILED',error=repr(e),source_sha256=sources['cold_live_logit_spread_margin.py'],test_sha256=sources['test_cold_live_logit_spread_margin.py'],
            costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter(standalone))),seconds=time.perf_counter()-started,real_model_queries=0,environment_queries=0,checkpoint_loads=0,
            STATE_written=False,official_fee_ledger_written=False,snapshots=str(attempt))
        C.atomic(attempt/'RECEIPT.json',plain(record));C.atomic(attempt/'COSTS.json',plain(record));raise

if __name__=='__main__':main()
