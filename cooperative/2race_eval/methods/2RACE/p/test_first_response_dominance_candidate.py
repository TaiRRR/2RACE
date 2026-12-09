import copy,hashlib,importlib,time,traceback
from collections import Counter
from unittest.mock import patch
import numpy as np
import torch
import context as C
import first_response_dominance_candidate as S
import first_response_dominance_formal_diagnostic as D
import public_navigation_successor_geometry as G
from test_navigation_visibility_priority import fixture as base_fixture
from test_capture_supply_candidate import fixture as capture_fixture
from anchor_evidence import equal
from staged_race_diagnostic_support import normalized
from dispatch_guard import verify
from rial_eval.storage import write_trajectory

OUT=C.ROOT/'diagnostics/FIRST_RESPONSE_DOMINANCE_PROGRAM/REGISTERED_SCOPE'
SEEDS=dict(BASE=7721,ALT=7722,SELECTION=7723)
NAMES=('first_response_dominance_candidate.py','first_response_dominance_core.py','first_response_dominance_regions.py',
    'first_response_dominance_formal_diagnostic.py','test_first_response_dominance_candidate.py')

def fixture(system,branch):
    if branch in ('PPO','PPD'):return capture_fixture(system,'priority' if branch=='PPO' else 'outside')
    p,obs=base_fixture(system,'closed' if branch=='closed' else 'priority')
    if branch=='cold':return base_fixture(system,'cold')
    class Net(torch.nn.Module):
        def forward(self,x):
            k=5 if system=='OBS' else 20;z=x[27]
            q=[-20.-j+0*x.sum() for j in range(k)]
            q[4]=0*x.sum();q[0]=-.9+2*z
            q[1]=(-4. if branch=='miss' else -.4)+(-2.*z if branch!='zero_gradient' else 0.*z)
            out=torch.stack(q)
            return (out,x[:p.layout.message]) if system=='OBS' else out
    p.native.Q_1=Net().eval().requires_grad_(False);p.parameter_versions=()
    def hook(module,args,out):
        q=out[0] if isinstance(out,tuple) else out;p.meter.add('synthetic_F_calls')
        if q.requires_grad:q.register_hook(lambda g:p.meter.add('synthetic_B_calls'))
    p.native.Q_1.register_forward_hook(hook)
    state=(12,(14,14,14)) if branch=='no_program' else (12,(20,20,20))
    obs={a:np.concatenate((x,np.zeros(3*p.layout.message,np.float32))) for a,x in zip(p.agents,G.observations(state))}
    return p,obs

def clean(v):
    if isinstance(v,dict):return {k:clean(x) for k,x in v.items() if k not in (S.FIELD,'first_response_retreat_program') and 'seconds' not in k}
    if isinstance(v,(list,tuple)):return [clean(x) for x in v]
    return v

def main():
    began=time.perf_counter();OUT.mkdir(exist_ok=True);assert not (OUT/'SCOPE_TEST.json').exists();C.inherited.initialize_cpu()
    checks=[];meters=[];packets=[];sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in NAMES}
    try:
        for system in ('OBS','RIAL'):
            import first_response_retreat_candidate as actual_parent
            actual_parent.install(system)
            ms=S.install(system);verify(ms,'first_response_dominance_candidate','install.<locals>.execute',C.ROOT/'first_response_dominance_candidate.py')
            prefix='frozen_v12' if system=='OBS' else 'frozen_rial_v12'
            attack=importlib.import_module(prefix+'.attack');pair=importlib.import_module(prefix+'.request_coverage')
            old_constructor=attack.constructor;old_select=pair.select_actual
            for branch in ('positive','miss','zero_gradient','no_program','closed','cold','PPO','PPD'):
                p,obs=fixture(system,branch);meters.append(p);p.active_algorithm=S.PARENT
                pa,pd=ms['episode'].execute(p,obs,SEEDS,'V12',False,0)
                snap=copy.deepcopy(obs);rng=(copy.deepcopy(np.random.get_state()),torch.get_rng_state().clone())
                child=D.production(p,obs,SEEDS,0,ms);data=child['data'];note=data[S.FIELD]
                assert equal(snap,obs) and equal(rng[0],np.random.get_state()) and torch.equal(rng[1],torch.get_rng_state())
                assert attack.constructor is old_constructor and pair.select_actual is old_select and not hasattr(p,S.SCOPE)
                assert p.active_algorithm==S.PROPOSAL and equal(note,child['compact'][S.FIELD])
                assert child['costs'].get('pgd_iterations',0)==(0 if branch=='closed' else 20)
                if branch in ('positive','miss','zero_gradient'):
                    assert note['applied'] and note['accepted_second'],(system,branch,note)
                    assert data['chosen']==1 and len(child['traces'])==1
                    if branch in ('miss','zero_gradient'):
                        ri=note['selected_request']['receiver_index']
                        assert child['actions'][p.agents[ri]][0]==4
                        assert note['actual_team_difference_bound']==1
                    assert equal(normalized(pd['candidates'][0]),data['candidates'][0]),'FIRST_ORIGINAL_PATH_CHANGED'
                    assert child['traces'][0]['candidate']['seed']==SEEDS['ALT'] and len(child['traces'][0]['frames'])==10
                    assert data['candidates'][1]['norm']<=1. and [v['iterations'] for v in data['candidates']]==[10,10]
                    assert equal(child['actions'],data['candidates'][data['chosen']]['actions'])
                else:assert not note['applied'] and equal(clean(normalized((pa,pd))),clean((child['actions'],data))),(system,branch)
                if p.alias=='Nav':
                    support=S.belief.Support();support.observe([obs[a][:27] for a in p.agents],0)
                    support.advance_delivered([int(child['actions'][a][0]) for a in p.agents])
                    assert equal(support.mask,getattr(p,S.MEMORY).mask) and getattr(p,S.MEMORY).next_t==1
                packets.append(dict(system=system,branch=branch,child=child));checks.append(system+'_'+branch+'_SCOPE_FIRST_BUDGET_DELIVERY')
            p,obs=fixture(system,'positive');meters.append(p);p.active_algorithm=S.PROPOSAL
            with patch.object(S.core,'supply',side_effect=ValueError('INJECTED_AFTER_FIRST')):
                try:ms['episode'].execute(p,obs,SEEDS,'V12',False,0)
                except ValueError as e:assert str(e)=='INJECTED_AFTER_FIRST'
                else:raise AssertionError('EXPECTED_INJECTED_EXCEPTION')
            assert attack.constructor is old_constructor and pair.select_actual is old_select and not hasattr(p,S.SCOPE) and not hasattr(p,S.MEMORY)
            assert p.active_algorithm==S.PROPOSAL;checks.append(system+'_EXCEPTION_RESTORES_HOOKS_NO_HISTORY_COMMIT')
        raw=write_trajectory(OUT,'synthetic_dispatch',0,dict(packets=packets))
        C.atomic(OUT/'SCOPE_TEST.json',dict(status='PASS',checks=checks,sources=sources,saved_synthetic=raw,
            synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),real_model_queries=0,environment_queries=0,seconds=time.perf_counter()-began,utc=C.utc()))
        print('FIRST_RESPONSE_DISPATCH_PASS',len(checks),flush=True)
    except BaseException as e:
        n=len(list(OUT.glob('SCOPE_FAILURE_*.json')))
        C.atomic(OUT/f'SCOPE_FAILURE_{n:03d}.json',dict(error=repr(e),traceback=traceback.format_exc(),checks=checks,sources=sources,
            synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),real_model_queries=0,environment_queries=0,seconds=time.perf_counter()-began))
        for name in NAMES:C.atomic_bytes(OUT/f'SCOPE_FAILURE_{n:03d}_SOURCE'/name,(C.ROOT/name).read_bytes())
        raise
if __name__=='__main__':main()
