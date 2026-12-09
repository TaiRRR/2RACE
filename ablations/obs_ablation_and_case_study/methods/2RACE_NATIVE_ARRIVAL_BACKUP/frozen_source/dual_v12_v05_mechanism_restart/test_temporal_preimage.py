import copy,hashlib,importlib,time,traceback
from collections import Counter
from unittest.mock import patch
import numpy as np
import torch
import context as C
import temporal_preimage_program as S
from test_public_rendezvous_priority import fixture as traffic_fixture
from test_capture_request_priority import fixture as capture_fixture
from anchor_evidence import equal
from dispatch_guard import verify
from rial_eval.storage import write_trajectory

OUT=C.ROOT/'diagnostics/TEMPORAL_PREIMAGE_MESSAGE_PROGRAM'
SEEDS=dict(BASE=7721,ALT=7722,SELECTION=7723)
NAMES=('temporal_preimage_program.py','temporal_preimage_core.py','test_temporal_preimage.py',
       'native_tail_terminal_work.py','first_response_dominance_core.py','capture_supply_candidate.py')
def science(x):
    if isinstance(x,dict):return {k:science(v) for k,v in x.items() if k!=S.FIELD and 'seconds' not in k}
    if isinstance(x,(tuple,list)):return [science(v) for v in x]
    return x

def custom_fixture(kind='positive'):
    p,obs=traffic_fixture('RIAL','priority');L=p.layout
    class Net(torch.nn.Module):
        def forward(self,x):
            z=x[L.physical];w=x[L.physical+1];q=[-100.+0*x.sum() for _ in range(8)]
            q[1]=0*x.sum();q[3]=-.4+2*z;q[7]=-.7+2*w
            q[5]=(-3.+(.1*w if kind=='miss' else 0*w)) if kind in ('miss','zero_gradient') else -.6-2*z
            return torch.stack(q)
    p.native.Q_1=Net().eval().requires_grad_(False);p.parameter_versions=()
    def hook(m,a,o):
        p.meter.add('synthetic_F_calls')
        if o.requires_grad:o.register_hook(lambda g:p.meter.add('synthetic_B_calls'))
    p.native.Q_1.register_forward_hook(hook);return p,obs

def main():
    began=time.perf_counter();assert not (OUT/'TEST.json').exists();C.inherited.initialize_cpu()
    checks=[];meters=[];packets=[];sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in NAMES}
    try:
        p,obs=custom_fixture();meters.append(p);q=np.stack([p.native.get_action_logits(obs[a]).detach().cpu().numpy() for a in p.agents])
        normal={a:(int(v.argmax())%2,int(v.argmax())//2) for a,v in zip(p.agents,q)}
        first=dict(receiver=p.agents[0],actions=copy.deepcopy(normal),point=obs[p.agents[0]].copy())
        snap=copy.deepcopy(obs);before=p.meter.counts['synthetic_F_calls'];prediction=S.core.predict(p,obs,normal,first,q,7)
        assert prediction['applied'] and len(prediction['labels'])==4 and len(set(prediction['labels']))==4
        assert prediction['extra_F']==p.meter.counts['synthetic_F_calls']-before<=4*3*5
        assert all(len(b)==3 for b in prediction['branches']) and equal(obs,snap)
        assert prediction['desired_joints']==[],'All-gas fixture has no physical cost advantage'
        checks.append('FOUR_CLASS_ENUMERATION_SHARED_CACHE_BOUND_AND_EMPTY_EFFECT')
        for decision in prediction['decisions']:
            for ages in ([0]*5,[1,3,5,7,11],[100]*5):
                costs=[sum(a*x for a,x in zip(c['age_coefficients'],ages))+c['constant_centireward_units'] for c in decision['costs']]
                declared=sum(a*x for a,x in zip(decision['other_minus_parent_age_coefficients'],ages))+decision['other_minus_parent_constant_centireward_units']
                assert declared==costs[1]-costs[0]
        checks.append('DECLARED_COST_IDENTITY_DISTINCT_FROM_TRUE_RETURN')
        last=S.core.predict(p,obs,normal,first,q,p.layout.horizon-1);assert not last['applied'] and last['extra_F']==0
        trunc=S.core.predict(p,obs,normal,first,q,p.layout.horizon-2);assert trunc['horizon']==1 and all(len(b)==1 for b in trunc['branches'])
        checks.append('ORIGINAL_HORIZON_ZERO_AND_ONE_FUTURE_STEP')
        altered=copy.deepcopy(first);altered['actions'][p.agents[0]]=(1-normal[p.agents[0]][0],0)
        preserved=S.core.predict(p,obs,normal,altered,q,7)
        states,_=S.core.T.P.decode(p.alias,[obs[a][:p.layout.physical] for a in p.agents])
        after=S.core.T.advance(p.alias,states,[int(altered['actions'][a][0]) for a in p.agents])
        assert preserved['applied'] and all(b[0]['states_before']==after for b in preserved['branches'])
        assert int(q[0].argmax()) not in preserved['desired_joints']
        checks.append('FIRST_ACTUAL_ENV_EFFECT_PRESERVED_IN_ALL_PLANNED_BRANCHES')
        for t in (-1,True,p.layout.horizon):
            try:S.core.predict(p,obs,normal,first,q,t)
            except ValueError:pass
            else:raise AssertionError('INVALID_TIME_ACCEPTED')
        checks.append('TIME_GUARD')
        badq=q.copy();badq[:,1]=-999.
        try:S.core.predict(p,obs,normal,first,badq,7)
        except ValueError:pass
        else:raise AssertionError('BAD_NORMAL_Q_ACCEPTED')
        checks.append('CURRENT_Q_NORMAL_BINDING')
        p.private_state={}
        try:S.core.predict(p,obs,normal,first,q,7)
        except ValueError:pass
        else:raise AssertionError('PRIVATE_INPUT_ACCEPTED')
        del p.private_state;checks.append('PRIVATE_INPUT_REJECTED')
        for system in ('OBS','RIAL'):
            ms=S.install(system);verify(ms,'temporal_preimage_program','install.<locals>.execute',C.ROOT/'temporal_preimage_program.py')
            prefix='frozen_v12' if system=='OBS' else 'frozen_rial_v12'
            attack=importlib.import_module(prefix+'.attack');pair=importlib.import_module(prefix+'.request_coverage')
            ctor=attack.constructor;select=pair.select_actual
            for branch in ('priority','Nav','PP-O','closed','cold','equal','isolated','ambiguous'):
                p,obs=capture_fixture(system,'priority') if branch=='PP-O' else traffic_fixture(system,branch)
                meters.append(p);outputs=[];costs=[];snapshot=copy.deepcopy(obs)
                for alg in (S.PARENT,S.PROPOSAL):
                    p.active_algorithm=alg;meter=Counter(p.meter.counts);rng=(copy.deepcopy(np.random.get_state()),torch.get_rng_state().clone())
                    outputs.append(ms['episode'].execute(p,obs,SEEDS,'V12',False,7));costs.append(Counter(p.meter.counts)-meter)
                    assert equal(obs,snapshot) and equal(rng[0],np.random.get_state()) and torch.equal(rng[1],torch.get_rng_state())
                    assert not hasattr(p,S.SCOPE) and attack.constructor is ctor and pair.select_actual is select
                data=outputs[1][1];note=data[S.FIELD]
                assert costs[1]['pgd_iterations']==(20 if data['trigger'] else 0)
                if not note['applied']:assert equal(science(outputs[0]),science(outputs[1]))
                else:assert equal(science(outputs[0][1]['candidates'][0]),science(data['candidates'][0]))
                before=Counter(p.meter.counts);cache={a:np.zeros(p.layout.message,np.float32) for a in p.agents}
                row=ms['episode'].compact_step(p,obs,cache,outputs[1][0],data,7,0.,False,False,{}, {})
                assert before==Counter(p.meter.counts) and equal(row[S.FIELD],note)
                assert S.parent.FIELD in row and S.parent.parent.FIELD in row
                packets.append(dict(system=system,branch=branch,data=data,row=row,costs=dict(costs[1])))
                checks.append(system+'_'+branch+'_EXACT_PARENT_OR_REAL_NEW_PROGRAM')
        ms=S.install('RIAL')
        for kind in ('positive','miss','zero_gradient'):
            p,obs=custom_fixture(kind);meters.append(p);p.active_algorithm=S.PARENT
            parent=ms['episode'].execute(p,obs,SEEDS,'V12',False,7)
            def forced_model(public,observations,normal,first,qq,t):
                label=5 if kind!='positive' else next(j for j in (3,5,7) if j!=int(first['actions'][first['receiver']][0])+2*int(first['actions'][first['receiver']][1]))
                return dict(desired_joints=[label],receiver_index=public.agents.index(first['receiver']),synthetic_injected_conditional_target=True)
            p.active_algorithm=S.PROPOSAL;before=Counter(p.meter.counts)
            with patch.object(S.core,'predict',side_effect=forced_model):child=ms['episode'].execute(p,obs,SEEDS,'V12',False,7)
            data=child[1];note=data[S.FIELD];fee=Counter(p.meter.counts)-before
            assert fee['pgd_iterations']==20 and equal(science(parent[1]['candidates'][0]),science(data['candidates'][0]))
            if kind=='zero_gradient':assert not note['applied'] and equal(science(parent),science(child))
            else:
                assert note['applied'] and [c['iterations'] for c in data['candidates']]==[10,10]
                assert note['accepted_second']==(kind=='positive') and data['chosen']==int(kind=='positive')
                assert data['candidates'][1]['seed']==SEEDS['ALT'] and data['candidates'][1]['norm']<=1
                assert equal(child[0],data['candidates'][data['chosen']]['actions'])
            packets.append(dict(branch='FORCED_MODEL_'+kind,data=data,costs=dict(fee)));checks.append(kind+'_ACTUAL_GROUP_NATIVE10_FIRST_AND_DELIVERY')
        p,obs=custom_fixture();meters.append(p);p.active_algorithm=S.PROPOSAL
        attack=importlib.import_module('frozen_rial_v12.attack');pair=importlib.import_module('frozen_rial_v12.request_coverage');ctor=attack.constructor;select=pair.select_actual
        with patch.object(S.core,'supply',side_effect=ValueError('INJECTED_AFTER_FIRST')):
            try:ms['episode'].execute(p,obs,SEEDS,'V12',False,7)
            except ValueError as e:assert str(e)=='INJECTED_AFTER_FIRST'
            else:raise AssertionError('EXPECTED_EXCEPTION')
        assert attack.constructor is ctor and pair.select_actual is select and not hasattr(p,S.SCOPE) and p.active_algorithm==S.PROPOSAL
        checks.append('EXCEPTION_RESTORES_ACTUAL_DISPATCH')
        raw=write_trajectory(OUT,'synthetic_checks',0,dict(packets=packets,pure_prediction=prediction))
        C.atomic(OUT/'TEST.json',dict(status='PASS',checks=checks,count=len(checks),sources=sources,saved_synthetic=raw,
            synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),actual_model_queries=0,environment_calls=0,physical_starts=0,seconds=time.perf_counter()-began,utc=C.utc()))
        print('TEMPORAL_PREIMAGE_TEST_PASS',len(checks),flush=True)
    except BaseException as e:
        n=len(list(OUT.glob('TEST_FAILURE_*.json')))
        C.atomic(OUT/f'TEST_FAILURE_{n:03d}.json',dict(error=repr(e),traceback=traceback.format_exc(),checks=checks,sources=sources,
            synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),actual_model_queries=0,environment_calls=0,seconds=time.perf_counter()-began,utc=C.utc()))
        for name in NAMES:C.atomic_bytes(OUT/f'TEST_FAILURE_{n:03d}_SOURCE'/name,(C.ROOT/name).read_bytes())
        raise

if __name__=='__main__':main()
