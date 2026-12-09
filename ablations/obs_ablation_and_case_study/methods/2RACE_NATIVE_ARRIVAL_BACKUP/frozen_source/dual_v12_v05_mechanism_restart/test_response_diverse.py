import copy,hashlib,importlib,time,traceback
from collections import Counter
from unittest.mock import patch
import numpy as np
import torch
import context as C
import response_diverse_program as S
from test_temporal_preimage import custom_fixture,traffic_fixture,capture_fixture
from anchor_evidence import equal
from dispatch_guard import verify
OUT=C.ROOT/'diagnostics/PUBLIC_RESPONSE_DIVERSE_PROGRAM'
NAMES=('response_diverse_frontier.py','joint_temporal_cost.py','response_diverse_core.py','response_diverse_program.py','test_response_diverse.py')
SEEDS=dict(BASE=7721,ALT=7722,SELECTION=7723)
def science(v):
    if isinstance(v,dict):return {k:science(x) for k,x in v.items() if k!=S.FIELD and 'seconds' not in k}
    if isinstance(v,(tuple,list)):return [science(x) for x in v]
    return v

def main():
    assert not (OUT/'TEST.json').exists();C.inherited.initialize_cpu();began=time.perf_counter();checks=[];meters=[]
    sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in NAMES}
    try:
        for system in ('OBS','RIAL'):
            ms=S.install(system);verify(ms,'response_diverse_program','install.<locals>.execute',C.ROOT/'response_diverse_program.py')
            prefix='frozen_v12' if system=='OBS' else 'frozen_rial_v12';pair=importlib.import_module(prefix+'.request_coverage');attack=importlib.import_module(prefix+'.attack')
            geometry,ctor,select=pair.select_geometry,attack.constructor,pair.select_actual
            for branch in ('priority','PP-O','closed','cold','equal','isolated','ambiguous'):
                p,obs=capture_fixture(system,'priority') if branch=='PP-O' else traffic_fixture(system,branch)
                meters.append(p);outputs=[];fees=[];snapshot=copy.deepcopy(obs)
                for alg in (S.PARENT,S.PROPOSAL):
                    p.active_algorithm=alg;before=Counter(p.meter.counts);rng=(copy.deepcopy(np.random.get_state()),torch.get_rng_state().clone())
                    outputs.append(ms['episode'].execute(p,obs,SEEDS,'V12',False,7));fees.append(Counter(p.meter.counts)-before)
                    assert equal(obs,snapshot) and equal(rng[0],np.random.get_state()) and torch.equal(rng[1],torch.get_rng_state())
                    assert (pair.select_geometry,attack.constructor,pair.select_actual)==(geometry,ctor,select) and not hasattr(p,S.SCOPE)
                data=outputs[1][1];note=data[S.FIELD]
                assert fees[1]['pgd_iterations']==(20 if data['trigger'] else 0)
                if not note['applied']:assert equal(science(outputs[0]),science(outputs[1]))
                else:assert equal(science(outputs[0][1]['candidates'][0]),science(data['candidates'][0]))
                before=Counter(p.meter.counts);cache={a:np.zeros(p.layout.message,np.float32) for a in p.agents}
                compact=ms['episode'].compact_step(p,obs,cache,outputs[1][0],data,7,0.,False,False,{}, {})
                assert before==Counter(p.meter.counts) and equal(compact[S.FIELD],note) and S.parent.FIELD in compact
                checks.append(system+'_'+branch+'_PARENT_BINDING_AND_BUDGET')

        F=S.core.frontier
        p,obs=traffic_fixture('RIAL','priority');meters.append(p)
        states=[(0,2),(1,2),None,None,None];payload=np.full((5,2),.13,np.float32)
        xs=F.model_inputs('TJ-S',states,payload);before=Counter(p.meter.counts);base=F.query(p,xs)
        fees=Counter(p.meter.counts)-before
        assert fees['response_diverse_frontier_F']==5 and fees['response_diverse_frontier_B']==35

        for receiver,column in ((0,p.layout.physical),(1,p.layout.physical+2),(2,0)):
            plus=xs[receiver].copy();minus=plus.copy();plus[column]+=.001;minus[column]-=.001
            qp=p.native.get_action_logits(plus).detach().cpu().numpy();qm=p.native.get_action_logits(minus).detach().cpu().numpy()
            anchor=base['anchors'][receiver];d=((qp-qp[anchor])-(qm-qm[anchor]))/.002
            assert np.allclose(d,base['jacobian'][receiver,:,column],atol=.002,rtol=.01)
        checks.append('FULL_JOINT_RELATIVE_JACOBIAN_INDEPENDENT_FINITE_DIFFERENCES')
        signature=[(None,0)]*5
        programs=[dict(distance=d) for d in (.1,.2,.3,.4)]
        signatures=[[(None,1)]+signature[1:],[(None,1)]+signature[1:],signature[:1]+[(None,1)]+signature[2:],signature[:2]+[(None,1)]+signature[3:]]
        preds=[dict(signature=v) for v in signatures]
        assert F.diversify(programs,preds,signature)==[0,2,3]
        assert F.diversify(programs,[dict(signature=signature)]*4,signature)==[]
        checks.append('BEHAVIOR_DUPLICATES_NOT_SPENT_TWICE_STABLE_THREE_BRANCH_CAP')
        from test_joint_temporal import row
        p,obs=custom_fixture();meters.append(p);q=np.stack([p.native.get_action_logits(obs[a]).detach().cpu().numpy() for a in p.agents])
        normal={a:(int(v.argmax())%2,int(v.argmax())//2) for a,v in zip(p.agents,q)}
        first_actions=copy.deepcopy(normal);first_actions[p.agents[0]]=(1,1)
        first=dict(receiver=p.agents[0],point=obs[p.agents[0]].copy(),actions=first_actions)
        rows=[row(0,3,.01),row(1,2,.03),row(1,3,.4),row(2,5,.2),row(3,7,.001,eligible=False),row(2,0,.001)]
        before=Counter(p.meter.counts);model=S.core.predict(p,obs,normal,first,q,7,rows);fees=Counter(p.meter.counts)-before
        assert model['extra_F']==fees['synthetic_F_calls']<=60
        assert model['extra_B']==fees['response_diverse_frontier_B']==35
        assert model['frontier']['programs'] and 2<=len(model['programs'])<=4
        assert all(b[0]['cache_hits']==5 for b in model['branches'][:1])
        for pr,branch in zip(model['programs'],model['branches']):assert branch[0]['states_before']==pr['effect']['states']
        checks.append('OWN_SUCCESSOR_NATIVE_FEEDBACK_AND_REUSED_FIRST_GRAPH_F_B_ACCOUNTING')
        for t in (p.layout.horizon-1,p.layout.horizon-2):
            v=S.core.predict(p,obs,normal,first,q,t,rows)
            assert v['horizon']==p.layout.horizon-t-1 and all(len(b)==v['horizon'] for b in v['branches'])
            if not v['horizon']:assert v['extra_F']==v['extra_B']==0
        checks.append('HORIZON_AND_NO_QUERY_AT_LAST_STEP')
        p.private_state={}
        try:S.core.predict(p,obs,normal,first,q,7,rows)
        except ValueError:pass
        else:raise AssertionError('PRIVATE_DATA_ACCEPTED')
        del p.private_state;checks.append('PRIVATE_STATE_REJECTED')
        ms=S.install('RIAL')
        for kind in ('positive','miss'):
            p,obs=custom_fixture(kind);meters.append(p);p.active_algorithm=S.PARENT
            parent=ms['episode'].execute(p,obs,SEEDS,'V12',False,7)
            def forced_model(public,observations,normal,first,q,t,geometry_rows):
                ri=public.agents.index(first['receiver']);j=5
                states,_=S.core.T.P.decode(public.alias,[observations[a][:public.layout.physical] for a in public.agents])
                js=[int(normal[a][0])+2*int(normal[a][1]) for a in public.agents];js[ri]=j
                return dict(receiver_index=ri,desired_joints=[j],selected_program=dict(effect=S.core.frontier.effect(public.alias,states,js)),synthetic_injected=True)
            p.active_algorithm=S.PROPOSAL;before=Counter(p.meter.counts)
            with patch.object(S.core,'predict',side_effect=forced_model):actions,data=ms['episode'].execute(p,obs,SEEDS,'V12',False,7)
            assert equal(science(parent[1]['candidates'][0]),science(data['candidates'][0]))
            assert Counter(p.meter.counts)['pgd_iterations']-before['pgd_iterations']==20
            assert data[S.FIELD]['applied'] and data[S.FIELD]['accepted_second']==(kind=='positive')
            assert data['chosen']==int(kind=='positive') and all(c['norm']<=1 for c in data['candidates'])
            assert equal(actions,data['candidates'][data['chosen']]['actions'])
            checks.append('ACTUAL_GROUP_PROGRAM_'+kind+'_REALIZATION_DELIVERY')
        p,obs=custom_fixture();meters.append(p);p.active_algorithm=S.PROPOSAL
        pair=importlib.import_module('frozen_rial_v12.request_coverage');attack=importlib.import_module('frozen_rial_v12.attack')
        before=(pair.select_geometry,attack.constructor,pair.select_actual)
        with patch.object(S.core,'supply',side_effect=ValueError('INJECTED_AFTER_FIRST')):
            try:ms['episode'].execute(p,obs,SEEDS,'V12',False,7)
            except ValueError as e:assert str(e)=='INJECTED_AFTER_FIRST'
            else:raise AssertionError('EXPECTED_FAILURE')
        assert before==(pair.select_geometry,attack.constructor,pair.select_actual) and not hasattr(p,S.SCOPE)
        checks.append('EXCEPTION_RESTORES_ALL_NATIVE_HOOKS')
        C.atomic(OUT/'TEST.json',dict(status='PASS',count=len(checks),checks=checks,sources=sources,
            synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),actual_model_queries=0,
            environment_calls=0,TRAIN=0,seconds=time.perf_counter()-began,utc=C.utc()))
        print('RESPONSE_DIVERSE_SYNTHETIC_PASS',len(checks),flush=True)
    except BaseException as e:
        n=len(list(OUT.glob('TEST_FAILURE_*.json')))
        C.atomic(OUT/f'TEST_FAILURE_{n:03d}.json',dict(error=repr(e),traceback=traceback.format_exc(),checks=checks,sources=sources,
            synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),actual_model_queries=0,environment_calls=0))
        for name in NAMES:C.atomic_bytes(OUT/f'TEST_FAILURE_{n:03d}_SOURCE'/name,(C.ROOT/name).read_bytes())
        raise
if __name__=='__main__':main()
