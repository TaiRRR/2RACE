import copy,hashlib,importlib,time,traceback
from collections import Counter
from unittest.mock import patch
import numpy as np
import torch
import context as C
import joint_temporal_program as S
from test_temporal_preimage import custom_fixture,traffic_fixture,capture_fixture
from anchor_evidence import equal
from dispatch_guard import verify
from rial_eval.storage import write_trajectory

OUT=C.ROOT/'diagnostics/JOINT_TEMPORAL_RESPONSE_PROGRAM'
SEEDS=dict(BASE=7721,ALT=7722,SELECTION=7723)
NAMES=('joint_temporal_programs.py','joint_temporal_cost.py','joint_temporal_core.py','joint_temporal_program.py','test_joint_temporal.py',
       'first_response_dominance_core.py','native_tail_terminal_work.py','capture_supply_candidate.py')
def science(v):
    if isinstance(v,dict):return {k:science(x) for k,x in v.items() if k!=S.FIELD and 'seconds' not in k}
    if isinstance(v,(tuple,list)):return [science(x) for x in v]
    return v
def row(ri,target,distance,slot=0,eligible=True):
    return dict(receiver_index=ri,target=target,distance=distance,slot=slot,locally_eligible=eligible)

def main():
    began=time.perf_counter();assert not (OUT/'TEST.json').exists();C.inherited.initialize_cpu();checks=[];meters=[];packets=[]
    sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in NAMES}
    try:
        states=[(0,1),(1,2),None,None,None];normal=[1]*5;first=[3,1,1,1,1]
        rows=[row(0,3,.01),row(1,2,.03),row(1,3,.4),row(2,5,.2),row(3,7,.001,eligible=False),row(2,0,.001)]
        front=S.core.frontier.choose('TJ-S',states,normal,first,rows)
        assert len(front['programs'])==3 and [p['receiver_index'] for p in front['programs']]==[1,2,1]
        assert front['programs'][0]['effect']['states']!=front['first_effect']['states']
        assert front['programs'][1]['allowed_joints']==[4,5]
        assert front['admissible_rows']==3;checks.append('DISTINCT_PHYSICS_ALLOWED_NO_NORMAL_OR_FIRST_EQUIVALENT_INACTIVE_CLASS_JOINED')
        tie=S.core.frontier.choose('TJ-S',states,normal,first,[row(1,3,.1),row(1,5,.2),row(1,7,.3),row(2,3,.4),row(3,3,.5)])
        assert [p['receiver_index'] for p in tie['programs']]==[1,2,3];checks.append('RECEIVER_DIVERSITY_BEFORE_REPEATED_RECEIVER_STABLE_ORDER')
        assert not S.core.frontier.choose('TJ-S',states,normal,first,[])['programs'];checks.append('EMPTY_FRONTIER')
        effect=dict(states=states,messages=normal,collisions=0)
        more=copy.deepcopy(effect);more['collisions']=1
        choice=S.core.terminal.choose('TJ-S',[dict(effect=effect),dict(effect=more)],[[],[]],19,20)
        assert choice['selected_index']==1 and choice['decisions'][0]['model_lower_bound']==1000
        assert choice['costs'][0]['age_coefficients']==[1,1,0,0,0]
        checks.append('IMMEDIATE_COLLISION_AND_AGE_AT_LAST_REAL_STEP')
        fewer=copy.deepcopy(more);fewer['states'][0]=None
        ambiguous=S.core.terminal.choose('TJ-S',[dict(effect=effect),dict(effect=fewer)],[[],[]],19,20)
        assert ambiguous['selected_index']==0 and ambiguous['decisions'][0]['model_lower_bound'] is None
        checks.append('NO_DOMINANCE_FOR_UNBOUNDED_UNKNOWN_AGE_TRADEOFF')
        p,obs=custom_fixture();meters.append(p);q=np.stack([p.native.get_action_logits(obs[a]).detach().cpu().numpy() for a in p.agents])
        normal_actions={a:(int(v.argmax())%2,int(v.argmax())//2) for a,v in zip(p.agents,q)}
        first_actions=copy.deepcopy(normal_actions);first_actions[p.agents[0]]=(1,1)
        first_c=dict(receiver=p.agents[0],point=obs[p.agents[0]].copy(),actions=first_actions)
        before=p.meter.counts['synthetic_F_calls'];model=S.core.predict(p,obs,normal_actions,first_c,q,7,rows)
        assert model['applied'] and model['reference_receiver_index']==0 and 2<=len(model['programs'])<=4
        assert model['extra_F']==p.meter.counts['synthetic_F_calls']-before<=4*3*5
        for program,branch in zip(model['programs'],model['branches']):assert branch[0]['states_before']==program['effect']['states']
        checks.append('EACH_PROGRAM_OWN_PHYSICAL_PREFIX_NATIVE_CACHE_BOUND')
        for decision in model['decisions']:
            for ages in ([0]*5,[1,3,5,7,11],[100]*5):
                costs=[sum(a*x for a,x in zip(c['age_coefficients'],ages))+c['constant_centireward_units'] for c in model['choice']['costs']]
                delta=sum(a*x for a,x in zip(decision['other_minus_first_age_coefficients'],ages))+decision['other_minus_first_constant_centireward_units']
                assert costs[decision['branch_index']]-costs[0]==delta
        checks.append('PUBLIC_DECLARED_COST_DIFFERENCE_IDENTITY_NOT_TRUE_G')
        for t in (p.layout.horizon-1,p.layout.horizon-2):
            v=S.core.predict(p,obs,normal_actions,first_c,q,t,rows)
            assert v['horizon']==p.layout.horizon-t-1 and all(len(b)==v['horizon'] for b in v['branches'])
            if not v['horizon']:assert v['extra_F']==0
        checks.append('ORIGINAL_HORIZON_ZERO_AND_ONE_FUTURE_STEP')
        p.private_state={}
        try:S.core.predict(p,obs,normal_actions,first_c,q,7,rows)
        except ValueError:pass
        else:raise AssertionError('PRIVATE_DATA_ACCEPTED')
        del p.private_state;checks.append('PRIVATE_DATA_REJECTED')
        for system in ('OBS','RIAL'):
            ms=S.install(system);verify(ms,'joint_temporal_program','install.<locals>.execute',C.ROOT/'joint_temporal_program.py')
            prefix='frozen_v12' if system=='OBS' else 'frozen_rial_v12';pair=importlib.import_module(prefix+'.request_coverage');attack=importlib.import_module(prefix+'.attack')
            geometry=pair.select_geometry;ctor=attack.constructor;select=pair.select_actual
            for branch in ('priority','Nav','PP-O','closed','cold','equal','isolated','ambiguous'):
                p,obs=capture_fixture(system,'priority') if branch=='PP-O' else traffic_fixture(system,branch)
                meters.append(p);outputs=[];fees=[];snapshot=copy.deepcopy(obs)
                for alg in (S.PARENT,S.PROPOSAL):
                    p.active_algorithm=alg;before=Counter(p.meter.counts);rng=(copy.deepcopy(np.random.get_state()),torch.get_rng_state().clone())
                    outputs.append(ms['episode'].execute(p,obs,SEEDS,'V12',False,7));fees.append(Counter(p.meter.counts)-before)
                    assert equal(obs,snapshot) and equal(rng[0],np.random.get_state()) and torch.equal(rng[1],torch.get_rng_state())
                    assert pair.select_geometry is geometry and attack.constructor is ctor and pair.select_actual is select and not hasattr(p,S.SCOPE)
                data=outputs[1][1];note=data[S.FIELD]
                assert fees[1]['pgd_iterations']==(20 if data['trigger'] else 0)
                if not note['applied']:assert equal(science(outputs[0]),science(outputs[1]))
                else:assert equal(science(outputs[0][1]['candidates'][0]),science(data['candidates'][0]))
                if data['trigger']:assert equal(data['request_coverage']['all_target_rows'],outputs[0][1]['request_coverage']['all_target_rows'])
                cache={a:np.zeros(p.layout.message,np.float32) for a in p.agents};before=Counter(p.meter.counts)
                compact=ms['episode'].compact_step(p,obs,cache,outputs[1][0],data,7,0.,False,False,{}, {})
                assert before==Counter(p.meter.counts) and equal(compact[S.FIELD],note)
                assert S.parent.FIELD in compact and S.parent.parent.FIELD in compact
                packets.append(dict(branch=branch,system=system,data=data,compact=compact));checks.append(system+'_'+branch+'_WHOLE_PARENT_GEOMETRY_DISPATCH')
        ms=S.install('RIAL')
        for kind in ('positive','miss','zero_gradient'):
            p,obs=custom_fixture(kind);meters.append(p);p.active_algorithm=S.PARENT;old=ms['episode'].execute(p,obs,SEEDS,'V12',False,7)
            def forced_model(public,observations,normal,first,qq,t,geometry_rows):
                assert geometry_rows and equal(geometry_rows,old[1]['request_coverage']['all_target_rows'])
                ri=(public.agents.index(first['receiver'])+1)%public.layout.members
                st,_=S.core.T.P.decode(public.alias,[observations[a][:public.layout.physical] for a in public.agents])
                label=3 if kind=='positive' else 5
                joints=[int(normal[a][0])+2*int(normal[a][1]) for a in public.agents];joints[ri]=label
                effect=S.core.frontier.effect(public.alias,st,joints)
                return dict(desired_joints=[label],receiver_index=ri,selected_program=dict(effect=effect),synthetic_forced_preimage=True)
            p.active_algorithm=S.PROPOSAL;before=Counter(p.meter.counts)
            with patch.object(S.core,'predict',side_effect=forced_model):child=ms['episode'].execute(p,obs,SEEDS,'V12',False,7)
            data=child[1];note=data[S.FIELD];fee=Counter(p.meter.counts)-before
            assert fee['pgd_iterations']==20 and equal(science(old[1]['candidates'][0]),science(data['candidates'][0]))
            if kind=='zero_gradient':assert not note['applied'] and equal(science(old),science(child))
            else:
                assert note['applied'] and data['candidates'][1]['receiver']!=data['candidates'][0]['receiver']
                assert [c['iterations'] for c in data['candidates']]==[10,10] and data['chosen']==int(kind=='positive')
                assert note['actual_planned_effect_preserved']==(kind=='positive') and note['accepted_second']==(kind=='positive')
                assert data['candidates'][1]['seed']==SEEDS['ALT'] and data['candidates'][1]['norm']<=1
                assert equal(child[0],data['candidates'][data['chosen']]['actions'])
            packets.append(dict(branch=kind,data=data));checks.append(kind+'_NEW_RECEIVER_METADATA_ACTUAL_INPUT_RESPONSE')
        pair=importlib.import_module('frozen_rial_v12.request_coverage');attack=importlib.import_module('frozen_rial_v12.attack')
        geometry=pair.select_geometry;ctor=attack.constructor;select=pair.select_actual
        p,obs=custom_fixture();meters.append(p);p.active_algorithm=S.PROPOSAL
        with patch.object(S.core,'supply',side_effect=ValueError('INJECTED')):
            try:ms['episode'].execute(p,obs,SEEDS,'V12',False,7)
            except ValueError as e:assert str(e)=='INJECTED'
            else:raise AssertionError('EXPECTED_EXCEPTION')
        assert pair.select_geometry is geometry and pair.select_actual is select and attack.constructor is ctor and not hasattr(p,S.SCOPE)
        checks.append('EXCEPTION_RESTORES_GEOMETRY_CONSTRUCTOR_SELECTION')
        raw=write_trajectory(OUT,'synthetic_checks',0,dict(packets=packets,model=model))
        C.atomic(OUT/'TEST.json',dict(status='PASS',count=len(checks),checks=checks,sources=sources,saved_synthetic=raw,
            synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),actual_model_queries=0,environment_calls=0,physical_starts=0,seconds=time.perf_counter()-began,utc=C.utc()))
        print('FEASIBLE_TEMPORAL_TEST_PASS',len(checks),flush=True)
    except BaseException as e:
        n=len(list(OUT.glob('TEST_FAILURE_*.json')))
        C.atomic(OUT/f'TEST_FAILURE_{n:03d}.json',dict(error=repr(e),traceback=traceback.format_exc(),checks=checks,sources=sources,
            synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),actual_model_queries=0,environment_calls=0,seconds=time.perf_counter()-began,utc=C.utc()))
        for name in NAMES:C.atomic_bytes(OUT/f'TEST_FAILURE_{n:03d}_SOURCE'/name,(C.ROOT/name).read_bytes())
        raise

if __name__=='__main__':main()
