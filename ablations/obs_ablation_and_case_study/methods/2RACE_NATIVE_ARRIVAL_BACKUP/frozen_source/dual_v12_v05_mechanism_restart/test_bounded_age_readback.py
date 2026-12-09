import copy,hashlib,time,traceback
from collections import Counter
from types import SimpleNamespace,ModuleType
from unittest.mock import patch
import numpy as np
import context as C
import bounded_age_candidate as S
import bounded_age_readback_core as R
from anchor_evidence import inputs,equal
from rial_eval.storage import read_trajectory
from public_prefix_option import expected_inputs
OUT=C.ROOT/'diagnostics/PUBLIC_AGE_BOUNDED_PROGRAM_COST'
NAMES=('bounded_age_candidate.py','bounded_age_program.py','bounded_program_cost.py','public_traffic_age_support.py','bounded_age_readback_core.py','test_bounded_age_readback.py')

def main():
    assert not (OUT/'READBACK_TEST.json').exists();began=time.perf_counter();checks=[]
    hashes={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in NAMES}
    try:
        case=C.read(OUT/'CASE_00.json');packet=read_trajectory(OUT,dict(zip(('trajectory_json','trajectory_arrays'),case['saved_raw'])))
        raw=packet['raw_meta'];row=copy.deepcopy(packet['compact']);t=row['t'];row.pop('reward',None)
        result=C.results([case['task']])[0];source=read_trajectory(C.RUN/'RIAL',result);support=S.age.AgeSupport(case['task']['environment'])
        for prior in source['steps'][:t]:
            support.observe([x[:raw['layout']['physical']] for x in inputs(source,prior)],int(prior['t']))
            support.advance(list(map(int,prior['actual_response']['env_actions'])),int(prior['t']))
        observation=support.observe([x[:raw['layout']['physical']] for x in inputs(raw,row)],t)
        propagations=support.advance(list(map(int,row['actual_response']['env_actions'])),t)
        rp=dict(search={t:packet['case']['original_seeds']})
        R.validate_row(raw,row,rp,observation,propagations);checks.append('PAID_FULL_PRODUCTION_PACKET_CAUSAL_HISTORY_AND_NATIVE_AUDIT')
        m=row[S.parent.FIELD]['supply']['model'];frames=packet['frames']
        for x,q in zip(m['frontier']['reference']['inputs'],m['frontier']['reference']['Q']):
            assert any(f['gradient'] and equal(f['input'],x) and equal(f['Q'],q) for f in frames)
        for branch in m['branches']:
            for step in branch:
                for x,q in zip(expected_inputs(raw['task']['environment'],step),step['Q']):
                    assert any(equal(f['input'],x) and equal(f['Q'],q) for f in frames)
        checks.append('ALL_MODEL_QUERIES_BOUND_TO_ACTUAL_NATIVE_FRAMES')
        def reject(name,fn):
            bad=copy.deepcopy(row);fn(bad)
            try:R.validate_row(raw,bad,rp,observation,propagations)
            except (ValueError,AssertionError,IndexError,KeyError,TypeError):checks.append('REJECT_'+name)
            else:raise AssertionError('CORRUPTION_ACCEPTED_'+name)
        reject('TIME',lambda r:r[S.FIELD].update(actual_t=t+1))
        reject('PARENT',lambda r:r[S.FIELD].update(parent='WRONG'))
        reject('AGE_SUPPORT',lambda r:r[S.FIELD]['observation'].update(bounds=[None]*5))
        reject('PUBLIC_TRANSITION',lambda r:r[S.FIELD].update(public_propagations=0))
        reject('COMPARISON',lambda r:r[S.FIELD]['model_comparisons'][0].update(new=99))
        reject('AGE_FEE',lambda r:r['costs'].update(bounded_age_choice_changes=0))
        reject('ALT_SEED',lambda r:r['candidates'][1].update(seed=-1))
        reject('PGD',lambda r:r['candidates'][1].update(iterations=11))
        reject('FRONTIER_FEE',lambda r:r['costs'].update(response_diverse_frontier_B=-1))
        reject('MODEL_F',lambda r:r[S.parent.FIELD]['supply']['model'].update(extra_F=9999))
        reject('JACOBIAN_NAN',lambda r:r[S.parent.FIELD]['supply']['model']['frontier']['reference']['jacobian'].__setitem__((0,0,0),float('nan')))
        reject('COVERAGE',lambda r:r[S.parent.FIELD]['supply']['model']['frontier'].update(selected_indices=[]))
        reject('MODEL_COST',lambda r:r[S.parent.FIELD]['supply']['model']['choice'].update(selected_index=999))
        reject('DELIVERED_PAYLOAD',lambda r:r['outbound_payloads'].__setitem__((0,0),999.))
        reject('ACCEPT',lambda r:r[S.parent.FIELD].update(accepted_second=not r[S.parent.FIELD]['accepted_second']))
        reject('GROUP',lambda r:r[S.parent.FIELD]['supply']['rows'][0].update(desired_joints=[]))

        T=S.parent.core.T;counts=Counter();failure=[False]
        class Meter:
            def add(self,k,v=1):counts[k]+=v
        def execute(p,obs,seeds,method,reference=False,t=0):
            assert p.active_algorithm==S.PARENT
            if failure[0]:raise ValueError('SYNTHETIC_EXECUTION_FAILURE')
            return {a:(0,0) for a in p.agents},dict(trigger=False,candidates=[])
        ep=ModuleType('isolated_episode');ep.execute=execute;ep.compact_step=lambda p,o,c,a,d,*xs,**kw:dict()
        exec('def run_episode(): pass',ep.__dict__)
        ms=dict(methods=SimpleNamespace(execute=execute),episode=ep)
        p=SimpleNamespace(active_algorithm=S.PROPOSAL,alias='TJ-S',layout=SimpleNamespace(physical=len(T.observations('TJ-S',[None]*5)[0])),agents=list(range(5)),meter=Meter())
        obs=dict(enumerate(T.observations('TJ-S',[None]*5)));original=S.parent.core.terminal.choose
        with patch.object(S.parent,'install',return_value=ms):
            S.install('RIAL');ids=[]
            for iteration in range(2):
                a,d=ep.execute(p,obs,{},'V12',False,0);ids.append(getattr(p,S.MEMORY))
                assert d[S.FIELD]['observation']['bounds']==[None]*5 and getattr(p,S.MEMORY).next_t==1
                assert equal(ep.compact_step(p,obs,{},a,d)[S.FIELD],d[S.FIELD])
            assert ids[0] is not ids[1];checks.append('SHARED_PUBLIC_OBJECT_TWO_EPISODE_T0_RESET_NO_HISTORY_LEAK')
            failure[0]=True
            try:ep.execute(p,obs,{},'V12',False,1)
            except ValueError as e:assert str(e)=='SYNTHETIC_EXECUTION_FAILURE'
            else:raise AssertionError('EXPECTED_EXCEPTION')
            assert p.active_algorithm==S.PROPOSAL and S.parent.core.terminal.choose is original
            failure[0]=False;ep.execute(p,obs,{},'V12',False,0)
            checks.append('EXCEPTION_RESTORES_HOOKS_AND_NEW_ATTEMPT_RESETS_HISTORY')
        C.atomic(OUT/'READBACK_TEST.json',dict(status='PASS',count=len(checks),checks=checks,sources=hashes,
            actual_new_model_queries=0,environment_calls=0,TRAIN=0,pure_interval_receipt=str(OUT/'PURE_TEST.json'),seconds=time.perf_counter()-began,utc=C.utc()))
        print('BOUNDED_AGE_READBACK_PASS',len(checks),flush=True)
    except BaseException as e:
        i=len(list(OUT.glob('READBACK_FAILURE_*.json')))
        C.atomic(OUT/f'READBACK_FAILURE_{i:03d}.json',dict(error=repr(e),traceback=traceback.format_exc(),checks=checks,sources=hashes,actual_new_model_queries=0,environment_calls=0,seconds=time.perf_counter()-began,utc=C.utc()))
        for n in NAMES:C.atomic_bytes(OUT/f'READBACK_FAILURE_{i:03d}_SOURCE'/n,(C.ROOT/n).read_bytes())
        raise
if __name__=='__main__':main()
