import copy,hashlib,time,traceback
from collections import Counter
from dataclasses import asdict
import numpy as np
import context as C
import response_diverse_candidate as S
import response_diverse_readback_core as R
from test_temporal_preimage import traffic_fixture,capture_fixture
from rial_eval.storage import read_trajectory
from dispatch_guard import verify
from anchor_evidence import equal
from public_prefix_option import expected_inputs
OUT=C.ROOT/'diagnostics/PUBLIC_RESPONSE_DIVERSE_PROGRAM'
NAMES=('response_diverse_candidate.py','response_diverse_readback_core.py','response_diverse_saved_model.py','response_diverse_frontier.py','response_diverse_core.py','test_response_diverse_readback.py')
def main():
    assert not (OUT/'READBACK_TEST.json').exists();start=time.perf_counter();checks=[];meters=[];C.inherited.initialize_cpu()
    hashes={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in NAMES}
    try:
        for i in (0,1):
            case=C.read(OUT/f'CASE_{i:02d}.json');saved=read_trajectory(OUT,dict(zip(('trajectory_json','trajectory_arrays'),case['saved_raw'])))
            raw=saved['raw_meta'];row=copy.deepcopy(saved['compact']);row.pop('reward',None);rp=dict(search={row['t']:saved['case']['original_seeds']})
            R.validate_row(raw,row,rp);checks.append(f'PAID{i}_FULL_SOURCE_AND_COST_READBACK')
            m=row[S.FIELD]['supply']['model'];ref=m['frontier']['reference'];frames=saved['frames']
            for x,q in zip(ref['inputs'],ref['Q']):assert any(f['gradient'] and equal(f['input'],x) and equal(f['Q'],q) for f in frames)
            for branch in m['branches']:
                for step in branch:
                    for x,q in zip(expected_inputs(raw['task']['environment'],step),step['Q']):
                        assert any(equal(f['input'],x) and equal(f['Q'],q) for f in frames),'BIND_TO_ACTUAL_NATIVE_QUERY_FRAME'
            checks.append(f'PAID{i}_ALL_RECORDED_MODEL_Q_BOUND_TO_NATIVE_FRAMES')
            def reject(name,fn):
                bad=copy.deepcopy(row);fn(bad)
                try:R.validate_row(raw,bad,rp)
                except (ValueError,AssertionError,IndexError,KeyError,TypeError):checks.append(f'PAID{i}_REJECT_'+name)
                else:raise AssertionError('CORRUPTION_ACCEPTED_'+name)
            reject('TIME',lambda r:r[S.FIELD].update(actual_t=r['t']+1))
            reject('PARENT',lambda r:r[S.FIELD].update(parent='WRONG'))
            reject('ALT_SEED',lambda r:r['candidates'][1].update(seed=-1))
            reject('PGD',lambda r:r['candidates'][1].update(iterations=11))
            reject('FEE',lambda r:r['costs'].update(response_diverse_frontier_B=-1))
            reject('MODEL_F',lambda r:r[S.FIELD]['supply']['model'].update(extra_F=9999))
            reject('JACOBIAN_NAN',lambda r:r[S.FIELD]['supply']['model']['frontier']['reference']['jacobian'].__setitem__((0,0,0),float('nan')))
            reject('RESPONSE_COVERAGE',lambda r:r[S.FIELD]['supply']['model']['frontier'].update(selected_indices=[]))
            reject('MODEL_SUCCESSOR',lambda r:r[S.FIELD]['supply']['model']['branches'][0][0].update(states_before=[None]*len(raw['agent_order'])))
            reject('MODEL_COST',lambda r:r[S.FIELD]['supply']['model']['choice'].update(selected_index=999))
            reject('DELIVERED_PAYLOAD',lambda r:r['outbound_payloads'].__setitem__((0,0),999.))
            if row[S.FIELD]['applied']:
                reject('ACCEPT',lambda r:r[S.FIELD].update(accepted_second=not r[S.FIELD]['accepted_second']))
                reject('GROUP',lambda r:r[S.FIELD]['supply']['rows'][0].update(desired_joints=[]))
        for system in ('OBS','RIAL'):
            ms=S.install(system);verify(ms,'response_diverse_candidate','install.<locals>.execute',C.ROOT/'response_diverse_candidate.py')
            for branch in ('priority','PP-O','closed','cold','equal','isolated','ambiguous'):
                p,obs=capture_fixture(system,'priority') if branch=='PP-O' else traffic_fixture(system,branch);meters.append(p)
                p.active_algorithm=S.PROPOSAL;seeds=dict(BASE=7721,ALT=7722,SELECTION=7723);before=Counter(p.meter.counts)
                actions,data=ms['episode'].execute(p,obs,seeds,'V12',False,7);fees=Counter(p.meter.counts)-before
                cache={a:np.zeros(p.layout.message,np.float32) for a in p.agents}
                row=ms['episode'].compact_step(p,obs,cache,actions,data,7,0.,False,False,{},dict(fees));row.pop('reward',None)
                raw=dict(task=dict(system=system,environment=p.alias,horizon=p.layout.horizon),layout=asdict(p.layout),agent_order=list(p.agents))
                R.validate_row(raw,row,dict(search={7:seeds}));checks.append(system+'_'+branch+'_FORMAL_DISPATCH_READBACK')
        C.atomic(OUT/'READBACK_TEST.json',dict(status='PASS',count=len(checks),checks=checks,sources=hashes,actual_new_model_queries=0,environment_calls=0,
            synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),seconds=time.perf_counter()-start,utc=C.utc()))
        print('RESPONSE_DIVERSE_READBACK_PASS',len(checks),flush=True)
    except BaseException as e:
        i=len(list(OUT.glob('READBACK_FAILURE_*.json')));C.atomic(OUT/f'READBACK_FAILURE_{i:03d}.json',dict(error=repr(e),traceback=traceback.format_exc(),checks=checks,sources=hashes,
            actual_new_model_queries=0,environment_calls=0,synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),seconds=time.perf_counter()-start,utc=C.utc()))
        for n in NAMES:C.atomic_bytes(OUT/f'READBACK_FAILURE_{i:03d}_SOURCE'/n,(C.ROOT/n).read_bytes())
        raise
if __name__=='__main__':main()
