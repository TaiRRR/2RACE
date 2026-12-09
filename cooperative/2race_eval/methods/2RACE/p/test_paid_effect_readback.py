import copy,hashlib,time,traceback
import context as C
import paid_effect_program as S
import paid_effect_readback_core as R
from anchor_evidence import inputs
from rial_eval.storage import read_trajectory
OUT=C.ROOT/'diagnostics/PAID_EFFECT_COST_CONSISTENCY'
FILES=('paid_effect_program.py','paid_effect_choice.py','paid_effect_readback_core.py','test_paid_effect_readback.py')

def main():
    assert not (OUT/'READBACK_TEST.json').exists();start=time.perf_counter();checks=[]
    hashes={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in FILES}
    try:
        for i in range(2):
            case=C.read(OUT/f'CASE_{i:02d}.json');packet=read_trajectory(OUT,dict(zip(('trajectory_json','trajectory_arrays'),case['saved_raw'])))
            task=case['task'];system=task['system'];t=case['actual_t'];result=C.read(C.RUN/system/'results'/(task['task_id']+'.json'));source=read_trajectory(C.RUN/system,result)
            row=copy.deepcopy(packet['compact']);raw=dict(packet['raw_meta'],steps=source['steps'][:t]+[row]);rp=dict(search={t:packet['case']['original_seeds']})
            support=S.parent.age.AgeSupport(task['environment'])
            for prior in source['steps'][:t]:
                support.observe([x[:raw['layout']['physical']] for x in inputs(source,prior)],prior['t'])
                support.advance(list(map(int,prior['actual_response']['env_actions'])),prior['t'])
            observation=support.observe([x[:raw['layout']['physical']] for x in inputs(raw,row)],t)
            propagations=support.advance(list(map(int,row['actual_response']['env_actions'])),t)
            R.validate_row(raw,row,rp,observation,propagations);checks.append(task['environment']+'_ACTUAL_SELECTION_AND_PARENT_CONSTRUCTIONS_PASS')
            def reject(name,fn):
                bad=copy.deepcopy(row);fn(bad)
                try:R.validate_row(dict(raw,steps=raw['steps'][:-1]+[bad]),bad,rp,observation,propagations)
                except (ValueError,AssertionError,IndexError,KeyError,TypeError):checks.append(task['environment']+'_REJECT_'+name)
                else:raise AssertionError('CORRUPTION_ACCEPTED_'+name)
            reject('TIME',lambda r:r[S.FIELD].update(actual_t=t+1))
            reject('PARENT',lambda r:r[S.FIELD].update(parent='WRONG'))
            reject('BOUND',lambda r:r[S.FIELD]['calculation']['comparison'].update(lower=9999))
            reject('MODEL_MATCH',lambda r:r[S.FIELD]['calculation']['matched_program_indices'].__setitem__(0,[]))
            reject('COST',lambda r:r['costs'].update(paid_effect_program_comparisons=-1))
            reject('ORIGINAL_CHOICE',lambda r:r[S.FIELD].update(original=r[S.FIELD]['chosen']))
            reject('FINAL_CHOICE',lambda r:r.update(chosen=1-r['chosen']))
            reject('PARENT_DELIVERY',lambda r:r[S.FIELD]['parent_response']['env_actions'].__setitem__(0,99))
            reject('PGD',lambda r:r['candidates'][0].update(iterations=11))
            reject('ALT_SEED',lambda r:r['candidates'][1].update(seed=-1))
            reject('PAYLOAD',lambda r:r['outbound_payloads'].__setitem__((0,0),999.))
        C.atomic(OUT/'READBACK_TEST.json',dict(status='PASS',count=len(checks),checks=checks,sources=hashes,model_queries=0,environment_calls=0,TRAIN=0,seconds=time.perf_counter()-start,utc=C.utc()))
        print('PAID_EFFECT_READBACK_PASS',len(checks),flush=True)
    except BaseException as e:
        i=len(list(OUT.glob('READBACK_FAILURE_*.json')));C.atomic(OUT/f'READBACK_FAILURE_{i:03d}.json',dict(error=repr(e),traceback=traceback.format_exc(),checks=checks,sources=hashes,model_queries=0,environment_calls=0,utc=C.utc()))
        for n in FILES:C.atomic_bytes(OUT/f'READBACK_FAILURE_{i:03d}_SOURCE'/n,(C.ROOT/n).read_bytes())
        raise
if __name__=='__main__':main()
