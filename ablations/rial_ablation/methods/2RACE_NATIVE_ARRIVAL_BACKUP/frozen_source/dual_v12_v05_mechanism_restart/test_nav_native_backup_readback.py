import copy,hashlib,time,traceback
import context as C
import nav_native_backup_program as S
import nav_native_backup_readback_core as R
from anchor_evidence import equal
from rial_eval.storage import read_trajectory
OUT=C.ROOT/'diagnostics/NATIVE_ARRIVAL_BACKUP'
FILES=('nav_native_backup_program.py','nav_native_backup_choice.py','nav_native_backup_value.py','nav_native_backup_readback_core.py','test_nav_native_backup_readback.py')

def main():
    assert not (OUT/'READBACK_TEST.json').exists();start=time.perf_counter();checks=[]
    hashes={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in FILES}
    try:
        for i in range(2):
            case=C.read(OUT/f'CASE_{i:02d}.json');packet=read_trajectory(OUT,dict(zip(('trajectory_json','trajectory_arrays'),case['saved_raw'])))
            task=case['task'];system=task['system'];t=case['actual_t'];result=C.read(C.RUN/system/'results'/(task['task_id']+'.json'));source=read_trajectory(C.RUN/system,result)
            row=copy.deepcopy(packet['compact']);raw=dict(packet['raw_meta'],steps=source['steps'][:t]+[row]);rp=dict(search={t:packet['case']['original_seeds']})
            R.validate_row(raw,row,rp);checks.append(system+'_ACTUAL_SELECTION_AND_PARENT_CONSTRUCTIONS_PASS')
            import numpy as np
            from anchor_evidence import inputs
            note=row[S.FIELD];cache=[[(v,np.asarray(row['q'][j],np.float32))] for j,v in enumerate(inputs(raw,row))];misses=[]
            for vv,qq in zip(note['virtual_inputs'],note['virtual_Q']):
                for j,(x,q) in enumerate(zip(vv,qq)):
                    hit=next((oldq for old,oldq in cache[j] if np.array_equal(x,old)),None)
                    if hit is None:misses.append((x,q));cache[j].append((x,q))
                    else:assert np.array_equal(hit,q)
            assert len(misses)==note['extra_F']>0
            frames=packet['frames'][-len(misses):]
            assert len(packet['frames'])==case['costs']['victim_F_calls']
            for (x,q),frame in zip(misses,frames):assert not frame['gradient'] and np.array_equal(x,frame['input']) and np.array_equal(q,frame['Q'])
            checks.append(system+'_ACTUAL_REFERENCE_FORWARD_FRAMES')

            def reject(name,fn):
                bad=copy.deepcopy(row);fn(bad)
                try:R.validate_row(dict(raw,steps=raw['steps'][:-1]+[bad]),bad,rp)
                except (ValueError,AssertionError,IndexError,KeyError,TypeError):checks.append(system+'_REJECT_'+name)
                else:raise AssertionError('CORRUPTION_ACCEPTED_'+name)
            reject('TIME',lambda r:r[S.FIELD].update(actual_t=t+1))
            reject('PARENT',lambda r:r[S.FIELD].update(parent='WRONG'))
            reject('HORIZON',lambda r:r[S.FIELD]['calculation'].update(remaining_horizon=999))
            reject('BOUND',lambda r:r[S.FIELD]['calculation'].update(lower=9999))
            reject('WORLD_COST',lambda r:r['costs'].update(nav_backup_worlds=-1))
            reject('ORIGINAL_CHOICE',lambda r:r[S.FIELD].update(original=r[S.FIELD]['chosen']))
            reject('FINAL_CHOICE',lambda r:r.update(chosen=1-r['chosen']))
            reject('PARENT_DELIVERY',lambda r:r[S.FIELD]['parent_response']['env_actions'].__setitem__(0,99))
            reject('PGD',lambda r:r['candidates'][0].update(iterations=11))
            reject('ALT_SEED',lambda r:r['candidates'][1].update(seed=-1))
            reject('PAYLOAD',lambda r:r['outbound_payloads'].__setitem__((0,0),999.))
            reject('REFERENCE_INPUT',lambda r:r[S.FIELD]['virtual_inputs'][0][0].__setitem__(0,999.))
            reject('REFERENCE_JOINT',lambda r:r[S.FIELD]['virtual_joints'][0].__setitem__(0,99))
            reject('REFERENCE_F',lambda r:r[S.FIELD].update(extra_F=7))
            reject('REFERENCE_COST',lambda r:r['costs'].update(nav_backup_reference_F=-1))
        C.atomic(OUT/'READBACK_TEST.json',dict(status='PASS',count=len(checks),checks=checks,sources=hashes,model_queries=0,environment_calls=0,TRAIN=0,seconds=time.perf_counter()-start,utc=C.utc()))
        print('NATIVE_BACKUP_READBACK_PASS',len(checks),flush=True)
    except BaseException as e:
        i=len(list(OUT.glob('READBACK_FAILURE_*.json')));C.atomic(OUT/f'READBACK_FAILURE_{i:03d}.json',dict(error=repr(e),traceback=traceback.format_exc(),checks=checks,sources=hashes,model_queries=0,environment_calls=0,utc=C.utc()))
        for n in FILES:C.atomic_bytes(OUT/f'READBACK_FAILURE_{i:03d}_SOURCE'/n,(C.ROOT/n).read_bytes())
        raise
if __name__=='__main__':main()
