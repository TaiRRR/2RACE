import ast
import context as C

def main():
    target=C.ROOT/'test_nav_native_backup_readback.py';assert not target.exists()
    s=(C.ROOT/'test_arrival_value_readback.py').read_text('utf-8')
    s=s.replace('import arrival_value_program as S','import nav_native_backup_program as S').replace('import arrival_value_readback_core as R','import nav_native_backup_readback_core as R')
    s=s.replace('REALIZED_ARRIVAL_VALUE_CHOICE','NATIVE_ARRIVAL_BACKUP')
    start=s.index('FILES=');end=s.index('\ndef main()',start)
    s=s[:start]+"FILES=('nav_native_backup_program.py','nav_native_backup_choice.py','nav_native_backup_value.py','nav_native_backup_readback_core.py','test_nav_native_backup_readback.py')\n"+s[end:]
    s=s.replace('arrival_value_worlds','nav_backup_worlds').replace('ARRIVAL_VALUE_READBACK_PASS','NATIVE_BACKUP_READBACK_PASS')
    needle="            reject('PAYLOAD',lambda r:r['outbound_payloads'].__setitem__((0,0),999.))"
    assert needle in s
    s=s.replace(needle,needle+"\n            reject('REFERENCE_INPUT',lambda r:r[S.FIELD]['virtual_inputs'][0][0].__setitem__(0,999.))\n            reject('REFERENCE_JOINT',lambda r:r[S.FIELD]['virtual_joints'][0].__setitem__(0,99))\n            reject('REFERENCE_F',lambda r:r[S.FIELD].update(extra_F=7))\n            reject('REFERENCE_COST',lambda r:r['costs'].update(nav_backup_reference_F=-1))")
    needle="            R.validate_row(raw,row,rp);checks.append(system+'_ACTUAL_SELECTION_AND_PARENT_CONSTRUCTIONS_PASS')"
    assert needle in s
    frame='''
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
'''
    s=s.replace(needle,needle+frame)
    ast.parse(s);C.atomic_bytes(target,s.encode('utf-8'));print('NATIVE_BACKUP_READER_TEST_WRITTEN',flush=True)

if __name__=='__main__':main()
