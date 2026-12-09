import numpy as np
from .plan import PACKAGE
from .storage import read,read_trajectory

def fixture(alias):
    index=next(x for x in read(PACKAGE/'fixtures/INDEX.json') if x['environment']==alias)
    return read_trajectory(PACKAGE/'fixtures',dict(trajectory_json=index['path_json'],trajectory_arrays=index['path_arrays']))
def check_cpu(public,alias):
    from .methods import execute
    from frozen_rial_v12.attack import compact
    from frozen_rial_v12.runtime import equal
    f=fixture(alias);_,d=execute(public,f['observations'],f['seeds'],'V12',t=f['t']);actual=compact(public,d);old=f['expected']

    checked=[]
    for k,v in actual.items():
        if k in old:
            if not equal(v,old[k]):raise AssertionError(('V12_CPU_SOURCE_MISMATCH',alias,k))
            checked.append(k)
    return dict(environment=alias,status='PASS',source=f['source'],t=f['t'],checked=checked,new_environment_steps=0)
def compare_cuda_fixture(public,alias):
    from .methods import execute
    from frozen_rial_v12.runtime import equal
    f=fixture(alias);_,d=execute(public,f['observations'],f['seeds'],'V12',t=f['t']);old=f['expected']
    oldq=np.asarray(old['q'],np.float32)
    if not np.allclose(d['q'],oldq,rtol=1e-5,atol=1e-5):raise AssertionError(('CPU_CUDA_NORMAL_Q_TOLERANCE',alias))
    result=dict(environment=alias,method='V12_CPU_FIXTURE_CUDA_PORT',status='PASS_FINITE_NUMERIC_CHECK',q_max_abs=float(np.max(np.abs(d['q']-oldq))),
       tolerance=dict(Q_rtol=1e-5,Q_atol=1e-5),trigger_changed=d['trigger']!=old['trigger'],receiver_changed=d['receiver']!=old['receiver'],
       chosen_changed=d['chosen']!=old['chosen'],actual_response_changed=not equal(d['candidates'][d['chosen']]['signature'] if d['candidates'] else d['normal_signature'],
             old['candidates'][old['chosen']]['signature'] if old['candidates'] else old['normal_signature']),
       scope='Finite normal-Q check plus recorded discrete drift. Not bitwise CPU/GPU identity or native soundness.')
    return result
