from pathlib import Path
import json, os, sys, time

os.environ['OPENBLAS_NUM_THREADS']='1'
ROOT=Path(__file__).resolve().parent
ENGINE=ROOT/'sources/Q058_SUPPLEMENT_READY/engine'
sys.path.insert(0,str(ENGINE/'src'))
from rial_eval.storage import atomic,atomic_bytes,append,read,utc,lock,existing
from bins import SYSTEMS,ENVS,BASELINES,Q
MODELS=('model_0','model_1','model_2')
SEED=2026100401
VERSION='BIN1215_CPU_ENGINE_Q058_R3_NS_V1'
PYTHON='E:/ICML27/weakest-link/.venv/Scripts/python.exe'
RUN=ROOT/'run'
DEFAULTS={s:{e:12 if (s,e)==('RIAL','TJ-L') else 6 for e in ENVS} for s in SYSTEMS}
_CPU_BINDING=None

def modules(system):


    from v05server.adapter import modules as inherited
    ms=inherited(system)
    if system=='OBS' and not hasattr(ms['models'],'_bin1215_set_q'):
        original=ms['models'].set_q
        from v05server.contract import phi
        def set_q(public,q):
            values=original(public,q)


            for method in BASELINES[2:]:values[method]=phi('OBS',public.alias,public.model_id,method,q)
            public.phis=values
            return values
        ms['models']._bin1215_set_q=original
        ms['models'].set_q=set_q
        ms['episode'].set_q=set_q
    return ms

def initialize_cpu():
    global _CPU_BINDING
    if _CPU_BINDING is not None:return dict(_CPU_BINDING)
    os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
    os.environ['OPENBLAS_NUM_THREADS']='1'
    import ctypes, numpy as np
    blas=[]


    for p in (Path(np.__file__).resolve().parent.parent/'numpy.libs').glob('*openblas*.dll'):
        lib=ctypes.CDLL(str(p))
        for prefix,suffix in (('',''),('','64_'),('scipy_','64_'),('scipy_','')):
            try:
                get=getattr(lib,prefix+'openblas_get_num_threads'+suffix)
                setter=getattr(lib,prefix+'openblas_set_num_threads'+suffix)
            except AttributeError:continue
            get.restype=ctypes.c_int;get.argtypes=[]
            setter.restype=None;setter.argtypes=[ctypes.c_int]
            before=get();setter(1);after=get()
            if after!=1:raise RuntimeError('NUMPY_BLAS_SINGLE_THREAD_BINDING_FAILED')
            blas.append(dict(library=p.name,before=before,threads=after));break
        else:raise RuntimeError('NUMPY_BLAS_THREAD_API_UNSUPPORTED')
    if os.name=='nt' and not blas:raise RuntimeError('NUMPY_BLAS_SOURCE_NOT_FOUND')
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    _CPU_BINDING=dict(device_binding_id='BIN1215_LOCAL_CPU_FLOAT32_1THREAD',backend='cpu',
        dtype='float32',torch_version=torch.__version__,AMP=False,TF32=False,workers=1,threads=1,
        numpy_BLAS_threads=1,numpy_BLAS_binding=blas,resource_runtime_revision='NUMPY_SINGLE_THREAD_V2')
    return dict(_CPU_BINDING)

def seed(*key):
    import numpy as np
    return int(np.random.SeedSequence([SEED,*key]).generate_state(1)[0])

def random_plan(s,e,m,i,H):
    key=(SYSTEMS.index(s),ENVS.index(e),MODELS.index(m),i)
    return dict(reset_seed=seed(*key,0),future_seed=seed(*key,1),
        search=[{role:seed(*key,2,tt,k) for k,role in enumerate(('BASE','ALT','SELECTION'))} for tt in range(H)],
        source_id=f'BIN1215/{s}/{e}/{m}/{i}',key_contract='system/env/model/initial/absolute_t/role; no q/arm/attempt')

def tasks(nmap,algorithms):
    from v05server.contract import phi,H
    rows=[]
    for s in SYSTEMS:
        for e in ENVS:
            for m in MODELS:
                for a in algorithms:
                    method='V12' if a not in (*BASELINES,'CLEAN') else a
                    qs=(None,) if a=='CLEAN' else Q
                    for q in qs:
                        for i in range(nmap[s][e]):
                            cid=f'{s}_{e}_{m}_{a}_q{q}'
                            rows.append(dict(system=s,environment=e,model_id=m,algorithm_id=a,method=method,q=q,
                                actual_phi=None if a=='CLEAN' else phi(s,e,m,method,q),
                                episode_index=i,initial_id=f'{s}_{e}_{m}_dev{i:02d}',task_id=cid+f'_i{i:02d}',
                                version=VERSION,algorithm_version='AUTHOR_NATIVE_Q058_R3_NS' if method!='V12' else a,
                                role='MAIN_DEV',dataset_role='MAIN_DEV',horizon=H[e]))
    return rows

def write_manifest(path,ts):
    data=''.join(json.dumps(t,ensure_ascii=False,separators=(',',':'))+'\n' for t in ts).encode()
    if path.exists():
        if path.read_bytes()!=data:raise RuntimeError('IMMUTABLE_MANIFEST_CHANGED')
    else:atomic_bytes(path,data)

def read_manifest(path):
    return [json.loads(x) for x in path.read_text('utf-8').splitlines() if x.strip()]

def results(ts, strict=True):
    out=[]
    for t in ts:
        root=RUN/t['system']
        r=existing(root,t)
        if r is None:continue

        if r['phi']!=t['actual_phi'] or r['device']['device_binding_id']!='BIN1215_LOCAL_CPU_FLOAT32_1THREAD':
            raise RuntimeError('RESULT_PHI_BACKEND_MISMATCH')
        out.append(dict(r,raw_valid=True))
    return out

def update_state(**fields):
    p=ROOT/'STATE.json';state=read(p) if p.exists() else {}
    state.update(fields,updated_utc=utc());atomic(p,state)
    return state

def charge(kind,start,**fields):
    append(ROOT/'COST_LEDGER.jsonl',dict(kind=kind,seconds=time.perf_counter()-start,utc=utc(),**fields))

def all_costs():
    from collections import Counter
    costs=Counter();counts=Counter();seconds=0.;unknown=0
    for s in SYSTEMS:
        for p in (RUN/s/'attempts').glob('*/*.json'):
            r=read(p);costs.update(r.get('costs',{}));counts[r['status']]+=1
            if 'elapsed_seconds' in r:seconds+=r['elapsed_seconds']
            elif r['status']!='RUNNING':unknown+=1
    loadpath=ROOT/'MODEL_LOAD_COSTS.jsonl'
    if loadpath.exists():
        for line in loadpath.read_text('utf-8').splitlines():
            costs.update(json.loads(line)['costs'])
    return dict(costs=dict(costs),attempt_status=dict(counts),episode_inclusive_seconds=seconds,
        unflushed_unknown_attempts=unknown,not_additive_with_worker_wall=True)
