from pathlib import Path
import contextlib, datetime, gzip, json, os, pickle, tempfile, time

def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):
    p=Path(p)
    with (gzip.open(p,'rt',encoding='utf-8') if p.suffix=='.gz' else p.open(encoding='utf-8-sig')) as f:return json.load(f)
def atomic_bytes(p,b):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=p.name+'.',suffix='.tmp',dir=p.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(b);f.flush();os.fsync(f.fileno())


        for retry in range(21):
            try:os.replace(tmp,p);break
            except PermissionError:
                if os.name!='nt' or retry==20:raise
                time.sleep(.01)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
def atomic(p,obj):
    b=json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    if str(p).endswith('.gz'):b=gzip.compress(b,compresslevel=5,mtime=0)
    atomic_bytes(p,b)
def append(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a',encoding='utf-8') as f:f.write(json.dumps(obj,ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
@contextlib.contextmanager
def lock(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as f:
        if os.name=='posix':
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        else:
            import msvcrt
            f.seek(0);f.write(b'0');f.flush();f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:yield
        finally:
            if os.name=='posix':fcntl.flock(f,fcntl.LOCK_UN)
            else:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
def existing(run,task):
    p=Path(run)/'results'/f"{task['task_id']}.json"
    if not p.exists():return None
    r=read(p)
    if r['task']!=task or r['status']!='COMPLETE':raise ValueError('COMMITTED_IDENTITY_MISMATCH')
    for key in ('trajectory_json','trajectory_arrays'):
        raw=Path(run)/r[key]
        if not raw.is_file():raise ValueError('COMMITTED_RAW_MISSING: '+str(raw))
    receipt=Path(run)/'tasks'/f"{task['task_id']}.json"
    if not receipt.exists() or read(receipt).get('status')!='COMPLETE':
        atomic(receipt,dict(status='COMPLETE',result=str(p.relative_to(run)),recovered_after_commit=True))
    return r
def write_trajectory(run,tid,attempt,record):
    import io, numpy as np
    arrays={}
    def pack(v):
        if hasattr(v,'detach'):v=v.detach().cpu().numpy()
        if isinstance(v,np.ndarray):
            k='a'+str(len(arrays));arrays[k]=v
            return {'array':k,'dtype':str(v.dtype),'shape':list(v.shape)}
        if isinstance(v,np.generic):return v.item()
        if isinstance(v,dict):return {str(k):pack(x) for k,x in v.items()}
        if isinstance(v,(list,tuple)):return [pack(x) for x in v]
        return v
    meta=pack(record);stem=f'raw/{tid}/attempt_{attempt:03d}'
    b=io.BytesIO();np.savez_compressed(b,**arrays)
    atomic_bytes(Path(run)/(stem+'.npz'),b.getvalue());atomic(Path(run)/(stem+'.json.gz'),meta)
    return stem+'.json.gz',stem+'.npz'
def read_trajectory(run,row):
    import numpy as np
    with np.load(Path(run)/row['trajectory_arrays'],allow_pickle=False) as arrays:
        def unpack(v):
            if isinstance(v,dict):
                if set(v)=={'array','dtype','shape'}:return arrays[v['array']].copy()
                return {k:unpack(x) for k,x in v.items()}
            if isinstance(v,list):return [unpack(x) for x in v]
            return v
        return unpack(read(Path(run)/row['trajectory_json']))
