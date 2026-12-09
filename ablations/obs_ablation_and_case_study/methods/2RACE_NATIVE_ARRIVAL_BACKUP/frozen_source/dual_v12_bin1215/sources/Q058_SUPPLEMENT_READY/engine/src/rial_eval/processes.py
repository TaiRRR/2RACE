import os, signal, sys
from pathlib import Path
from .storage import read,atomic,utc
from .plan import RUN_ID

def identity(pid,run):
    proc=Path('/proc')/str(pid)
    stat=(proc/'stat').read_text();tail=stat[stat.rfind(')')+2:].split()
    argv=[x.decode(errors='replace') for x in (proc/'cmdline').read_bytes().split(b'\0') if x]
    return dict(pid=pid,uid=proc.stat().st_uid,start_ticks=int(tail[19]),pgid=int(tail[2]),
                run=str(Path(run).resolve()),argv=argv,cmdline=' '.join(argv),run_id=RUN_ID)
def matches(record,run):
    try:cur=identity(record['pid'],run)
    except (FileNotFoundError,ProcessLookupError):return False
    argv=cur['argv'];runarg=any(argv[i:i+2]==['--run',str(Path(run).resolve())] for i in range(len(argv)-1))
    module=any(argv[i:i+2]==['-m','rial_eval'] for i in range(len(argv)-1))
    return (cur['uid']==os.getuid()==record['uid'] and cur['start_ticks']==record['start_ticks'] and
            cur['pgid']==record['pgid'] and record['run']==str(Path(run).resolve()) and
            runarg and module and cur['run_id']==record['run_id'])
def record_process(run,role):
    r=identity(os.getpid(),run);r['role']=role
    atomic(Path(run)/'processes'/f'{os.getpid()}.json',r);return r
def live_processes(run):
    path=Path(run)/'processes'
    return [r for p in path.glob('*.json') if matches(r:=read(p),run)]
def stop(run,mode,confirm=None):
    run=Path(run)
    if mode=='kill' and confirm!=RUN_ID:raise ValueError('EXACT_RUN_CONFIRMATION_REQUIRED')
    atomic(run/'STOP.json',dict(mode=mode,requested_utc=utc(),run_id=RUN_ID))
    records=live_processes(run);sent=[]
    if mode in ('interrupt','kill'):
        sig=signal.SIGINT if mode=='interrupt' else signal.SIGKILL


        for r in sorted(records,key=lambda x:x['role']=='coordinator'):
            if matches(r,run):os.kill(r['pid'],sig);sent.append(r['pid'])
        if mode=='kill':atomic(run/'FORCED_KILL.json',dict(utc=utc(),pids=sent,unflushed_current_cost='UNKNOWN',committed_results='PRESERVED'))
    return dict(mode=mode,verified_pids=[r['pid'] for r in records],signalled=sent)
