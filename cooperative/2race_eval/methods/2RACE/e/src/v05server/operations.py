import os,signal
from pathlib import Path
from rial_eval.storage import read,atomic,utc
from rial_eval.processes import identity
from .contract import RUN_ID

def record(run):
 r=identity(os.getpid(),run);r.update(run_id=RUN_ID,role='single_worker')
 atomic(Path(run)/'PROCESS.json',r);return r
def live(run):
 p=Path(run)/'PROCESS.json'
 if not p.exists():return None
 r=read(p)
 try:cur=identity(r['pid'],run)
 except (FileNotFoundError,ProcessLookupError):return None
 args=cur['argv'];rp=str(Path(run).resolve())
 module=any(args[i:i+2]==['-m','v05server'] for i in range(len(args)-1))
 runarg=any(args[i:i+2]==['--run',rp] for i in range(len(args)-1))
 valid=(r['run_id']==RUN_ID and r['run']==rp and cur['uid']==r['uid']==os.getuid()
  and r['start_ticks']==cur['start_ticks'] and r['pgid']==cur['pgid'] and module and runarg)
 return r if valid else None
def stop(run,mode,confirm=None):
 if mode=='kill' and confirm!=RUN_ID:raise ValueError('EXACT_RUN_ID_REQUIRED_FOR_KILL')
 r=live(run)
 atomic(Path(run)/'STOP.json',dict(mode=mode,utc=utc(),run_id=RUN_ID))
 sent=[]
 if r and mode in ('interrupt','kill'):

  now=live(run)
  if now and now['pid']==r['pid']:
   os.kill(r['pid'],signal.SIGINT if mode=='interrupt' else signal.SIGKILL);sent=[r['pid']]
 receipt=dict(mode=mode,verified_pid=None if not r else r['pid'],signalled_pids=sent,
  committed_results_preserved=True,unflushed_cost='UNKNOWN' if sent else 'NOT_APPLICABLE')
 atomic(Path(run)/'STOP_RECEIPT.json',receipt);return receipt
