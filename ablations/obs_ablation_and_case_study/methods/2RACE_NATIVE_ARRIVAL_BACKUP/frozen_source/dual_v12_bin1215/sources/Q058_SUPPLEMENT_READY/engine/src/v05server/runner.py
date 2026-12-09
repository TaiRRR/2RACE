import json,signal,time,traceback,shutil,sys,os
from pathlib import Path
from collections import Counter
from rial_eval.storage import read,atomic,existing,lock,utc,append
from .contract import *
from .adapter import load,modules
from .sources import imported,key

def index(run):
 rows={}
 for system in ('OBS','RIAL'):
  for p in (Path(run)/system/'results').glob('*.json'):
   r=read(p)
   if r.get('status')=='COMPLETE':rows[r['task']['task_id']]=r
 return rows

def status(run):
 run=Path(run);cfg=configurations();expected=list(tasks(cfg));new=index(run)
 src=imported(run);source_index={key(dict(x['result']['task'],system=x['system'])):x for x in src}
 counts=Counter();pending=[]
 for t in expected:
  if t['task_id'] in new:
   if new[t['task_id']]['task']!=t:raise ValueError('NEW_RESULT_TASK_IDENTITY_DRIFT')
   counts['new_complete']+=1
  elif t['method']!='V12' and key(t) in source_index:counts['specified_baseline_already_complete']+=1
  else:pending.append(t['task_id'])
 costs=Counter();fails=[];attempt_seconds=0.;unknown_cost_attempts=0
 for system in ('OBS','RIAL'):
  for p in (run/system/'attempts').glob('*/*.json'):
   a=read(p);costs.update(a.get('costs',{}))
   attempt_seconds+=a.get('elapsed_seconds',0.)
   unknown_cost_attempts+=int(a.get('unflushed_cost')=='UNKNOWN')
   if a['status']!='COMPLETE':fails.append(dict(path=str(p.relative_to(run)),status=a['status'],error=a.get('error'),costs=a.get('costs'),unflushed=a.get('unflushed_cost')))
 model_costs=read(run/'MODEL_LOAD_COSTS.json') if (run/'MODEL_LOAD_COSTS.json').exists() else []
 for r in model_costs:costs.update(r['costs'])
 state=dict(run_id=RUN_ID,algorithm=ALGORITHM,status='COMPLETE_FIXED_NEW_TASKS' if not pending else 'PAUSED' if (run/'STOP.json').exists() else 'READY' if (run/'SOURCE_BINDING.json').exists() else 'WAITING_SOURCE_IMPORT',
  **counts,planned_slots=len(expected),pending=len(pending),next_task=pending[0] if pending else None,
  failures=len(fails),actual_costs=dict(costs),old_costs_scope='IMPORTED_READ_ONLY_SEPARATE',updated_utc=utc(),
  measured_attempt_seconds=attempt_seconds,unflushed_cost_attempts=unknown_cost_attempts,
  algorithm_search=False,training=False,server_execution='RECORDED_NEW_RESULTS' if new else 'NOT_RUN')
 atomic(run/'STATE.json',state);atomic(run/'COSTS.json',dict(new_actual=dict(costs),model_loads=model_costs,measured_attempt_seconds=attempt_seconds,
  unflushed_cost_attempts=unknown_cost_attempts,accounting='attempt costs + nonnested model loading; worker wall clock overlaps and is separate'))
 atomic(run/'FAILURES.json',fails)
 return state

def r3_receipts(run,binding):
 from rial_eval.numerical import check_r3
 receipt=dict(check_r3('cuda:0'),gpu_uuid=binding['gpu_uuid'],torch_version=binding['torch_version'],torch_cuda_build=binding['torch_cuda_build'],current_driver=binding['current_driver'])
 for system in ('OBS','RIAL'):atomic(Path(run)/system/'JW_ZERO_WEIGHT_R3_GPU_CHECK.json',receipt)
 atomic(Path(run)/'JW_ZERO_WEIGHT_R3_GPU_CHECK.json',receipt)

def _smoke_task(system,env,mid,algorithm):
 method='V12' if algorithm==ALGORITHM else algorithm
 return dict(system=system,environment=env,model_id=mid,algorithm_id=algorithm,method=method,q=.2,
  episode_index=0,config_id=f'{system}_{env}_{mid}_{algorithm}_TECH',initial_id=f'{env}_{mid}_technical0000',
  task_id=f'{system}_{env}_{mid}_{algorithm}_TECH',role='SMOKE',version=VERSION,algorithm_version=ALGORITHM if method=='V12' else 'AUTHOR_NATIVE')

def smoke(run,technical_cpu=False):
 run=Path(run);start=time.perf_counter()
 if technical_cpu:
  import torch
  torch.set_num_threads(1);torch.set_num_interop_threads(1)
  torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
  binding=dict(device_binding_id='LOCAL_CPU_TECHNICAL_ONLY',torch_version=torch.__version__,physical_gpu_index=None,gpu_uuid=None)
  device='cpu'
 else:
  from .device import guard
  binding=guard(run);device='cuda:0'
  r3_receipts(run,binding);atomic(run/'DEVICE_CHECK.json',binding)
 costs=Counter();rows=[]
 with lock(run/'SMOKE.lock'):
  for system in ('OBS','RIAL'):
   for env in ENVIRONMENTS:

    for m in range(3):
     mid=f'model_{m}';ms=modules(system);meter=ms['models'].Meter()
     ms,public,prototype=load(system,env,mid,device,meter,technical_cpu=technical_cpu)

     algorithms=[ALGORITHM]+(MISSING_OBS[env] if system=='OBS' and m==0 else [])
     if system=='OBS':
      from v12eval.plan import random_identity
     else:from rial_eval.plan import random_identity
     rp=random_identity(env,mid,0,technical=True)
     for algorithm in algorithms:
      t=_smoke_task(system,env,mid,algorithm)
      r=ms['episode'].run_episode(public,prototype,run/'smoke'/system,t,rp,binding)
      if r['status']!='COMPLETE':raise RuntimeError('SMOKE_EPISODE_INCOMPLETE')
      rows.append(dict(system=system,result=r))
     costs.update(meter.counts)
  from .space import smoke_forecast
  forecast=smoke_forecast(run,rows)
  receipt=dict(status='CPU_TECHNICAL_PASS_GPU1_NOT_RUN' if technical_cpu else 'PASS',algorithm=ALGORITHM,models=30,
   complete_technical_episodes=len(rows),main_episodes=0,actual_costs=dict(costs),wall_seconds=time.perf_counter()-start,
   device=binding,resource_forecast=forecast,source='exact frozen source + server adapter',scope='technical results excluded from all formal tables')
  atomic(run/('LOCAL_CPU_SMOKE.json' if technical_cpu else 'SMOKE_PASS.json'),receipt)
  return receipt

def run_fixed(run,resume=False):
 run=Path(run);freeze(run)
 if not (run/'SOURCE_BINDING.json').exists():raise RuntimeError('IMPORT_COMPLETED_BASELINES_AND_SOURCE_RANDOM_PLAN_FIRST')
 from .operations import record
 from .device import guard
 from .space import SpaceGuard,admit
 with lock(run/'WORKER.lock'):
  if resume and (run/'STOP.json').exists():
   p=run/'STOP.json';p.rename(run/f'STOP_ARCHIVED_{time.time_ns()}.json')
  elif (run/'STOP.json').exists():raise RuntimeError('STOP_PRESENT_USE_EXPLICIT_RESUME')

  all_tasks=list(tasks());src={key(dict(x['result']['task'],system=x['system'])):x for x in imported(run)}
  pending=[]
  for t in all_tasks:
   if existing(run/t['system'],t) is not None:continue
   if t['method']!='V12' and key(t) in src:continue
   pending.append(t)
  if not pending:return finalize(run)
  if read(run/'SMOKE_PASS.json').get('status')!='PASS':raise RuntimeError('REAL_GPU1_SMOKE_REQUIRED')
  binding=guard(run)
  from .sources import check_source_backends
  check_source_backends(run,binding)
  atomic(run/'DEVICE_CHECK.json',binding);r3_receipts(run,binding)
  record(run);admit(run,pending);space=SpaceGuard(run)
  stopped=False
  def graceful(signum,frame):
   nonlocal stopped
   stopped=True;atomic(run/'STOP.json',dict(mode='SIGTERM_AFTER_EPISODE',utc=utc(),run_id=RUN_ID))
  signal.signal(signal.SIGTERM,graceful)
  started=time.perf_counter();loaded=[]
  append(run/'COMMANDS.jsonl',dict(utc=utc(),argv=sys.argv,cwd=str(Path.cwd()),algorithm=ALGORITHM))
  try:
   for system in ('OBS','RIAL'):
    for env in ENVIRONMENTS:
     for m in range(3):
      mid=f'model_{m}';batch=[t for t in pending if (t['system'],t['environment'],t['model_id'])==(system,env,mid)]
      if not batch:continue
      if stopped or (run/'STOP.json').exists():return status(run)
      ms=modules(system);meter=ms['models'].Meter();load_start=time.perf_counter()
      ms,public,prototype=load(system,env,mid,'cuda:0',meter)
      loaded.append(dict(system=system,environment=env,model_id=mid,wall_seconds=time.perf_counter()-load_start,costs=dict(meter.counts)))
      previous=read(run/'MODEL_LOAD_COSTS.json') if (run/'MODEL_LOAD_COSTS.json').exists() else []
      atomic(run/'MODEL_LOAD_COSTS.json',previous+[loaded[-1]])
      plans=read(run/system/'random'/f'{env}_{mid}.json')['initials']
      for t in batch:
       if stopped or (run/'STOP.json').exists():return status(run)

       if not space.can_start(t):return status(run)
       public.active_algorithm=ALGORITHM
       r=ms['episode'].run_episode(public,prototype,run/system,t,plans[t['episode_index']],binding)
       space.committed(run/system,r)

       atomic(run/'PROGRESS.json',dict(last_task=t['task_id'],completed_utc=utc(),last_return=r['team_return'],run_id=RUN_ID))
   return finalize(run)
  except BaseException as e:
   s=status(run);s.update(status='PAUSED_ERROR',error=repr(e),traceback=traceback.format_exc());atomic(run/'STATE.json',s)
   raise
  finally:
   append(run/'WORKER_WALL_CLOCK.jsonl',dict(utc=utc(),seconds=time.perf_counter()-started,scope='worker span overlaps episodes/model loading; never add to them'))

def finalize(run):
 run=Path(run);final=status(run)
 if final['pending']==0:
  from .export import export
  final['workbook']=export(run,run/'exports/Table1_6_COMPLETE.xlsx')
  atomic(run/'FINAL_REPLY.json',final)
 return final
