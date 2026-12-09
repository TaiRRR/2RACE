import shutil
from pathlib import Path
from rial_eval.storage import read,atomic,utc
from rial_eval.forecast import measure_production_record
from .contract import configurations
GB=1000**3
RESERVE=5*GB

def smoke_forecast(run,rows):
 estimates=[]
 for system in ('OBS','RIAL'):
  for env in ('Nav','PP-O','PP-D','TJ-S','TJ-L'):
   items=[x for x in rows if x['system']==system and x['result']['task']['environment']==env]
   if not items:raise ValueError('MISSING_SAME_ENV_SMOKE')
   measurements=[measure_production_record(Path(run)/'smoke'/system,x['result']) for x in items]
   rates=[x['production_format_bytes']/x['steps'] for x in measurements]
   peak=max(x['production_format_bytes'] for x in measurements)
   maxsteps=sum(c['episodes']*c['horizon'] for c in configurations() if (c['system'],c['environment'])==(system,env))
   estimates.append(dict(system=system,environment=env,max_production_compressed_bytes_per_step=max(rates),
    largest_production_record_bytes=peak,planned_max_steps=maxsteps,
    projected_raw_bytes=2*max(rates)*maxsteps,
    projected_serial_seconds=2*max(x['result']['episode_seconds']/x['result']['steps_count'] for x in items)*maxsteps))
 result=dict(status='MEASURED_HEURISTIC_NOT_BOUND',revision='STORAGE150_R2_DUAL_FIXED_SCOPE',environment_estimates=estimates,
  working_budget_bytes=150*GB,reserve_bytes=RESERVE,co_located_archive_reserved=False,
  projected_raw_bytes=sum(x['projected_raw_bytes'] for x in estimates),
  projected_serial_seconds=sum(x['projected_serial_seconds'] for x in estimates),
  formula='2 * worst production-format smoke rate in same system/environment * pending maximum native steps',
  complete_semantic_arrays_preserved=True,compression_unchanged=True,old_source_raw_copied=False,utc=utc())
 atomic(Path(run)/'RESOURCE_FORECAST_PRODUCTION_R2.json',result);return result

def admit(run,pending):
 run=Path(run);forecast=read(run/'RESOURCE_FORECAST_PRODUCTION_R2.json')
 rates={(x['system'],x['environment']):x['max_production_compressed_bytes_per_step'] for x in forecast['environment_estimates']}
 expected=sum(2*rates[(t['system'],t['environment'])]*t['horizon'] for t in pending)
 needed=max(RESERVE,min(150*GB,1.2*expected+RESERVE));free=shutil.disk_usage(run).free
 receipt=dict(status='PASS' if free>=needed else 'PAUSED_STORAGE',free_bytes=free,
  pending_slots=len(pending),projected_pending_raw_bytes=expected,admission_required_bytes=needed,
  estimated_over_150GB=1.2*expected+RESERVE>150*GB,archive_reserved=False,heuristic_not_guarantee=True,utc=utc())
 atomic(run/'RESOURCE_CHECK.json',receipt)
 if free<needed:raise RuntimeError('PAUSED_STORAGE: preserve samples; provide free space')
 return receipt

class SpaceGuard:
 def __init__(self,run):
  self.run=Path(run);f=read(self.run/'RESOURCE_FORECAST_PRODUCTION_R2.json')
  self.peak=max(x['largest_production_record_bytes'] for x in f['environment_estimates'])
  if (self.run/'STORAGE_PEAK.json').exists():self.peak=max(self.peak,read(self.run/'STORAGE_PEAK.json')['peak_bytes'])
 def can_start(self,task):
  free=shutil.disk_usage(self.run).free;need=max(RESERVE,3*self.peak)
  if free>=need:return True
  note=dict(status='PAUSED_LOW_REAL_FREE_SPACE',mode='storage_low',free_bytes=free,reserve_bytes=need,next_task=task['task_id'],new_episode_started=False,utc=utc())
  atomic(self.run/'STORAGE_RUNTIME_PAUSE.json',note);atomic(self.run/'STOP.json',note);return False
 def committed(self,child,result):
  actual=sum((Path(child)/result[k]).stat().st_size for k in ('trajectory_json','trajectory_arrays'))
  if actual>self.peak:self.peak=actual;atomic(self.run/'STORAGE_PEAK.json',dict(peak_bytes=self.peak,task=result['task']['task_id']))
