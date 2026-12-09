from pathlib import Path
import gzip,json,pickle,math,shutil,zlib
from collections import Counter
from rial_eval.storage import atomic,atomic_bytes,read
from .contract import *

def key(t):return (t['system'],t['environment'],t['model_id'],t['method'],t.get('q'),t['episode_index'])
def source_path(root,relative):
 root=Path(root).resolve();p=(root/relative).resolve()
 if root not in p.parents or not p.is_file():raise ValueError('INVALID_SOURCE_RAW_PATH: '+str(p))
 return p
def crc(p):
 value=0
 with p.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):value=zlib.crc32(block,value)
 return f'{value:08x}'
def old_methods(system,env):return OBS_OLD[env] if system=='OBS' else RIAL_OLD[env]


IMPORT_COMPATIBILITY_REVISION = 'V05_IMPORT_LEGACY_OBS_R3_COMPAT_1'
R3_REVISION = 'JW_ZERO_WEIGHT_R3'
LEGACY_OBS_CLASS = 'OBS_PRE_R3_COMPLETE_NORMAL_PATH'
_EXPECTED_OBS_PARENT = {'src/frozen_v12/attack.py': {'path': 'src/frozen_v12/attack.py', 'bytes': 12948, 'crc32': 'b4d209b3'}, 'src/perturbation_algs/TempoAlgs.py': {'path': 'src/perturbation_algs/TempoAlgs.py', 'bytes': 4968, 'crc32': 'c8868d63'}, 'src/v12eval/episode.py': {'path': 'src/v12eval/episode.py', 'bytes': 10665, 'crc32': 'ba193484'}}
_EXPECTED_OBS_PATCHED = {'src/frozen_v12/attack.py': {'path': 'src/frozen_v12/attack.py', 'bytes': 13170, 'crc32': '954763c8'}, 'src/perturbation_algs/TempoAlgs.py': {'path': 'src/perturbation_algs/TempoAlgs.py', 'bytes': 5633, 'crc32': 'fa8b142d'}, 'src/v12eval/episode.py': {'path': 'src/v12eval/episode.py', 'bytes': 11828, 'crc32': '26b13b1e'}}

def _timestamp(value):
 from datetime import datetime
 if not isinstance(value,str):raise ValueError('SOURCE_COMPLETION_TIME_MISSING')
 d=datetime.fromisoformat(value.replace('Z','+00:00'))
 if d.tzinfo is None:raise ValueError('SOURCE_COMPLETION_TIME_NOT_ZONED')
 return d

def _legacy_obs_evidence(root,fr,inventory,backend):
 if fr.get('run_id')!='V12_T123_RTX3090_SERVER_GPU1_20260929' or fr.get('method_version')!='V12_CONFIRM002_CUDA_PORT_1':
  raise ValueError('LEGACY_OBS_FREEZE_NOT_RECOGNIZED')
 journal=read(source_path(root,'JW_ZERO_WEIGHT_R3_INSTALL.json'))
 gpu=read(source_path(root,'JW_ZERO_WEIGHT_R3_GPU_CHECK.json'))
 if (journal.get('schema')!=R3_REVISION or journal.get('status')!='APPLIED'
     or journal.get('numerical_revision')!=R3_REVISION
     or journal.get('parent_revision')!='REPORT_MONITOR_R1+STORAGE150_R2'
     or journal.get('scientific_task_identity_preserved') is not True
     or journal.get('original_failure')!='TJ-L_model0_JW_q0.5_episode0056'):
  raise ValueError('LEGACY_OBS_R3_INSTALL_LINEAGE_INVALID')
 cutoff=journal.get('created_utc');_timestamp(cutoff)
 old_count=journal.get('existing_result_file_count')
 if not isinstance(old_count,int) or old_count<0:raise ValueError('LEGACY_OBS_INSTALL_RESULT_COUNT_INVALID')
 if gpu.get('status')!='PASS' or gpu.get('numerical_revision')!=R3_REVISION or gpu.get('physical_gpu_index')!=1:
  raise ValueError('LEGACY_OBS_R3_GPU_CHECK_NOT_PASS')
 for oldkey,newkey in (('gpu_uuid','actual_gpu_uuid'),('torch_version','torch_version'),
                       ('torch_cuda_build','torch_cuda_build'),('current_driver','current_driver')):
  if gpu.get(oldkey)!=backend.get(newkey):raise ValueError('LEGACY_OBS_R3_GPU_BACKEND_MISMATCH: '+oldkey)
 backup=(root.parent.parent/journal['backup_root']).resolve()
 if (root/'numerical_updates').resolve() not in backup.parents or not backup.is_dir():
  raise ValueError('LEGACY_OBS_R3_BACKUP_PATH_INVALID')
 parent=read(source_path(backup,'parent_runtime_inventory.json'))
 patched=read(source_path(backup,'patched_runtime_inventory.json'))
 pmap={x['path']:x for x in parent['files']};nmap={x['path']:x for x in patched['files']}
 if len(pmap)!=len(parent['files']) or len(nmap)!=len(patched['files']) or set(pmap)!=set(nmap):
  raise ValueError('LEGACY_OBS_R3_INVENTORY_STRUCTURE_CHANGED')
 for name,entry in _EXPECTED_OBS_PARENT.items():
  if pmap.get(name)!=entry:raise ValueError('LEGACY_OBS_PARENT_SOURCE_NOT_RECOGNIZED: '+name)
 for name,entry in _EXPECTED_OBS_PATCHED.items():
  if nmap.get(name)!=entry:raise ValueError('LEGACY_OBS_PATCHED_SOURCE_NOT_RECOGNIZED: '+name)
 if any(pmap[k]!=nmap[k] for k in pmap if k not in _EXPECTED_OBS_PARENT):
  raise ValueError('LEGACY_OBS_R3_CHANGED_UNRELATED_SOURCE')
 if inventory!=nmap:raise ValueError('LEGACY_OBS_CURRENT_SOURCE_IDENTITY_DRIFT')
 configs={c['config_id']:c for c in fr['configurations']}
 return dict(cutoff=cutoff,existing_result_file_count=old_count,configs=configs,
             install_receipt=str(root/'JW_ZERO_WEIGHT_R3_INSTALL.json'),
             gpu_check_receipt=str(root/'JW_ZERO_WEIGHT_R3_GPU_CHECK.json'),
             parent_inventory=str(backup/'parent_runtime_inventory.json'),
             compatibility='Recorded original COMPLETE paths + unchanged nondegenerate numerical branch; not universal equivalence')

def _source_revision(root,system,fr,inventory,backend,row,raw,cache):
 marker=row.get('numerical_revision')
 if marker==R3_REVISION:
  if raw.get('numerical_revision')!=R3_REVISION:raise ValueError('SOURCE_RESULT_RAW_REVISION_MISMATCH')
  return 'R3_RECORDED'
 if system!='OBS' or 'numerical_revision' in row or 'numerical_revision' in raw:
  raise ValueError('SOURCE_R3_REVISION_UNSUPPORTED: '+system+' / '+str(row['task']['task_id'])+' / '+repr(marker))
 evidence=cache.get('legacy')
 if evidence is None:
  evidence=_legacy_obs_evidence(root,fr,inventory,backend);cache['legacy']=evidence
 t=row['task'];cid=t.get('config_id');c=evidence['configs'].get(cid)
 if not c:raise ValueError('LEGACY_OBS_TASK_NOT_IN_ORIGINAL_FREEZE: '+str(cid))
 i=t['episode_index']
 expected=dict(**c,initial_id=f"{c['environment']}_{c['model_id']}_reset{i:04d}",episode_index=i,
               task_id=f"{cid}_episode{i:04d}",role='MAIN')
 if t!=expected or t['method'] not in ['CLEAN']+OBS_OLD[t['environment']]:
  raise ValueError('LEGACY_OBS_TASK_IDENTITY_DRIFT: '+str(t.get('task_id')))
 if _timestamp(row.get('completed_utc'))>=_timestamp(evidence['cutoff']):
  raise ValueError('UNTAGGED_OBS_COMPLETED_AFTER_R3_INSTALL: '+t['task_id'])
 if row.get('mechanism',{}).get('weighted_zero_weight_members',0)!=0:
  raise ValueError('LEGACY_OBS_UNEXPECTED_ZERO_WEIGHT_EVENT')
 return LEGACY_OBS_CLASS

def inspect_source(root,system):
 root=Path(root).resolve()
 for name in ('FREEZE.json','RUNTIME_IDENTITY.json'):
  if not (root/name).is_file():raise RuntimeError('MISSING_FORMAL_SOURCE: '+str(root/name))
 fr=read(root/'FREEZE.json')
 if fr.get('planned_valid') not in (59250,97500):raise ValueError('SOURCE_NOT_ORIGINAL_FORMAL250')
 if fr['planned_valid']!=(59250 if system=='OBS' else 97500):raise ValueError('SOURCE_SYSTEM_MISMATCH')
 backend=read(root/'EXECUTION_BACKEND.json')
 if backend['precision_flags']!=dict(dtype='float32',AMP=False,TF32=False,compile=False):raise ValueError('SOURCE_FLOAT32_BACKEND_CONTRACT')
 inventory={x['path']:x for x in read(root/'RUNTIME_IDENTITY.json')['files']}
 models=read(PACKAGE/'profiles'/system/'MODEL_INDEX.json')
 for model in models:
  bound=inventory.get(model['path'])
  p=PACKAGE/'profiles'/system/model['path']
  if not bound or bound['bytes']!=p.stat().st_size or bound['crc32']!=crc(p):raise ValueError('SOURCE_CHECKPOINT_IDENTITY_NOT_BOUND: '+model['path'])
 plans={};snapshots={}
 for env in ENVIRONMENTS:
  for m in range(3):
   mid=f'model_{m}';plan=read(root/'random'/f'{env}_{mid}.json')
   if plan['environment']!=env or plan['model']!=mid or len(plan['initials'])!=250:raise ValueError('SOURCE_RANDOM_PLAN_SCOPE')
   for i,rp in enumerate(plan['initials']):
    if len(rp['search'])!=H[env] or any(set(x)!=set(('BASE','ALT','SELECTION')) for x in rp['search']):raise ValueError('SOURCE_RANDOM_PLAN_KEYS')
    for seed in [rp['reset_seed'],rp['future_seed']]+[s for x in rp['search'] for s in x.values()]:
     if not isinstance(seed,int) or not 0<=seed<2**32:raise ValueError('SOURCE_SEED_INVALID')
    iid=f'{env}_{mid}_reset{i:04d}';snap=source_path(root,f'initials/{iid}.pkl.gz')


    with gzip.open(snap,'rb') as f:initial=pickle.load(f)
    if initial.get('model_dependency') is not False or initial['reset_seed']!=rp['reset_seed']:raise ValueError('INITIAL_SOURCE_IDENTITY')
    e=initial['env']
    if any(hasattr(e,k) for k in ('Q_1','model','optimizer','hidden','gradient')):raise ValueError('MODEL_DEPENDENT_INITIAL')
    import numpy as np
    if any(np.any(np.asarray(v)!=0) for v in e.message.values()):raise ValueError('NONZERO_SOURCE_INITIAL_MESSAGES')
    snapshots[iid]=snap;plans[(env,mid,i)]=rp
 rows=[];seen=set();counts=Counter();already_new={};revision_counts=Counter();revision_cache={}
 for p in sorted((root/'results').glob('*.json')):
  r=read(p);t=r.get('task',{})
  if r.get('status')!='COMPLETE' or t.get('role')!='MAIN':continue
  env=t['environment'];mid=t['model_id'];method=t['method'];i=t['episode_index'];q=t.get('q')
  if env not in ENVIRONMENTS or mid not in ('model_0','model_1','model_2') or not 0<=i<250:raise ValueError('SOURCE_TASK_RANGE')
  if method=='V12':continue
  allowed=set(old_methods(system,env))|{'CLEAN'}|(set(MISSING_OBS[env]) if system=='OBS' else set())
  if method not in allowed or q not in ((None,) if method=='CLEAN' else (.2,.5,.8)):raise ValueError('UNEXPECTED_SOURCE_METHOD_OR_Q')
  if t['initial_id']!=f'{env}_{mid}_reset{i:04d}':raise ValueError('SOURCE_INITIAL_ID')
  expected_phi=None if method=='CLEAN' else phi(system,env,mid,method,q)
  if r['phi']!=expected_phi:raise ValueError('SOURCE_THRESHOLD_CHANGED')
  if any(r['device'].get(k)!=v for k,v in backend.items()):raise ValueError('SOURCE_RESULT_BACKEND_DRIFT')
  if r['device'].get('physical_gpu_index')!=1 or r['device'].get('logical_device')!='cuda:0':raise ValueError('SOURCE_NOT_GPU1_FORMAL')
  if not math.isfinite(r['team_return']) or not 1<=r['steps_count']<=H[env]:raise ValueError('SOURCE_RETURN_OR_HORIZON')
  for field in ('trajectory_json','trajectory_arrays'):source_path(root,r[field])
  raw=read(root/r['trajectory_json'])
  if raw['task']!=t or raw['random_plan']!=plans[(env,mid,i)] or len(raw['steps'])!=r['steps_count']:raise ValueError('SOURCE_RAW_OR_STREAM_IDENTITY')
  revision_class=_source_revision(root,system,fr,inventory,backend,r,raw,revision_cache)
  revision_counts[revision_class]+=1
  kt=key(dict(t,system=system))
  if kt in seen:raise ValueError('DUPLICATE_SOURCE_COMPLETE_RESULT')
  seen.add(kt);counts[(env,mid,method,q)]+=1
  entry=dict(system=system,source_run=str(root),source_result=str(p),result=r,source_revision_class=revision_class,import_compatibility_revision=IMPORT_COMPATIBILITY_REVISION)
  rows.append(entry)
  if system=='OBS' and method in MISSING_OBS[env] and q==.2:already_new[kt]=entry
 missing=[]
 for env in ENVIRONMENTS:
  for m in range(3):
   for method in ['CLEAN']+old_methods(system,env):
    q=None if method=='CLEAN' else .2
    if counts[(env,f'model_{m}',method,q)]!=250:missing.append(dict(environment=env,model=f'model_{m}',method=method,q=q,complete=counts[(env,f'model_{m}',method,q)],required=250))
 if missing:raise RuntimeError('EXISTING_BASELINES_INCOMPLETE_NO_RERUN: '+json.dumps(missing))
 legacy=revision_cache.get('legacy')
 if legacy and revision_counts[LEGACY_OBS_CLASS]>legacy['existing_result_file_count']:
  raise ValueError('LEGACY_OBS_COUNT_EXCEEDS_R3_INSTALL_RECORD')
 lineage={k:v for k,v in legacy.items() if k!='configs'} if legacy else None
 return dict(system=system,source_run=str(root),freeze=fr,models=15,initials=3750,imported_records=len(rows),execution_backend=backend,
             import_compatibility_revision=IMPORT_COMPATIBILITY_REVISION,revision_counts=dict(revision_counts),legacy_OBS_evidence=lineage,
             original_results_relabelled=False),rows,plans,snapshots

def import_sources(run,obs,rial):
 run=Path(run);bindings={'OBS':str(Path(obs).resolve()),'RIAL':str(Path(rial).resolve())}
 old=run/'SOURCE_BINDING.json'
 if old.exists() and read(old)['source_roots']!=bindings:raise ValueError('SOURCE_BINDING_CHANGED')
 receipts=[];allrows=[]

 for system,root in bindings.items():
  receipt,rows,plans,snaps=inspect_source(root,system)
  child=run/system
  for env in ENVIRONMENTS:
   for m in range(3):
    mid=f'model_{m}';value=dict(environment=env,model=mid,initials=[plans[(env,mid,i)] for i in range(250)])
    p=child/'random'/f'{env}_{mid}.json'
    if p.exists() and read(p)!=value:raise ValueError('IMPORTED_STREAM_DRIFT')
    if not p.exists():atomic(p,value)
  for iid,p in snaps.items():
   dst=child/'initials'/p.name
   if dst.exists():
    if dst.read_bytes()!=p.read_bytes():raise ValueError('IMPORTED_SNAPSHOT_DRIFT')
   else:atomic_bytes(dst,p.read_bytes())
  receipts.append(receipt);allrows+=rows
 atomic_bytes(run/'IMPORTED_RESULTS.jsonl',''.join(json.dumps(x,separators=(',',':'))+'\n' for x in allrows).encode())
 binding=dict(status='PASS',source_roots=bindings,receipts=receipts,source_raw_copied=False,
  snapshot_copies=7500,model_queries=0,environment_execution=0,old_baseline_tasks_scheduled=0)
 atomic(old,binding)
 return binding

def check_source_backends(run,binding):
 required=('actual_gpu_uuid','torch_version','torch_cuda_build','current_driver','precision_flags','architecture')
 source=read(Path(run)/'SOURCE_BINDING.json')
 comparisons=[]
 for receipt in source['receipts']:
  old=receipt['execution_backend'];differences={k:dict(source=old.get(k),new=binding.get(k)) for k in required if old.get(k)!=binding.get(k)}
  comparisons.append(dict(system=receipt['system'],differences=differences,status='PASS' if not differences else 'BLOCKED_BACKEND_MISMATCH'))
 atomic(Path(run)/'SOURCE_BACKEND_COMPATIBILITY.json',comparisons)
 if any(x['differences'] for x in comparisons):raise RuntimeError('SOURCE_BASELINE_BACKEND_MISMATCH: do not silently mix or rerun baselines')
 return comparisons

def imported(run):
 p=Path(run)/'IMPORTED_RESULTS.jsonl'
 if not p.is_file():return []
 with p.open(encoding='utf-8') as f:return [json.loads(s) for s in f if s.strip()]

def prior_missing_baseline(run,task,index=None):
 if task['method']=='V12':return None
 entries=imported(run) if index is None else index
 lookup={key(dict(x['result']['task'],system=x['system'])):x for x in entries}
 return lookup.get(key(task))
