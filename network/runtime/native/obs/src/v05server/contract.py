from pathlib import Path
import json, math

PACKAGE=Path(__file__).resolve().parents[2]
RUN_ID='DUAL_V05_FORMAL_GPU1_20261002'
VERSION='FROZEN_V05_SERVER_ADAPTER_1'
ALGORITHM='V05_TARGET_MARGIN'
BASE='./DUAL_V05_FORMAL_GPU1_20261002'
PREFIX='./miniconda3/envs/dual_v05_eval_gpu1'
ENVIRONMENTS={'Nav':'Navigation','PP-O':'PredatorPreyOrthogonal','PP-D':'PredatorPreyDiagonal','TJ-S':'SmallTrafficJunction','TJ-L':'LargeTrafficJunction'}
H={'Nav':20,'PP-O':60,'PP-D':60,'TJ-S':20,'TJ-L':60}
MISSING_OBS={e:(['NS','VL','ST'] if not e.startswith('TJ') else ['NS','ST']) for e in ENVIRONMENTS}
OBS_OLD={e:(['JM','JW','CBTS','MMR','ML'] if not e.startswith('TJ') else ['JM','JW','MMR','ML']) for e in ENVIRONMENTS}
RIAL_OLD={e:['JM','JW','CBTS','MMR','ML','NS','VL','ST'] for e in ENVIRONMENTS}
BRANCHES={'V12':('Jacobian','weighted'),'JM':('Jacobian','max'),'JW':('Jacobian','weighted'),
 'CBTS':('CriticalBasedTimingSelection',),'MMR':('CriticalStateMaxMinRatio',),'ML':('CriticalStateMaximumLogit',),
 'NS':('CriticalStateNegativeSkew',),'VL':('CriticalStateVarianceLogits',),'ST':('StratgicallyTimed',)}
DEFAULT_SOURCES={'OBS':'./OBS5_V12_T123_GPU1_20260929/runs/main250',
 'RIAL':'./RIAL5_V12_T456_GPU1_20260930/runs/main250'}

def phi(system,alias,mid,method,q=.2):
 from tempo_threshold_config import thresholds
 node=thresholds['ObservationSharing' if system=='OBS' else 'RIAL'][ENVIRONMENTS[alias]]
 for k in BRANCHES[method]:node=node[k]
 value=float(node[mid][q])
 if not math.isfinite(value):raise ValueError('NONFINITE_AUTHOR_THRESHOLD')
 return value

def configurations():
 rows=[]
 for system in ('OBS','RIAL'):
  for env,name in ENVIRONMENTS.items():
   for m in range(3):
    mid=f'model_{m}'
    for algorithm in [ALGORITHM]+(MISSING_OBS[env] if system=='OBS' else []):
     method='V12' if algorithm==ALGORITHM else algorithm
     cid=f'{system}_{env}_{mid}_{algorithm}_q0.2'
     rows.append(dict(config_id=cid,system=system,environment=env,native_environment=name,model_id=mid,
      algorithm_id=algorithm,method=method,q=.2,actual_phi=phi(system,env,mid,method),episodes=250,
      horizon=H[env],version=VERSION,algorithm_version=ALGORITHM if method=='V12' else 'AUTHOR_NATIVE_R1_R2_R3'))
 assert len(rows)==69 and sum(c['episodes'] for c in rows)==17250
 return rows

def tasks(configs=None):
 for c in configurations() if configs is None else configs:
  for i in range(250):
   yield dict(**c,initial_id=f"{c['environment']}_{c['model_id']}_reset{i:04d}",episode_index=i,
    task_id=f"{c['config_id']}_episode{i:04d}",role='MAIN',dataset_role='FIXED_FORMAL250')

def freeze(run):
 from rial_eval.storage import atomic,atomic_bytes,read
 run=Path(run);cfg=configurations()
 record=dict(run_id=RUN_ID,algorithm=ALGORITHM,version=VERSION,configurations=cfg,
  planned_new_configurations=69,planned_new_episodes=17250,q_key=.2,models=['model_0','model_1','model_2'],
  source_initials_and_streams='IMPORT_EXACT_EXISTING_FORMAL250',
  new_baseline_execution='ONLY_SPECIFIED_MISSING_OBS',training=False,algorithm_search=False,
  statistical_stopping=False,alpha_spending=False,Holm=False,device='HOST_PHYSICAL_GPU1_UUID/cuda:0')
 path=run/'FREEZE.json'
 if path.exists() and read(path)!=record:raise ValueError('FREEZE_DRIFT')
 if not path.exists():atomic(path,record)
 manifest=''.join(json.dumps(t,separators=(',',':'))+'\n' for t in tasks(cfg)).encode()
 mp=run/'TASK_MANIFEST.jsonl'
 if mp.exists() and mp.read_bytes()!=manifest:raise ValueError('TASK_MANIFEST_DRIFT')
 if not mp.exists():atomic_bytes(mp,manifest)
 return record
