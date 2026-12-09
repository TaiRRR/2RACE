from pathlib import Path
import csv, json
from .storage import atomic,read
PACKAGE=Path(__file__).resolve().parents[2]
RUN_ID='RIAL_V12_T456_RTX3090_SERVER_GPU1_20260930'
VERSION='RIAL_V12_CONFIRM002_R1_R2_R3_ADAPT_1'
ENVIRONMENTS={'Nav':'Navigation','PP-O':'PredatorPreyOrthogonal','PP-D':'PredatorPreyDiagonal','TJ-S':'SmallTrafficJunction','TJ-L':'LargeTrafficJunction'}
H={'Nav':20,'PP-O':60,'PP-D':60,'TJ-S':20,'TJ-L':60}
METHODS=('CLEAN','JM','JW','CBTS','MMR','ML','NS','VL','ST','V12')
def configurations():
    spec=read(PACKAGE/'configs/main250.json')
    if not (spec['planned_configurations']==390 and spec['planned_primary_episodes']==97500 and spec['episodes_per_configuration']==250
            and spec['baseline_q_keys']==[.2,.5,.8] and spec['v12_q_key']==.2 and spec['models']==['model_0','model_1','model_2']
            and spec['statistical_stopping_gate'] is False and spec['alpha_spending'] is False and spec['automatic_algorithm_iteration'] is False):
        raise RuntimeError('UNSUPPORTED_FIXED_PROTOCOL_CHANGE')
    from tempo_threshold_config import thresholds
    branches={'JM':('Jacobian','max'),'JW':('Jacobian','weighted'),'V12':('Jacobian','weighted'),
              'CBTS':('CriticalBasedTimingSelection',),'MMR':('CriticalStateMaxMinRatio',),'ML':('CriticalStateMaximumLogit',),'NS':('CriticalStateNegativeSkew',),'VL':('CriticalStateVarianceLogits',),'ST':('StratgicallyTimed',)}
    rows=[]
    for alias,name in ENVIRONMENTS.items():
        for model in range(3):
            for method in METHODS:
                for q in ([None] if method=='CLEAN' else [.2] if method=='V12' else [.2,.5,.8]):
                    qid='none' if q is None else f'{q:.1f}'
                    cid=f'{alias}_model{model}_{method}_q{qid}'
                    phi=None
                    if method!='CLEAN':
                        node=thresholds['RIAL'][name]
                        for key in branches[method]:node=node[key]
                        phi=float(node[f'model_{model}'][q])
                    rows.append(dict(config_id=cid,environment=alias,native_environment=name,model_id=f'model_{model}',method=method,q=q,actual_phi=phi,
                                     episodes=250,horizon=H[alias],version=VERSION))
    assert len(rows)==390
    return rows
def tasks(configs=None):


    for c in configurations() if configs is None else configs:
        for i in range(c['episodes']):
            yield dict(**c,initial_id=f"{c['environment']}_{c['model_id']}_reset{i:04d}",episode_index=i,task_id=f"{c['config_id']}_episode{i:04d}",role='MAIN')
def random_identity(alias,model,index,technical=False):
    import numpy as np
    ei=list(ENVIRONMENTS).index(alias);mi=int(model.split('_')[-1])
    def seed(role,t=0):return int(np.random.SeedSequence([2026093012,int(technical),ei,mi,index,role,t]).generate_state(1,dtype=np.uint32)[0])
    return dict(namespace='RIAL_V12_T456_NEW_MAIN_V1' if not technical else 'RIAL_V12_T456_TECHNICAL_V1',reset_seed=seed(0),future_seed=seed(1),
                search=[dict(BASE=seed(2,t),ALT=seed(3,t),SELECTION=seed(4,t)) for t in range(H[alias])])
def freeze(run):
    run=Path(run);conf=configurations();record=dict(run_id=RUN_ID,method_version=VERSION,configurations=conf,planned_valid=97500,planned_reset_ids=3750,
       algorithm='exact V12 attempt_002',statistics='DESCRIPTIVE_FIXED_MANIFEST_ONLY',alpha_spending=False,train=False,device='LOCKED_HOST_INDEX1_UUID/cuda:0')
    path=run/'FREEZE.json'
    if path.exists() and read(path)!=record:raise ValueError('FREEZE_DRIFT')
    if not path.exists():atomic(path,record)


    if not (run/'TASK_MANIFEST.jsonl').exists():
        with (run/'TASK_MANIFEST.jsonl.tmp').open('w',encoding='utf-8') as f:
            for task in tasks(conf):f.write(json.dumps(task,separators=(',',':'))+'\n')
            f.flush()
            import os
            os.fsync(f.fileno())
        (run/'TASK_MANIFEST.jsonl.tmp').replace(run/'TASK_MANIFEST.jsonl')
    for alias in ENVIRONMENTS:
        for m in range(3):
            rp=run/'random'/f'{alias}_model_{m}.json'
            value=dict(environment=alias,model=f'model_{m}',initials=[random_identity(alias,f'model_{m}',i) for i in range(250)])
            if rp.exists():
                if read(rp)!=value:raise ValueError('RANDOM_PLAN_DRIFT')
            else:atomic(rp,value)
    return record
def write_package_manifests():
    d=PACKAGE/'manifests';d.mkdir(exist_ok=True)
    conf=configurations()
    with (d/'configurations.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(conf[0]));w.writeheader();w.writerows(conf)
    with (d/'tasks.jsonl').open('w',encoding='utf-8') as f:
        for t in tasks():f.write(json.dumps(t,separators=(',',':'))+'\n')
    atomic(d/'SUMMARY.json',dict(configurations=390,valid_episodes=97500,reset_ids=3750,max_environment_steps=4290000))
