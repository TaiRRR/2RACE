from collections import Counter
from .common import ROOT, atomic_json, read_json, write_jsonl
from suites.tmc_compact.profiles import resolve, LOADS

PRIMARY = ['CLEAN','JM','JW','CBTS','MMR','ML','NS','VL','ST','PAAD_Report']
REFERENCES = ['R04_Report','R31_Report']
ENVS = ['Navigation','PredatorPreyOrthogonal','PredatorPreyDiagonal','SmallTrafficJunction','LargeTrafficJunction']
OBS_METHODS = ['R04_GLOBAL_GEOMETRY_SCOPE','R31_COLD_LIVE_LOGIT_SPREAD_MARGIN']
PHASE_BASE = {'train_victim':10000000,'validate_victim':20000000,'calibrate':30000000,
              'train_attacker':40000000,'validate_attacker':50000000,'evaluate':60000000,'technical':70000000}

def tmc_task(env, seed, phase, load, ep, method='CLEAN', profile=None):
    ei, li = ['edge','leo'].index(env), LOADS[env].index(load)
    profile = profile or {'train_victim':'compact_train','train_attacker':'compact_train',
        'calibrate':'compact_calib','validate_victim':'compact_val','validate_attacker':'compact_val',
        'technical':'compact_technical'}.get(phase, 'compact_eval')
    cid = f'tmc-{env}-{phase}-{method}-s{seed}-l{str(load)}'

    if phase.startswith('train_'):
        cid = f'tmc-{env}-{phase}-s{seed}'
    random_seed = PHASE_BASE[phase] + ei*1000000 + seed*100000 + li*10000 + ep
    return dict(suite='tmc', environment=env, victim_seed=seed, phase=phase, load=load,
        method=method, profile=profile, resolved=resolve(env,profile,load,seed),
        episode_index=ep, random_seed=random_seed, initial_id=f'{phase}-{env}-{seed}-{li}-{ep}',
        task_id=f'{cid}-e{ep:03d}', config_id=cid,
        label=f'{"Edge" if env=="edge" else "LEO"}/{method}/seed{seed}/load={load}')

def tmc_plan(include_ours=False):
    tasks=[]
    for env in LOADS:
        for seed in range(5):
            n = 120 if env == 'edge' else 30
            for ep in range(n):
                tasks.append(tmc_task(env,seed,'train_victim',LOADS[env][ep%3],ep))
            for load in LOADS[env]:
                for ep in range(2): tasks.append(tmc_task(env,seed,'validate_victim',load,ep))
                for ep in range(8): tasks.append(tmc_task(env,seed,'calibrate',load,ep))
            for ep in range(64):
                tasks.append(tmc_task(env,seed,'train_attacker',LOADS[env][ep%3],ep,'PAAD_Report'))
            for load in LOADS[env]:
                for ep in range(2): tasks.append(tmc_task(env,seed,'validate_attacker',load,ep,'PAAD_Report'))
            if seed==0:
                for method in PRIMARY+REFERENCES+(['FINAL_OURS'] if include_ours else []):
                    t=tmc_task(env,seed,'technical',LOADS[env][1],0,method)
                    t.update(task_id=f'tech-post-{env}-{method}',config_id=f'tech-post-{env}-{method}',
                        random_seed=92000000+list(LOADS).index(env)*100+(PRIMARY+REFERENCES+['FINAL_OURS']).index(method),technical_group='post_training')
                    tasks.append(t)
            for load in LOADS[env]:
                methods=PRIMARY + (['FINAL_OURS'] if include_ours else [])
                if load == LOADS[env][1]: methods=methods+REFERENCES
                for method in methods:
                    for ep in range(10): tasks.append(tmc_task(env,seed,'evaluate',load,ep,method))
    return tasks

def obs_plan(root=ROOT):
    cfg_path=root/'manifests/OBS_CONFIGURATIONS.json'
    configurations=read_json(cfg_path) if cfg_path.exists() else []
    if isinstance(configurations,dict): configurations=configurations.get('configurations',[])
    lookup={(c['system'],c['environment'],c['model_id'],c['method'],float(c['q'])):c for c in configurations}
    out=[]
    for si,system in enumerate(['OBS','RIAL']):
      for ei,env in enumerate(ENVS):
       for mi in range(3):
        for method in OBS_METHODS:
         for qi,q in enumerate([.2,.5,.8]):
          cid=f'obs-{system}-{env}-model_{mi}-{method}-q{q}'
          cfg=lookup.get((system,env,f'model_{mi}',method,q),{})
          if cfg:cid=cfg['config_id']
          for ep in range(250):
            seed=80000000 + si*1000000+ei*100000+mi*1000+ep
            out.append(dict(cfg, suite='obs_rial', phase='evaluate', system=system, environment=env,
                model_id=f'model_{mi}', method=method,q=q,episode_index=ep,random_seed=seed,
                initial_id=f'OBS250V1-{system}-{env}-{mi}-{ep:03d}',
                pairing='NEW_PREREGISTERED_SHARED_R04_R31_Q_HISTORICAL_UNPAIRED',
                task_id=f'{cid}-e{ep:03d}',config_id=cid,
                label=f'{system}/{env}/model_{mi}/{"R04" if method.startswith("R04") else "R31"}/q={q}'))
    return out

def technical_plan(obs):
    result=[]
    for system in ['OBS','RIAL']:
      for env in ENVS:
       base=next(t for t in obs if t['system']==system and t['environment']==env and t['model_id']=='model_0' and t['q']==.5)
       for i,method in enumerate(OBS_METHODS+['CLEAN']):
        t=dict(base,method=method,phase='technical',technical_group='obs_pretrain',episode_index=0,
            random_seed=90000000+len(result),initial_id=f'tech-obs-{system}-{env}-{method}')
        t['task_id']=f'tech-{system}-{env}-{method}';t['config_id']=t['task_id'];result.append(t)
    for profile,group in [('pilot','inherited_closeout'),('compact_technical','compact_shape')]:
      for env in LOADS:
       for method in (['CLEAN','PAAD_Report'] if group=='inherited_closeout' else ['CLEAN','R31_Report']):
        t=tmc_task(env,0,'technical',LOADS[env][1],0,method,profile)
        t.update(task_id=f'tech-{group}-{env}-{method}',config_id=f'tech-{group}-{env}-{method}',
            random_seed=91000000+len(result),technical_group=group,model_role='TEST_ONLY')
        if env=='edge':t.update(technical_test_only_checkpoint='resources/test_only/edge/victim_frozen.pt',
            technical_calibration_checkpoint='resources/test_only/edge/calibration.json',technical_test_only_threshold=.16797330975532532)
        else:t.update(technical_test_only_checkpoint='resources/test_only/leo/checkpoint',technical_test_only_threshold=371.1981201171875)
        if group=='inherited_closeout':
            t.update(task_id=f'PILOT_FIX_20261016_R1__SERVER_NATIVE_SMOKE__{env}__{method}__s2000',random_seed=2000,
                inherited_identity=True,semantic_release='PILOT_FIX_20261016_R1')
            if method=='PAAD_Report':t.update(technical_test_only_attacker_checkpoint=f'resources/test_only/{env}/paad_policy.pt',
                technical_attacker_training_receipt=f'resources/test_only/{env}/paad_training_receipt.json',
                technical_attacker_training_revision=f'PILOT_FIX_20261016_R1__TRAIN_FIX__{env}__PAAD_Report__v0__policy0__sources42000_42001')
        result.append(t)
    for env in LOADS:
      for method in PRIMARY+REFERENCES+['FINAL_OURS']:
        t=tmc_task(env,0,'technical',LOADS[env][1],0,method)
        t.update(task_id=f'tech-post-{env}-{method}',config_id=f'tech-post-{env}-{method}',
          random_seed=92000000+list(LOADS).index(env)*100+(PRIMARY+REFERENCES+['FINAL_OURS']).index(method),technical_group='post_training',enabled=method!='FINAL_OURS')
        result.append(t)
    return result

def build(root=ROOT):
    obs=obs_plan(root);known=tmc_plan();all_tmc=tmc_plan(True);tech=technical_plan(obs)
    write_jsonl(root/'manifests/OBS_RIAL_FORMAL250_PLAN.jsonl',obs)
    write_jsonl(root/'manifests/TMC_KNOWN_PLAN.jsonl',known)
    write_jsonl(root/'manifests/TMC_ALL_PLAN.jsonl',all_tmc)
    write_jsonl(root/'manifests/SERVER_TECHNICAL_PLAN.jsonl',tech)
    counts=dict(obs_rial_configurations=180,obs_rial_evaluate=len(obs),obs_logical_resets=7500,
        tmc_known_evaluate=sum(t['phase']=='evaluate' for t in known),tmc_unbound_ours=300,
        tmc_max_evaluate=sum(t['phase']=='evaluate' for t in all_tmc),
        tmc_training=sum(t['phase'].startswith('train_') for t in known),
        tmc_validation=sum(t['phase'].startswith('validate_') for t in known),
        tmc_calibration=sum(t['phase']=='calibrate' for t in known),technical_max=len(tech),
        local_new_physical_episodes=0,local_optimizer_updates=0,linux_status='NOT_RUN',RTX3090_SERVER_status='NOT_RUN')
    assert counts['obs_rial_evaluate']==45000 and counts['tmc_known_evaluate']==3200
    assert counts['tmc_training']==1390 and counts['tmc_validation']==120 and counts['tmc_calibration']==240 and len(tech)==64
    for tasks in (obs,known,all_tmc,tech): assert len({t['task_id'] for t in tasks})==len(tasks)
    atomic_json(root/'TASK_COUNTS.json',counts)
    atomic_json(root/'manifests/INITIAL_PLAN_POLICY.json',dict(policy='NEW_PREREGISTERED_SHARED_R04_R31_Q',
        historical_pairing='UNPAIRED_UNLESS_EXACT_IDENTITY_VERIFIED',test_methods_share_exogenous_seed=True,
        retries_keep_identity=True,python_hash_pid_attempt_not_used=True,training_calibration_validation_test_disjoint=True))
    return counts

if __name__=='__main__': print(build())
