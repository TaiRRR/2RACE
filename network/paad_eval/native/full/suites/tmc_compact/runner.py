from pathlib import Path
from launcher.common import read_json, atomic_json, inside
import statistics
import math

def calibration_path(run_root,task):
    return Path(run_root)/'checkpoints'/'tmc'/task['environment']/f"seed_{task['victim_seed']}"/'calibration'/f"load_{task['load']}"/'thresholds.json'

def aggregate_calibration(run_root,task,committed,tasks):
    path=calibration_path(run_root,task)
    sources=[];scores={};checkpoint_ids=set()
    methods=['JM','JW','CBTS','MMR','ML','NS','VL','ST','R04_Report','R31_Report']
    for tid,receipt in committed.items():
        t=tasks[tid]
        if t['suite']!='tmc' or t['phase']!='calibrate':continue
        if any(t[k]!=task[k] for k in ('environment','victim_seed','load')):continue
        result=read_json(inside(run_root,receipt['result']))
        checkpoint_ids.add(str(result.get('victim_checkpoint') or result.get('checkpoint_identity') or 'MISSING'))
        source=Path(result['calibration_scores_path'])
        if not source.is_absolute():source=inside(run_root,source)
        source.resolve().relative_to(Path(run_root).resolve())
        data=read_json(source)
        data=data.get('scores',data)
        if set(data)!=set(methods):raise RuntimeError('Each calibration trajectory must cover all ten methods')
        for method,values in data.items():
            if not isinstance(values,list):raise RuntimeError('Calibration periods must be arrays')
            if isinstance(values,list):
                if len(values)!=task['resolved']['H']:raise RuntimeError('Calibration trajectory period count mismatch')
                for cycle,v in enumerate(values):
                    if isinstance(v,dict):
                        if v.get('cycle')!=cycle or 'global_score' not in v:raise RuntimeError('Calibration cycle/score metadata mismatch')
                        v=v['global_score']
                    if v is not None:
                        if isinstance(v,bool):raise RuntimeError('Boolean calibration score')
                        if not math.isfinite(float(v)):raise RuntimeError('Nonfinite calibration score')
                        scores.setdefault(method,[]).append(float(v))
        sources.append(tid)
    if len(sources)!=8:raise RuntimeError('Calibration requires exactly 8 independent committed Clean trajectories')
    if len(checkpoint_ids)!=1 or 'MISSING' in checkpoint_ids:raise RuntimeError('Calibration victim checkpoint identity mismatch')
    if any(not scores.get(m) for m in methods):raise RuntimeError('Missing finite method calibration scores')
    thresholds={m:statistics.median(scores[m]) for m in methods}
    if path.exists():
        current=read_json(path)
        if current.get('sources')!=sorted(sources) or current.get('thresholds')!=thresholds or current.get('victim_checkpoint')!=next(iter(checkpoint_ids)):
            raise RuntimeError('Immutable calibration source/model/values mismatch')
        return path
    atomic_json(path,dict(schema='TMC_MEDIAN_CALIBRATION_V1',thresholds=thresholds,phi=thresholds,method_thresholds=thresholds,
        sources=sorted(sources),work_point='median',model_seed=task['victim_seed'],load=task['load'],
        environment=task['environment'],victim_seed=task['victim_seed'],calibration_episodes=8,
        source_attempts=sorted(sources),victim_checkpoint=next(iter(checkpoint_ids)),
        test_data_used=False,immutable=True))
    return path

def freeze(run_root,task,committed,tasks):
    base=Path(run_root)/'checkpoints/tmc'/task['environment']/f"seed_{task['victim_seed']}"
    target=base/'FROZEN_RELEASE.json'
    matching=[tasks[t] for t in committed if tasks[t]['suite']=='tmc' and tasks[t]['environment']==task['environment'] and tasks[t]['victim_seed']==task['victim_seed']]
    counts={p:sum(t['phase']==p for t in matching) for p in ('train_victim','validate_victim','calibrate','train_attacker','validate_attacker')}
    expected={'train_victim':120 if task['environment']=='edge' else 30,'validate_victim':6,'calibrate':24,'train_attacker':64,'validate_attacker':6}
    full=str(task.get('profile','')).startswith('full_')
    if full:
        victim=read_json(base/'victim.json')
        count=victim.get('completed_episodes')
        if type(count) is not int or count <= 0:
            raise RuntimeError('Original full victim endpoint has no completed physical episodes')
        if task['environment']=='leo' and (victim.get('training_routing_decisions') != 300000 or
                                           victim.get('training_budget_completed') is not True):
            raise RuntimeError('Original full LEO requires exactly 300000 admitted training routing decisions')
        expected=dict(train_victim=300 if task['environment']=='edge' else count,
                      validate_victim=6,calibrate=24,
                      train_attacker=task['resolved']['paad_episode_limit'],validate_attacker=10)
    if counts!=expected:raise RuntimeError('Frozen release fixed endpoint/validation/calibration incomplete')
    for name in ('victim.json','attacker.json'):
        if not (base/name).is_file():raise RuntimeError('Missing formal checkpoint pointer '+name)
    for load in (.1,.17,.25) if task['environment']=='edge' else (.25,.5,.75):
        aggregate_calibration(run_root,dict(task,load=load),committed,tasks)
    value=dict(role='FORMAL_FIXED_ENDPOINT',training_sufficiency='NOT_A_CONVERGENCE_CLAIM',counts=counts,
        victim=read_json(base/'victim.json'),attacker=read_json(base/'attacker.json'),validation_selection='NONE_FIXED_FINAL_ENDPOINT',immutable=True)
    if full:
        value.update(scale_revision=task['resolved']['scale_revision'],
                     role='ORIGINAL_FULL_FIXED_BUDGET_ENDPOINT',
                     original_plan_completion=dict(validation_victim='two per load; three loads',
                         calibration='eight clean per load; three loads',
                         validation_attacker='two per original load/budget combination; five combinations',
                         training_attacker='single policy per victim; five combinations repeated in order'))
    if target.exists():
        current=read_json(target)
        if current!=value:raise RuntimeError('Immutable frozen release differs from current checkpoint pointers')
        return current
    atomic_json(target,value);return value

def execute(task,run_root,attempt_dir):
    if task['environment']=='edge':
        from .edge_backend import execute as backend
    elif task['environment']=='leo':
        from .leo_backend import execute as backend
    else:raise ValueError('Unknown TMC environment')
    return backend(task,Path(run_root),Path(attempt_dir))
