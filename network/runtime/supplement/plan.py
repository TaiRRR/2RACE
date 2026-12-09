from __future__ import annotations
from collections import Counter
import hashlib
from pathlib import Path
from .state import CAMPAIGN, atomic, atomic_bytes, canonical, read


def build_tasks():
    from .edge import build_tasks as edge_tasks
    from .leo import build_tasks as leo_tasks
    from .baseline import build_tasks as baseline_tasks
    tasks = edge_tasks() + leo_tasks() + baseline_tasks()
    ids = [task['task_id'] for task in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate supplemental task ID')
    for task in tasks:
        task.setdefault('campaign', CAMPAIGN)
        if task['campaign'] != CAMPAIGN:
            raise ValueError('Wrong campaign identity')
        if '/' in task['task_id'] or '\\' in task['task_id']:
            raise ValueError('Task ID must be one filename component')
    return tasks


def summary(tasks):
    counts = Counter((t['scope'], t['phase']) for t in tasks)
    return dict(campaign=CAMPAIGN, status='EXECUTABLE', registered_total=len(tasks),
        phases=[dict(scope=k[0], phase=k[1], episodes=v) for k,v in counts.items()],
        algorithm='2RACE_ReportPublicModel_V2', network_seeds=[0,1,2,3,4],
        historical_baseline_reuse='data/BASELINE_REUSED_MMR.csv',
        native_training='FULL EDGE 300 / compact LEO 30 complete episodes per seed',
        progress='Only durable completed task commits count',
        checkpoint_retention='latest 3 complete checkpoints per chain plus pinned/current',
        calibration='8 independent CLEAN episodes per new seed and evaluation load')


def freeze(run, tasks, paths):
    run = Path(run)
    encoded = b''.join(canonical(task) + b'\n' for task in tasks)
    task_path = run / 'tasks.jsonl'
    if task_path.exists() and task_path.read_bytes() != encoded:
        raise ValueError('This run already has a different frozen task list')
    specification = dict(campaign=CAMPAIGN, run_id=CAMPAIGN, fixture=False,
        task_sha256=hashlib.sha256(encoded).hexdigest(), total=len(tasks),
        resource_roots={k:str(v) for k,v in paths.items()},
        physical_gpu=1, checkpoint_keep=3)
    record = run / 'run.json'
    if record.exists() and read(record) != specification:
        raise ValueError('Existing run resources or task identity differ')
    if not task_path.exists():
        atomic_bytes(task_path, encoded)
    if not record.exists():
        atomic(record, specification)
    atomic(run / 'RUNTIME_PLAN.json', summary(tasks))
    return specification
