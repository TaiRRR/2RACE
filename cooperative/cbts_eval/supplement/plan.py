from collections import Counter
from pathlib import Path
from .state import CAMPAIGN, GPU_UUID, atomic, atomic_bytes, canonical, read


def build_tasks():
    from .baseline import build_tasks as baseline_tasks
    tasks = baseline_tasks()
    assert len(tasks) == 4500 and len({t['task_id'] for t in tasks}) == 4500
    assert all(t['campaign'] == CAMPAIGN and t['method'] == 'CBTS' and t['system'] == 'OBS'
               and t['phase'] == 'evaluate' for t in tasks)
    assert set(t['alias'] for t in tasks) == {'TJ-S', 'TJ-L'}
    assert set(Counter(t['config_id'] for t in tasks).values()) == {250}
    return tasks


def summary(tasks):
    return dict(campaign=CAMPAIGN, method='CBTS', system='OBS', configurations=18,
                registered_total=len(tasks), episodes_per_configuration=250,
                environments=dict(Counter(t['alias'] for t in tasks)),
                model_ids=['model_0', 'model_1', 'model_2'], q=[0.2, 0.5, 0.8],
                primary_pgd_iterations=20, epsilon_l2=1.0, step_size=0.1,
                physical_gpu=0, gpu_uuid=GPU_UUID, model_device='cuda:0',
                training=False, resume='Skip committed episodes; restart only an interrupted episode',
                metrics=['team_return', 'action_changed / attacked_step', 'cumulative_collisions'])


def freeze(run, tasks, paths):
    run = Path(run)
    encoded = b''.join(canonical(task) + b'\n' for task in tasks)
    task_path = run / 'tasks.jsonl'
    if task_path.exists() and task_path.read_bytes() != encoded:
        raise ValueError('The existing CBTS run has a different registered task list')
    specification = dict(campaign=CAMPAIGN, run_id=CAMPAIGN, fixture=False,
                         total=len(tasks), resource_roots={k: str(v) for k, v in paths.items()},
                         physical_gpu=0, gpu_uuid=GPU_UUID, training=False)
    record = run / 'run.json'
    if record.exists() and read(record) != specification:
        raise ValueError('Existing CBTS resource paths differ; keep the original installed location')
    if not task_path.exists():
        atomic_bytes(task_path, encoded)
    if not record.exists():
        atomic(record, specification)
    atomic(run / 'RUNTIME_PLAN.json', summary(tasks))
    return specification
