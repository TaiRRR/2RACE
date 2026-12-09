from collections import Counter
from pathlib import Path
from .state import CAMPAIGN, GPU_UUID, atomic, atomic_bytes, canonical, read

PACKAGE = Path(__file__).resolve().parents[1]
SCOPE = 'RIAL_MMR_TJL_SUPPLEMENT'


def configurations():
    configs = read(PACKAGE / 'data/BASELINE_CONFIGS.json')
    design = read(PACKAGE / 'data/EXPERIMENT_PLAN.json')
    expected = {(model, 'P' + str(i + 1)): phi
                for model, values in design['thresholds_by_model'].items()
                for i, phi in enumerate(values)}
    observed = {(c['model_id'], c['threshold_id']): c['phi'] for c in configs}
    if len(configs) != 9 or observed != expected or len({c['config_id'] for c in configs}) != 9:
        raise ValueError('The nine predeclared MMR threshold configurations differ')
    if any(c['system'] != 'RIAL' or c['method'] != 'MMR' or c['alias'] != 'TJ-L'
           or c['environment'] != 'LargeTrafficJunction' or c['episodes'] != 250
           or c['horizon'] != 60 or c['q'] is not None for c in configs):
        raise ValueError('Only the fixed RIAL/MMR/TJ-L 9 x 250 protocol is supported')
    return configs


def build_tasks():
    configs = {(c['model_id'], c['threshold_id']): c for c in configurations()}
    seeds = read(PACKAGE / 'data/SEEDS.json')
    tasks = []
    for row in seeds:
        config = configs[(row['model_id'], row['threshold_id'])]
        if row['phi'] != config['phi'] or not 0 <= row['episode_index'] < 250:
            raise ValueError('A frozen seed row differs from its threshold configuration')
        task = dict(config)
        task.update(
            campaign=CAMPAIGN, suite='obs_rial', backend='baseline', phase='evaluate',
            scope=SCOPE, profile='frozen_rial', episode_index=row['episode_index'],
            task_id='MMR2250R1-' + row['task_key'],
            random_seed=row['registered_seed'], reset_seed=row['reset_seed'],
            future_seed=row['future_seed'], initial_id=row['initial_id'],
            random_plan_sha256=row['all_derived_seeds_sha256_le_u32'],
            seed_namespace='MMR_TJL_FIXED2250_NEW_SEEDS_V1',
            algorithm_version='AUTHOR_NATIVE_RIAL_MMR_FIXED_THRESHOLD_SUPPLEMENT_R1',
            pairing='NEW_EVALUATION_STREAM_PER_TASK; HISTORICAL_UNPAIRED',
            training=False, epsilon=1.0, norm=2, pgd_steps=20, step_size=0.1)
        tasks.append(task)

    tasks.sort(key=lambda t: (t['episode_index'], t['model_id'], t['threshold_id']))
    if len(tasks) != 2250:
        raise ValueError('This supplement must contain exactly 2,250 episodes')
    for key in ('task_id', 'initial_id', 'random_seed', 'reset_seed', 'future_seed'):
        if len({t[key] for t in tasks}) != 2250:
            raise ValueError('Duplicate registered task identity or evaluation seed: ' + key)
    if Counter(t['config_id'] for t in tasks) != Counter({c['config_id']: 250 for c in configs.values()}):
        raise ValueError('Every threshold configuration must have exactly 250 tasks')
    for config_id in {t['config_id'] for t in tasks}:
        if {t['episode_index'] for t in tasks if t['config_id'] == config_id} != set(range(250)):
            raise ValueError('Missing registered episode index: ' + config_id)
    return tasks


def summary(tasks):
    return dict(campaign=CAMPAIGN, method='MMR', system='RIAL', environment='TJ-L',
                configurations=9, registered_total=len(tasks), episodes_per_configuration=250,
                new_evaluation_random_streams=2250,
                fixed_thresholds={model: [c['phi'] for c in configurations() if c['model_id'] == model]
                                  for model in ('model_0', 'model_1', 'model_2')},
                q=None, threshold_policy='Predeclared direct phi, unchanged throughout the run',
                primary_pgd_iterations=20, epsilon_l2=1.0, step_size=0.1, horizon=60,
                physical_gpu=0, gpu_uuid=GPU_UUID, model_device='cuda:0', training=False,
                seed_plan='data/SEEDS.json; new registered/reset/future/search seeds are disjoint from the original batch',
                resume='Skip committed episodes; recover a completed receipt; restart only an incomplete episode',
                stopping='Exactly 2250 complete episodes, regardless of high-bin sample count',
                high_bin='5*steps < 8*attacked_step < 7*steps; only fully committed episodes',
                metrics=['team_return', 'action_changed / attacked_step', 'cumulative_collisions'])


def freeze(run, tasks, paths):
    run = Path(run)
    encoded = b''.join(canonical(task) + b'\n' for task in tasks)
    task_path = run / 'tasks.jsonl'
    if task_path.exists() and task_path.read_bytes() != encoded:
        raise ValueError('The existing MMR run has a different frozen task or seed list')
    specification = dict(campaign=CAMPAIGN, run_id=CAMPAIGN, fixture=False,
                         total=len(tasks), resource_roots={k: str(v) for k, v in paths.items()},
                         physical_gpu=0, gpu_uuid=GPU_UUID, training=False)
    record = run / 'run.json'
    if record.exists() and read(record) != specification:
        raise ValueError('Existing MMR resource paths differ; keep the original installed location')
    if not task_path.exists():
        atomic_bytes(task_path, encoded)
    if not record.exists():
        atomic(record, specification)
    atomic(run / 'RUNTIME_PLAN.json', summary(tasks))
    return specification

