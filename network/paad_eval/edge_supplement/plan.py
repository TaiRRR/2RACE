from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
from .state import CAMPAIGN, GPU_UUID, atomic, atomic_bytes, canonical, read

LOADS = (.375, .5, .75)
SEEDS = tuple(range(5))
EPISODES = 50
NAMESPACE = 'EDGE_PAAD_HIGHLOAD_EVAL_2100M_R1'


def resolve(environment, profile, load, victim_seed=0, b=None):
    if (environment != 'edge' or profile != 'full_eval' or load not in LOADS or
            type(victim_seed) is not int or victim_seed not in SEEDS or b != .5):
        raise ValueError('Only the registered FULL EDGE PA-AD evaluation conditions are supported')


    return dict(environment='edge', profile='full_eval', load=load, victim_seed=victim_seed,
                horizon=1000, D=100, report_period=1, H=1000, b=.5, epsilon=.1,
                pgd_steps=20, step_size=.01, measurement_start=0, measurement_end=900,
                background_until=1000, full_physical_episode=True, victim_episode_limit=300,
                paad_episode_limit=300, victim_updates_per_episode=None, routing_decision_limit=None,
                victim_max_updates_per_agent=None, load_schedule=[.10, .17, .25],
                final_checkpoint_only=True, attacker_objective='COHORT_CLIPPED_COST_TRACE',
                attacker_gamma=1.0, B=500, scale_revision='RTX3090_SERVER_ORIGINAL_FULLSCALE_R7',
                victim_training_routing_decisions=None, learning_attack_budget_report_cycles=300000,
                eval_realizations_per_victim=50, training_budget_endpoint='fixed_complete_episodes',
                workers=19, controllers=14, sources=12)


def make_task(load, seed, episode):
    if type(episode) is not int or episode not in range(EPISODES):
        raise ValueError('Episode index must be 0..49')
    resolved = resolve('edge', 'full_eval', load, seed, b=.5)
    load_index = LOADS.index(load)
    config = f'EDGEPAAD750R1-l{load:g}-s{seed}-b50'


    random_seed = 2100000000 + seed * 100000 + load_index * 1000 + episode
    return dict(campaign=CAMPAIGN, suite='tmc', environment='edge', phase='evaluate',
                method='PAAD_Report', profile='full_eval', victim_seed=seed, load=load, b=.5,
                resolved=resolved, episode_index=episode, random_seed=random_seed,
                config_id=config, task_id=f'{config}-e{episode:03d}',
                initial_id=f'{NAMESPACE}-l{load_index}-s{seed}-e{episode:03d}',
                scientific_namespace=NAMESPACE, seed_namespace=NAMESPACE,
                protocol_revision=CAMPAIGN, training=False,
                pairing='NEW_REGISTERED_REALIZATIONS; HISTORICAL_SUMMARY_REFERENCE_NOT_EPISODE_PAIRED',
                label=f'FULL_EDGE/PA-AD/seed{seed}/load={load:g}/b=0.5')


def build_tasks():
    tasks = [make_task(load, seed, episode) for load in LOADS for seed in SEEDS for episode in range(EPISODES)]
    if len(tasks) != 750:
        raise ValueError('EDGE stage must register exactly 750 evaluation episodes')
    for key in ('task_id', 'random_seed', 'initial_id'):
        if len({task[key] for task in tasks}) != len(tasks):
            raise ValueError('Duplicate EDGE registered identity: ' + key)
    if set(Counter(task['config_id'] for task in tasks).values()) != {EPISODES}:
        raise ValueError('Each EDGE configuration needs exactly 50 episodes')
    return tasks


def validate_task(task):
    expected = make_task(task.get('load'), task.get('victim_seed'), task.get('episode_index'))
    if task != expected:
        raise ValueError('EDGE task differs from the fixed registered plan')


def summary(tasks=None):
    tasks = build_tasks() if tasks is None else tasks
    return dict(campaign=CAMPAIGN, total=len(tasks), method='PAAD_Report', environment='FULL_EDGE',
                loads=list(LOADS), b=.5, attack_budget=500, H=1000,
                victim_seeds=list(SEEDS), configurations=15, episodes_per_configuration=EPISODES,
                episodes_per_load=250, training_episodes=0, calibration_episodes=0,
                physical_gpu=0, gpu_uuid=GPU_UUID, process_device='cuda:0',
                seed_namespace=NAMESPACE, registered_seed_min=min(t['random_seed'] for t in tasks),
                registered_seed_max=max(t['random_seed'] for t in tasks),
                count_policy='All completed evaluation episodes; no observed-attack-frequency filtering',
                aggregation='50 native_G values per victim seed; mean and sample SD of all 5 seed means',
                frozen_asset_policy='Original FULL 300-episode victim and PA-AD endpoints, seeds 0..4')


def freeze(run, tasks, settings):
    run = Path(run)
    encoded = b''.join(canonical(task) + b'\n' for task in tasks)
    asset_record = dict(full_root=settings['full_root'], full_run_root=settings['full_run_root'],
                        gpu_uuid=settings['gpu_uuid'], assets=settings['assets'])
    asset_hash = hashlib.sha256(canonical(asset_record)).hexdigest()
    specification = dict(campaign=CAMPAIGN, total=750, training=False, fixture=False,
                         task_sha256=hashlib.sha256(encoded).hexdigest(), asset_manifest_sha256=asset_hash,
                         physical_gpu=0, gpu_uuid=GPU_UUID,
                         asset_source_run=settings['full_run_root'])
    for path, value, raw in ((run / 'tasks.jsonl', tasks, encoded),
                             (run / 'run.json', specification, None),
                             (run / 'ASSET_MANIFEST.json', asset_record, None)):
        if path.exists():
            differs = path.read_bytes() != raw if raw is not None else read(path) != value
            if differs:
                raise ValueError('Existing EDGE plan or frozen resources differ: ' + path.name)
        elif raw is not None:
            atomic_bytes(path, raw)
        else:
            atomic(path, value)
    atomic(run / 'RUNTIME_PLAN.json', summary(tasks))
    return specification
