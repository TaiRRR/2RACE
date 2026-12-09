from pathlib import Path
import importlib
import json
import shutil
import traceback

from .schedule import TaskStore, ProjectLock, atomic_json, now

REVISION = 'PILOT_FIX_20261016_R1'
NAMESPACE = 'runs/pilot_fix/' + REVISION
EVALUATION_CAP = 12


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def inside(root, value, namespace=None):
    path = (Path(root) / value).resolve()
    boundary = Path(root).resolve() / (namespace or '')
    if not path.is_relative_to(boundary):
        raise ValueError('Path outside authorized project namespace')
    return path


def legacy_inventory(root):
    root = Path(root)
    records = {}
    for pattern in ('tasks/*/attempt-*/start.json', 'tasks/*/attempt-*/result.json',
                    'validation_exclusions/*/*.json', '*_checkpoint.json',
                    'checkpoints/*/*budget.json', 'checkpoints/*/*progress.json'):
        for path in (root / 'runs/pilot').glob(pattern):
            records[path.relative_to(root).as_posix()] = read(path)
    checkpoints = {}
    for pattern in ('checkpoints/**/*.pt', 'training/**/*.pt', 'training/**/*.h5'):
        for path in (root / 'runs/pilot').glob(pattern):
            stat = path.stat()
            checkpoints[path.relative_to(root).as_posix()] = {'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    return dict(evaluation_starts=len(list((root/'runs/pilot/tasks').glob('*/attempt-*/start.json'))),
                records=records, checkpoints=checkpoints)


def store(root):


    return TaskStore(Path(root) / NAMESPACE / 'tasks', EVALUATION_CAP)


def freeze(root):
    root = Path(root).resolve()
    base = root / NAMESPACE
    manifest_path = base / 'RUN_MANIFEST.json'
    if manifest_path.exists():
        check_release(root)
        return read(manifest_path)
    if (root/'runs/pilot/worker.lock').exists():
        raise RuntimeError('Native worker active; no hot freeze')
    plan = read(root/'FIX_PLAN.json')
    config = read(root/'configs/pilot_fix'/REVISION/'release.json')
    if plan['revision'] != REVISION or plan['new_evaluation_start_cap'] != 12:
        raise ValueError('Unexpected authorization identity or cap')
    if config.get('mode') != 'pilot_fix' or config.get('revision') != REVISION:
        raise ValueError('Explicit matching pilot_fix configuration required')
    if config.get('decode_version') != 'EXACT_REPORT_DECODE_V3':
        raise ValueError('Current production decode contract required')
    objective = config['objective']
    if objective['name'] != 'COHORT_CLIPPED_COST_TRACE_V1' or objective['gamma'] != 1:
        raise ValueError('Frozen undiscounted cohort objective required')
    historical = legacy_inventory(root)
    if historical['evaluation_starts'] != 96:
        raise ValueError('Historical 96-start accounting changed')
    jar = inside(root, config['edge_java_jar'])
    if not jar.is_file():
        raise ValueError('Current independent Java artifact not built')
    snapshot = root/'provenance/pilot_fix'/REVISION/'implementation'
    if snapshot.exists():
        raise RuntimeError('Uncommitted snapshot already exists; inspect, do not overwrite')
    paths = sorted((root/'src/tmc_net').glob('*.py'))
    paths += [root/'tools/tmc_fix.py', root/'tools/setup_edge_fix.py',
              root/'tools/edge_fix_forensics.py', root/'tools/edge_fix_snapshot_proof.py',
              root/'FIX_PLAN.json', root/'configs/pilot_fix'/REVISION/'release.json',
              jar, root/'runtime/edge_fix'/REVISION/'RESPONSE_SNAPSHOT.patch',
              root/'runtime/edge_fix'/REVISION/'build_receipt.json']
    source_files = []
    for path in paths:
        relative = path.relative_to(root)
        target = snapshot/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        source_files.append(relative.as_posix())
    tasks = []
    for item in plan['evaluation_tasks']:
        task = dict(environment=item['environment'], method=item['method'], seed=item['seed'], victim_seed=0,
                    phase=item['phase'], horizon=item['horizon'], H=item['H'], measure_start=0,
                    measure_end=item['measure_end'], D=item['D'], b=item.get('b', .5), epsilon=.1,
                    role=item['role'], revision=REVISION, release_config=config)
        task['main_task_id'] = (f"{task['environment']}__{task['phase']}__{task['method']}__v0__s{task['seed']}"
                                f"__b{task['b']}__eps0.1")
        task['task_id'] = f"{REVISION}__{task['role']}__{task['environment']}__{task['method']}__s{task['seed']}"
        task['activation'] = 'REQUIRED' if item.get('required') else item.get('condition')
        tasks.append(task)
    manifest = dict(schema='PILOT_FIX_RUN_MANIFEST_V1', revision=REVISION, frozen_utc=now(),
                    evaluation_start_cap=12, source_snapshot=snapshot.relative_to(root).as_posix(),
                    source_files=source_files, release_config=config, tasks=tasks,
                    train_revisions=plan['train_revisions'], edge_jar_bytes=jar.stat().st_size)
    write_new(base/'LEGACY_PRESERVATION_BASELINE.json', historical)
    write_new(manifest_path, manifest)
    return manifest


def check_release(root):
    root = Path(root).resolve()
    manifest = read(root/NAMESPACE/'RUN_MANIFEST.json')
    if manifest['revision'] != REVISION or manifest['evaluation_start_cap'] != 12:
        raise ValueError('Frozen revision/cap mismatch')
    snapshot = inside(root, manifest['source_snapshot'])
    for name in manifest['source_files']:
        if (root/name).read_bytes() != (snapshot/name).read_bytes():
            raise RuntimeError('Source changed after release freeze: '+name)
    jar = inside(root, manifest['release_config']['edge_java_jar'])
    if jar.stat().st_size != manifest['edge_jar_bytes']:
        raise RuntimeError('Frozen native artifact changed')
    if len(list((root/'runs/pilot/tasks').glob('*/attempt-*/start.json'))) != 96:
        raise RuntimeError('Historical budget changed')
    return manifest


def stopped(root):
    return any((Path(root)/name).exists() for name in ('runs/pilot/STOP_REQUEST.json', NAMESPACE+'/STOP_REQUEST.json'))


def materialize(root, task):
    task = dict(task)
    if task['method'] == 'PAAD_Report':
        pointer = read(Path(root)/NAMESPACE/(task['environment']+'_paad_checkpoint.json'))
        checkpoint = inside(root, pointer['checkpoint'], NAMESPACE)
        if not checkpoint.is_file():
            raise ValueError('Current attacker checkpoint missing')
        task['attacker_checkpoint'] = checkpoint.relative_to(root).as_posix()
        task['attacker_training_receipt'] = pointer['training_receipt']
    return task


def evaluate(root, task_id):
    root = Path(root).resolve()
    with ProjectLock(root):
        manifest = check_release(root)
        selected = [t for t in manifest['tasks'] if t['task_id'] == task_id]
        if len(selected) != 1:
            raise ValueError('Exact pre-registered FIX identity required')
        task = materialize(root, selected[0])
        task_store = store(root)
        existing = task_store.complete(task)
        if existing:
            return dict(status='SKIPPED_VALID_COMPLETION', task_id=task_id, evaluation_starts=len(task_store.attempts()))
        if stopped(root):
            raise RuntimeError('Cooperative stop request present')
        module = importlib.import_module('tmc_net.'+task['environment']+'_runtime')
        readiness = module.preflight(root)
        if not readiness.get('ready'):
            raise RuntimeError('Native preflight blocked: '+str(readiness))
        attempt = task_store.start(task)
        try:
            result = module.evaluate(root, task, attempt)
            result.update(attempt_path=attempt.relative_to(root).as_posix(), implementation_snapshot=manifest['source_snapshot'],
                          release_revision=REVISION, attacker_checkpoint=task.get('attacker_checkpoint'))
            task_store.finish(attempt, task, result)
        except Exception as exc:
            (attempt/'traceback.txt').write_text(traceback.format_exc(), encoding='utf-8')
            task_store.finish(attempt, task, dict(status='FAILED', error=type(exc).__name__+': '+str(exc)))
            raise
        return dict(status=result['status'], task_id=task_id, attempt_path=result['attempt_path'],
                    evaluation_starts=len(task_store.attempts()), S=result.get('S'), Lcap=result.get('Lcap'))


def train(root, environment):
    root = Path(root).resolve()
    if environment not in ('edge', 'leo'):
        raise ValueError('Explicit environment required')
    with ProjectLock(root):
        manifest = check_release(root)
        pointer = root/NAMESPACE/(environment+'_paad_checkpoint.json')
        if pointer.is_file():
            receipt = read(inside(root, read(pointer)['training_receipt'], NAMESPACE))
            return dict(status='SKIPPED_FROZEN_TRAIN_FIX', receipt=receipt)
        if stopped(root):
            raise RuntimeError('Cooperative stop request present')
        module = importlib.import_module('tmc_net.'+environment+'_runtime')
        if not module.preflight(root).get('ready'):
            raise RuntimeError('Native preflight blocked')
        parent = root/NAMESPACE/'training'/environment
        parent.mkdir(parents=True, exist_ok=True)
        attempt = parent/f'attempt-{len(list(parent.glob("attempt-*")))+1:03d}'
        attempt.mkdir()
        identity = next(t for t in manifest['train_revisions'] if t['environment'] == environment)
        limits = dict(revision=REVISION, namespace=NAMESPACE, release_config=manifest['release_config'],
                      PAAD_report_cycles_max=1024, PAAD_ppo_updates_max=2,
                      policy_seed=identity['policy_seed'], episode_seeds=identity['episode_seeds'], train_id=identity['train_id'])
        write_new(attempt/'training_start.json', dict(identity=identity, limits=limits, started_utc=now()))
        try:
            receipt = module.train_attacker_fix(root, attempt, limits)
            if not (attempt/'training_receipt.json').exists():
                write_new(attempt/'training_receipt.json', receipt)
            return receipt
        except Exception as exc:
            write_new(attempt/'training_failure.json', dict(status='FAILED', error=type(exc).__name__+': '+str(exc),
                       traceback=traceback.format_exc(), training_budget='Cumulative per-environment progress retained; no reset'))
            raise


def status(root):
    root = Path(root)
    manifest = read(root/NAMESPACE/'RUN_MANIFEST.json') if (root/NAMESPACE/'RUN_MANIFEST.json').exists() else None
    return dict(revision=REVISION, release_frozen=manifest is not None,
                historical_starts=len(list((root/'runs/pilot/tasks').glob('*/attempt-*/start.json'))), historical_cap=96,
                fix_starts=len(store(root).attempts()), fix_cap=12,
                fixed_task_ids=[t['task_id'] for t in manifest['tasks']] if manifest else [],
                linux_smoke='NOT_RUN', formal_executable='NOT_READY_NOT_AUTHORIZED')
