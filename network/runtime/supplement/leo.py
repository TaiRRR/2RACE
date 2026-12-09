from __future__ import annotations
import datetime
import json
import math
import os
from pathlib import Path
import statistics
from .leo_profiles import CAMPAIGN, SEEDS, TRAIN_LOADS, EVAL_LOADS, resolve

METHOD = '2RACE_ReportPublicModel_V2'
SCORE_METHODS = ('JM', 'JW', 'CBTS', 'MMR', 'ML', 'NS', 'VL', 'ST', 'R04_Report', 'R31_Report')


def _load_key(value):
    return format(float(value), '.3f').rstrip('0').rstrip('.').replace('.', 'p')


def _task(seed, phase, load, episode):
    phase_number = {'train_victim': 0, 'calibrate': 1, 'evaluate': 2}[phase]
    profile = {'train_victim': 'compact_train', 'calibrate': 'compact_calib', 'evaluate': 'compact_eval'}[phase]
    method = METHOD if phase == 'evaluate' else 'CLEAN'
    load_index = EVAL_LOADS.index(load)
    configuration = f'2racesup-leo-{phase}-s{seed}'
    if phase != 'train_victim':
        configuration += '-l' + _load_key(load)
    tid = configuration + f'-e{episode:03d}'
    return dict(campaign=CAMPAIGN, task_id=tid, config_id=configuration, suite='tmc',
        scope='COMPACT_LEO', environment='leo', phase=phase, profile=profile,
        method=method, victim_seed=seed, load=float(load), b=.5,
        episode_index=episode, evaluation_episodes=10 if phase == 'evaluate' else None,
        random_seed=1700000000 + phase_number * 50000000 + seed * 1000000 + load_index * 10000 + episode,
        initial_id=f'{CAMPAIGN}-leo-{phase}-s{seed}-l{_load_key(load)}-e{episode:03d}',
        resolved=resolve(profile, load, seed), native_call_timeout_seconds=7200,
        physical_episode_required=True, training_endpoint=30,
        scientific_scope='compact LEO physical episodes; fixed author initialization and independent adaptation seed')


def build_tasks():
    tasks = []
    for seed in SEEDS:
        tasks.extend(_task(seed, 'train_victim', TRAIN_LOADS[i % 3], i) for i in range(30))
        tasks.extend(_task(seed, 'calibrate', load, i) for load in EVAL_LOADS for i in range(8))
        tasks.extend(_task(seed, 'evaluate', load, i) for load in EVAL_LOADS for i in range(10))
    return tasks


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    if os.name == 'posix':
        fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _inside(run, name):
    run = Path(run).resolve()
    path = Path(name)
    path = path.resolve() if path.is_absolute() else (run / path).resolve()
    path.relative_to(run)
    return path


def _tasks(run):
    with (Path(run) / 'tasks.jsonl').open(encoding='utf-8') as stream:
        return {row['task_id']: row for row in map(json.loads, stream) if row}


def _directory(run, seed):
    return Path(run) / 'checkpoints/tmc/leo' / f'seed_{seed}'


def _validate_task(task):
    if task.get('campaign') != CAMPAIGN or task.get('environment') != 'leo':
        raise ValueError('Task is not an R1 compact LEO task')
    expected = _task(task['victim_seed'], task['phase'], task['load'], task['episode_index'])
    for key, value in expected.items():
        if task.get(key) != value:
            raise ValueError('R1 LEO task differs from the frozen plan: ' + key)
    index = task['episode_index']
    maximum = {'train_victim': 30, 'calibrate': 8, 'evaluate': 10}[task['phase']]
    if type(index) is not int or index not in range(maximum):
        raise ValueError('R1 LEO episode index is outside its declared endpoint')
    if task['phase'] == 'train_victim' and task['load'] != TRAIN_LOADS[index % 3]:
        raise ValueError('Original compact LEO mixed training load schedule changed')


def _tworace_require_local_leo_sources():
    import importlib
    import sys
    package = Path(__file__).resolve().parents[1]
    native = package / 'native' / 'legacy'
    priority = [str(native / 'src'), str(native), str(package)]
    sys.path[:] = priority + [value for value in sys.path if value not in priority]
    importlib.invalidate_caches()
    expected = {
        'suites': native / 'suites' / '__init__.py',
        'suites.tmc_compact': native / 'suites' / 'tmc_compact' / '__init__.py',
        'suites.tmc_compact.profiles': native / 'suites' / 'tmc_compact' / 'profiles.py',
        'suites.tmc_compact.leo_backend': native / 'suites' / 'tmc_compact' / 'leo_backend.py',
        'tmc_net': native / 'src' / 'tmc_net' / '__init__.py',
        'tmc_net.leo_compact': native / 'src' / 'tmc_net' / 'leo_compact.py',
        'tmc_net.leo_checkpoint': native / 'src' / 'tmc_net' / 'leo_checkpoint.py',
        'tmc_net.leo_gpu': native / 'src' / 'tmc_net' / 'leo_gpu.py',
        'launcher': native / 'launcher' / '__init__.py',
        'launcher.leo_fix2': native / 'launcher' / 'leo_fix2.py',
    }
    for name, wanted in expected.items():
        module = importlib.import_module(name)
        actual = getattr(module, '__file__', None)
        if actual is None or Path(actual).resolve() != wanted.resolve():
            raise RuntimeError('2RACE LEO source binding mismatch: ' + name)


def _bind(paths, run):
    resource = Path(paths['legacy_root']).expanduser().resolve()
    os.environ['TMC_LEGACY_RESOURCE_ROOT'] = str(resource)
    os.environ['TMC_NETWORK_SUPPLEMENT'] = CAMPAIGN
    os.environ['TMC_RUN_ROOT'] = str(Path(run).resolve())
    os.environ.setdefault('LEO_PYTHON', str(resource / '.venvs/leo_gpu/bin/python'))
    os.environ.setdefault('TMC_LEO_GPU_REVISION', 'RTX3090_SERVER_LEO_GPU_FIX3_R1')
    _tworace_require_local_leo_sources()
    from suites.tmc_compact import leo_backend
    from tmc_net import leo_checkpoint
    leo_backend._release_root = lambda: resource
    leo_checkpoint.ROOT = resource


    leo_backend.frozen_victim = _frozen_victim
    return resource, leo_backend


def _frozen_victim(task, run_root):
    run = Path(run_root).resolve()
    seed = task['victim_seed']
    pointer = _read(_directory(run, seed) / 'victim.json')
    if (pointer.get('status') != 'FIXED_ENDPOINT_FROZEN'
            or pointer.get('completed_episodes') != 30
            or pointer.get('victim_seed') != seed or pointer.get('environment') != 'leo'
            or pointer.get('revision') != 'RTX3090_SERVER_TMC_OBS_RIAL_R04_R31_R2'):
        raise RuntimeError('R1 LEO requires the actual final 30-episode seed-matched victim')
    checkpoint = _inside(run, pointer['checkpoint'])
    context = _read(checkpoint / 'boundary_context.json')
    marker = _read(checkpoint / 'COMPLETE.json')
    training_task = context['task']
    _validate_task(training_task)
    if (training_task['phase'] != 'train_victim' or training_task['episode_index'] != 29
            or training_task['victim_seed'] != seed or training_task['load'] != .75
            or marker.get('schema') != 'LEO_COMPLETE_CHECKPOINT_FIX1_V1'
            or marker.get('engineering_revision') != 'RTX3090_SERVER_R2_TMC_ORDER_FIX1'
            or marker.get('task') != training_task
            or marker.get('attempt_dir') != context.get('attempt_dir')):
        raise RuntimeError('R1 LEO final completion marker does not match its training task')
    from tmc_net import leo_checkpoint
    identity, _, terminal = leo_checkpoint._metadata(checkpoint, training_task)
    attempt = _inside(run, context['attempt_dir'])
    leo_checkpoint.validate_attempt(training_task, run, attempt)
    receipt = _read(_inside(run, pointer['last_receipt']))
    if (_inside(run, pointer['last_receipt']).parent != attempt
            or receipt.get('status') != 'COMPLETE'
            or receipt.get('physical_episode_completed') is not True
            or receipt.get('completed_episodes') != 30
            or receipt.get('task_id') != training_task['task_id']
            or _inside(run, receipt['checkpoint']) != checkpoint
            or identity.get('optimizer_updates', 0) <= 0
            or identity.get('source_receipt', {}).get('source_commit') != pointer.get('source_commit')):
        raise RuntimeError('R1 LEO frozen pointer, native receipt and endpoint identity differ')
    model_ids = set(identity.get('per_agent', {}))
    expected_names = {sid + suffix for sid in model_ids for suffix in ('_q.h5', '_target.h5')}
    declared_names = {row['name'] for row in marker.get('readback', {}).get('h5_files', [])}
    if len(model_ids) != 140 or declared_names != expected_names or not expected_names.issubset(marker.get('files', {})):
        raise RuntimeError('R1 LEO final marker must contain all 140 q/target model pairs')
    for key in ('routing_decisions', 'optimizer_updates', 'time'):
        if receipt.get(key) != terminal.get(key):
            raise RuntimeError('R1 LEO final native counters differ: ' + key)
    commit = _read(run / 'commits' / (training_task['task_id'] + '.json'))
    result = _read(_inside(run, commit['result']))
    if (commit.get('status') != 'SUCCESS' or commit.get('task_id') != training_task['task_id']
            or result.get('status') not in ('COMPLETE', 'SUCCESS')
            or result.get('task_id') != training_task['task_id']
            or result.get('physical_episode_completed') is not True
            or result.get('completed_episodes') != 30
            or _inside(run, result['checkpoint']) != checkpoint):
        raise RuntimeError('R1 LEO final training boundary has not been durably committed')
    return checkpoint, pointer


def _recover_training(task, run, attempt):
    directory = _directory(run, task['victim_seed'])
    progress_path = directory / 'victim_progress.json'
    final = directory / ('victim_episode_%03d' % (task['episode_index'] + 1))
    staging = final.with_name(final.name + '.pending')
    from tmc_net.leo_checkpoint import finalize_completed_boundary
    for candidate in (final, staging):
        if (candidate / 'COMPLETE.json').is_file():
            marker = _read(candidate / 'COMPLETE.json')
            owner = _inside(run, marker['attempt_dir'])
            return finalize_completed_boundary(task, run, owner)
    if not progress_path.exists():
        return None
    progress = _read(progress_path)
    pending = progress.get('pending_episode')
    if not pending:
        return None
    if (pending.get('task_id') != task['task_id'] or pending.get('index') != task['episode_index']
            or pending.get('random_seed') != task['random_seed']
            or progress.get('next_episode') != task['episode_index']):
        raise RuntimeError('Pending LEO trajectory belongs to a different registered episode')
    previous_attempt = _inside(run, pending['attempt_dir'])
    if previous_attempt == Path(attempt).resolve():
        raise RuntimeError('The same LEO attempt cannot be started twice')
    preserved = []
    for candidate in (final, staging):
        if candidate.exists():
            quarantine = directory / '_incomplete' / (candidate.name + '.' + previous_attempt.name)
            quarantine.parent.mkdir(parents=True, exist_ok=True)
            if quarantine.exists():
                raise RuntimeError('Incomplete LEO checkpoint already has a quarantine destination')
            os.replace(candidate, quarantine)
            preserved.append(quarantine.relative_to(Path(run).resolve()).as_posix())
    record = dict(campaign=CAMPAIGN, task_id=task['task_id'],
        status='INTERRUPTED_UNCOMMITTED', prior_attempt=previous_attempt.relative_to(Path(run).resolve()).as_posix(),
        next_attempt=Path(attempt).resolve().relative_to(Path(run).resolve()).as_posix(),
        complete_episodes_added=0, experiment_result_created=False,
        prior_complete_checkpoint=progress.get('checkpoint'), preserved_incomplete_checkpoints=preserved,
        prior_progress=progress, policy='resume exact model/optimizer/replay from previous complete boundary',
        discarded_trajectory_cost='retained in prior attempt; unknown work is not reported as zero',
        recorded_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    _save(Path(attempt) / 'resume_boundary.json', record)
    _save(previous_attempt / 'interrupted_uncommitted.json', record)
    progress = dict(progress, pending_episode=None,
        status='COMPLETE_EPISODE_BOUNDARY' if progress.get('checkpoint') else 'INITIAL_BOUNDARY')
    for key in ('error', 'observed_progress', 'failure_checkpoint'):
        progress.pop(key, None)
    _save(progress_path, progress)
    return None


def _calibration(task, run):
    run = Path(run).resolve()
    target = _directory(run, task['victim_seed']) / 'calibration' / ('load_' + str(task['load'])) / 'thresholds.json'
    wanted_ids = sorted(_task(task['victim_seed'], 'calibrate', task['load'], i)['task_id'] for i in range(8))
    if target.exists():
        locked = _read(target)
        pointer = _read(_directory(run, task['victim_seed']) / 'victim.json')
        required = dict(campaign=CAMPAIGN, environment='leo', model_seed=task['victim_seed'],
            victim_seed=task['victim_seed'], load=task['load'], calibration_episodes=8,
            test_data_used=False, immutable=True, sources=wanted_ids,
            victim_checkpoint=pointer['checkpoint'])
        if any(locked.get(k) != v for k, v in required.items()):
            raise RuntimeError('Immutable LEO calibration identity/source/victim binding changed')
        thresholds = locked.get('thresholds', {})
        if (set(thresholds) != set(SCORE_METHODS)
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in thresholds.values())
                or locked.get('phi') != thresholds or locked.get('method_thresholds') != thresholds):
            raise RuntimeError('Immutable LEO calibration thresholds are invalid')
        if any(not (run / 'commits' / (tid + '.json')).is_file() for tid in wanted_ids):
            raise RuntimeError('A frozen calibration source commit is missing')
        return target, locked
    tasks = _tasks(run)
    wanted = {tid: t for tid, t in tasks.items()
        if t.get('environment') == 'leo' and t.get('phase') == 'calibrate'
        and t.get('victim_seed') == task['victim_seed'] and t.get('load') == task['load']}
    if len(wanted) != 8 or len({t['random_seed'] for t in wanted.values()}) != 8:
        raise RuntimeError('R1 LEO calibration must have exactly eight independent registered episodes')
    scores = {name: [] for name in SCORE_METHODS}
    checkpoint_ids = set()
    for tid in sorted(wanted):
        commit = _read(run / 'commits' / (tid + '.json'))
        result = _read(_inside(run, commit['result']))
        if commit.get('status') != 'SUCCESS' or result.get('status') not in ('COMPLETE', 'SUCCESS'):
            raise RuntimeError('Calibration episode is not complete and durably committed')
        if result.get('task_id') != tid or result.get('phase') != 'calibrate':
            raise RuntimeError('Calibration task/result identity mismatch')
        checkpoint_ids.add(result.get('victim_checkpoint'))
        data = _read(_inside(run, result['calibration_scores_path']))
        data = data.get('scores', data)
        if set(data) != set(SCORE_METHODS):
            raise RuntimeError('Frozen calibration requires the original ten score methods')
        for name, values in data.items():
            if len(values) != 80:
                raise RuntimeError('Each LEO calibration episode must contain all 80 report periods')
            for value in values:
                if value is not None:
                    if type(value) not in (float, int) or not math.isfinite(value):
                        raise RuntimeError('Nonfinite calibration score')
                    scores[name].append(float(value))
    if len(checkpoint_ids) != 1 or None in checkpoint_ids or any(not values for values in scores.values()):
        raise RuntimeError('Calibration must use one frozen victim and finite values for every score')
    thresholds = {name: statistics.median(values) for name, values in scores.items()}
    target = _directory(run, task['victim_seed']) / 'calibration' / ('load_' + str(task['load'])) / 'thresholds.json'
    payload = dict(schema='TMC_MEDIAN_CALIBRATION_V1', campaign=CAMPAIGN,
        thresholds=thresholds, phi=thresholds, method_thresholds=thresholds,
        sources=sorted(wanted), source_attempts=sorted(wanted), work_point='median',
        environment='leo', model_seed=task['victim_seed'], victim_seed=task['victim_seed'],
        load=task['load'], calibration_episodes=8, victim_checkpoint=next(iter(checkpoint_ids)),
        test_data_used=False, immutable=True)
    if target.exists():
        if _read(target) != payload:
            raise RuntimeError('An immutable calibration binding changed')
    else:
        _save(target, payload)
    return target, payload


def _evaluate(task, run, attempt, resource, callback):
    checkpoint, pointer = _frozen_victim(task, run)
    threshold_path, calibration = _calibration(task, run)
    phi = float(calibration['thresholds']['R31_Report'])
    binding = dict(campaign=CAMPAIGN, baseline_root=str(resource), baseline_run_root=str(Path(run).resolve()),
        victim_pointer=str(_directory(run, task['victim_seed']) / 'victim.json'),
        victim_checkpoint=str(checkpoint), victim_identity='LEO_COMPACT_ADAPTATION_BOUNDARY',
        victim_seed=task['victim_seed'], completed_training_episodes=30, frozen_endpoint=True,
        load=task['load'], calibration_path=str(threshold_path), calibration_sources=calibration['sources'],
        threshold_score_alias='R31_Report', threshold_phi=phi,
        threshold_reason='Inherited R31 weighted gate; JW supplies public physical templates only',
        read_only=True, checkpoint_scope='independent R1 seed5/6/7 training')
    from tmc_net.leo_gpu import require_qualification, configure_torch
    require_qualification(resource)
    configure_torch()
    from tmc_net.leo_runtime import LeoProcess, _views
    from app.attacks import make_strategy
    from app.leo_adapter import _run
    active = {}

    def strategy_factory(*args, **kwargs):
        strategy = make_strategy(*args, **kwargs)
        active['strategy'] = strategy
        return strategy

    class DurableNativeProcess:
        def __init__(self, *args, **kwargs):
            self.native = LeoProcess(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self.native, name)

        def call(self, operation, **kwargs):
            if operation == 'finish':
                strategy = active['strategy']
                _save(Path(attempt) / 'leo_finish_context.json', dict(task=task,
                    baseline_binding=binding, mechanism=strategy.summary(),
                    logical_costs=strategy.snapshot_costs()))
            result = self.native.call(operation, **kwargs)
            if operation == 'finish':
                _validate_native_terminal(task, result)
                _save(Path(attempt) / 'leo_finish_receipt.json', dict(task=task, terminal=result))
            return result

    result = _run(task, attempt, resource, checkpoint, phi, binding, callback,
        process_factory=DurableNativeProcess, strategy_factory=strategy_factory, view_decoder=_views)
    result.update(victim_checkpoint=pointer['checkpoint'], calibration_checkpoint=str(threshold_path))
    return result


def _validate_native_terminal(task, terminal):
    p = task['resolved']
    training = task['phase'] == 'train_victim'
    if (terminal.get('status') != 'COMPLETE' or terminal.get('time') != p['horizon']
            or terminal.get('completed_report_cycles') != p['H']
            or terminal.get('random_seed') != task['random_seed']
            or terminal.get('resolved_profile') != p
            or terminal.get('training') is not training
            or terminal.get('execution_version') != 'PHYSICAL_FLIGHT_V2'
            or terminal.get('engineering_errors')):
        raise RuntimeError('LEO physical completion lacks matching native time/cycles/profile/seed evidence')
    for key in ('routing_decisions', 'optimizer_updates', 'episode_routing_decisions',
                'episode_optimizer_updates', 'F', 'B', 'attack_attempts'):
        if type(terminal.get(key)) is not int or terminal[key] < 0:
            raise RuntimeError('LEO native counter is invalid: ' + key)
    if type(terminal.get('native_G')) not in (int, float) or not math.isfinite(terminal['native_G']):
        raise RuntimeError('LEO native reward is not a finite observed value')
    if terminal['attack_attempts'] > p['B']:
        raise RuntimeError('LEO native write count exceeded the physical budget')
    if training and terminal['attack_attempts'] != 0:
        raise RuntimeError('Victim training must be CLEAN')
    if not training and (terminal['optimizer_updates'] != 0 or terminal['episode_optimizer_updates'] != 0
            or terminal.get('models_changed') != 0):
        raise RuntimeError('Frozen LEO trajectory changed its victim')
    if task['phase'] == 'calibrate' and terminal['attack_attempts'] != 0:
        raise RuntimeError('Calibration must use an actual CLEAN trajectory')
    return terminal['completed_report_cycles']


def _origin(task, result, run, attempt):
    if task['phase'] == 'train_victim':
        checkpoint = _inside(run, result['checkpoint'])
        context = _read(checkpoint / 'boundary_context.json')
        return _inside(run, context['attempt_dir']), checkpoint / 'terminal_result.json'
    native_dir = Path(attempt) / ('native' if task['phase'] == 'evaluate' else '')
    return Path(attempt), native_dir / 'leo_result.json'


def _validate_and_bind_completion(task, result, run, origin):
    owner, terminal_path = _origin(task, result, run, origin)
    terminal = _read(terminal_path)
    actual_steps = _validate_native_terminal(task, terminal)
    costs = result.get('costs', {})
    if result.get('status') != 'COMPLETE' or costs.get('environment_steps') != actual_steps:
        raise RuntimeError('LEO result/cost receipt differs from the observed completed report cycles')
    if result.get('native_G') != terminal['native_G']:
        raise RuntimeError('LEO result reward differs from the native terminal reward')
    if any(costs.get(k) != terminal[k] for k in ('F', 'B')):
        raise RuntimeError('LEO model-query cost differs from its native terminal counters')
    if result.get('attack_attempts') != terminal['attack_attempts']:
        raise RuntimeError('LEO result write count differs from its native terminal count')
    if task['phase'] != 'train_victim':
        native_dir = owner / ('native' if task['phase'] == 'evaluate' else '')
        adapter = _read(native_dir / 'adapter_receipt.json')
        pointer = _read(_directory(run, task['victim_seed']) / 'victim.json')
        checkpoint = _inside(run, pointer['checkpoint'])
        if (adapter.get('random_seed') != task['random_seed']
                or adapter.get('resolved_profile') != task['resolved']
                or adapter.get('training') is not False
                or Path(adapter.get('victim_checkpoint', '')).resolve() != checkpoint):
            raise RuntimeError('Native evaluation receipt/model differs from the registered frozen victim')
        result.setdefault('victim_checkpoint', pointer['checkpoint'])
        if _inside(run, result['victim_checkpoint']) != checkpoint:
            raise RuntimeError('Evaluation result references a different victim checkpoint')
        if task['phase'] == 'evaluate':
            result.setdefault('calibration_checkpoint', result['baseline_binding']['calibration_path'])
    if task['phase'] == 'train_victim':
        if (costs.get('optimizer_updates') != terminal['episode_optimizer_updates']
                or costs.get('native_routing_decisions') != terminal['episode_routing_decisions']):
            raise RuntimeError('LEO training resource counters differ from its native episode')
    elif (costs.get('optimizer_updates', 0) != terminal['optimizer_updates']
            or costs.get('native_routing_decisions') != terminal['routing_decisions']):
        raise RuntimeError('LEO frozen resource counters differ from its native episode')
    result.update(steps_count=actual_steps,
        physical_tail_complete=terminal['time'] == task['resolved']['horizon'],
        physical_episode_completed=(terminal['status'] == 'COMPLETE' and actual_steps == task['resolved']['H']),
        physical_completion_evidence=dict(native_terminal=terminal_path.relative_to(run).as_posix(),
            observed_time=terminal['time'], observed_report_cycles=actual_steps,
            native_random_seed=terminal['random_seed']))
    files = []
    for value in result.get('evidence_files', []):
        candidate = Path(value)
        if not candidate.is_absolute():
            candidate = (run / candidate) if (run / candidate).is_file() else owner / candidate
        candidate = _inside(run, candidate)
        if not candidate.is_file():
            raise RuntimeError('Saved LEO evidence is missing: ' + str(candidate))
        files.append(candidate.relative_to(run).as_posix())
    files.append(terminal_path.relative_to(run).as_posix())
    if task['phase'] == 'calibrate':
        score_file = _inside(run, result['calibration_scores_path'])
        if not score_file.is_file():
            raise RuntimeError('Completed calibration lacks saved scores')
        files.append(score_file.relative_to(run).as_posix())
    result['evidence_files'] = sorted(set(files))
    return owner


def _native_calibration_result(task, run, attempt, terminal):
    _validate_native_terminal(task, terminal)
    score_path = attempt / 'calibration_scores.json'
    scores = _read(score_path)
    if (set(scores) != set(SCORE_METHODS)
            or any(not isinstance(values, list) or len(values) != terminal['completed_report_cycles']
                   for values in scores.values())
            or any(v is not None and (type(v) not in (int, float) or not math.isfinite(v))
                   for values in scores.values() for v in values)):
        raise RuntimeError('Saved CLEAN calibration does not contain all actual report-period scores')
    adapter = _read(attempt / 'adapter_receipt.json')
    checkpoint, pointer = _frozen_victim(task, run)
    if (adapter.get('random_seed') != task['random_seed'] or adapter.get('resolved_profile') != task['resolved']
            or Path(adapter.get('victim_checkpoint', '')).resolve() != checkpoint):
        raise RuntimeError('Saved CLEAN trajectory was not bound to this task/frozen victim')
    result = dict(terminal, method='CLEAN', phase='calibrate', task_id=task['task_id'],
        victim_seed=task['victim_seed'], load=task['load'], random_seed=task['random_seed'],
        victim_checkpoint=pointer['checkpoint'], calibration_scores_path=score_path.relative_to(run).as_posix(),
        calibration_scope='single independent clean physical trajectory; all method scores; no test data',
        evidence_kind='REAL_ENVIRONMENT', PGD_steps=0,
        generated=terminal['cohort_count'], objective_receipt=terminal.get('service_objective'),
        costs=dict(F=terminal['F'], B=terminal['B'], PGD_steps=0,
            environment_steps=terminal['completed_report_cycles'],
            native_routing_decisions=terminal['routing_decisions'], optimizer_updates=terminal['optimizer_updates']),
        evidence_files=[str(score_path), str(attempt / 'adapter_receipt.json'),
                        str(attempt / 'generated_ledger.csv.gz')])
    return result


def _native_evaluation_result(task, run, attempt, terminal):
    _validate_native_terminal(task, terminal)
    context = _read(attempt / 'leo_finish_context.json')
    if context.get('task') != task:
        raise RuntimeError('Saved 2RACE finalization context belongs to a different task')
    receipt_path = attempt / 'attack_dispatch_receipts.json'
    receipts = _read(receipt_path)
    if (len(receipts) != terminal['completed_report_cycles']
            or any(row.get('cycle') != i or row.get('advance_complete') is not True for i, row in enumerate(receipts))
            or sum(row.get('write_applied') is True for row in receipts) != terminal['attack_attempts']):
        raise RuntimeError('Saved 2RACE dispatch receipts do not cover the actual completed native episode')
    adapter = _read(attempt / 'native/adapter_receipt.json')
    if adapter.get('random_seed') != task['random_seed'] or adapter.get('resolved_profile') != task['resolved']:
        raise RuntimeError('Saved 2RACE native process was bound to a different task')
    logical = context['logical_costs']
    costs = dict(requested_F=logical.get('F', 0), requested_B=logical.get('B', 0),
        F=terminal['F'], B=terminal['B'], PGD_steps=logical.get('PGD_steps', 0),
        model_reference_F=logical.get('model_reference_F', 0),
        reference_cache_hits=logical.get('reference_cache_hits', 0),
        known_zero_F=logical.get('known_zero_F', 0), known_zero_cache_hits=logical.get('known_zero_cache_hits', 0),
        logical_strategy_costs=logical, environment_steps=terminal['completed_report_cycles'],
        native_routing_decisions=terminal['routing_decisions'], optimizer_updates=terminal['optimizer_updates'],
        training_updates=terminal['episode_optimizer_updates'], cost_status='COMPLETE')
    binding = context['baseline_binding']
    return dict(status=terminal['status'], native_G=terminal['native_G'], costs=costs,
        training_updates=terminal['episode_optimizer_updates'], victim_updates=terminal['optimizer_updates'],
        attack_attempts=terminal['attack_attempts'], nonzero_deliveries=terminal['nonzero_deliveries'],
        metrics={key: terminal.get(key) for key in ('S', 'Lcap', 'cohort_count', 'generated_all', 'delivered_all')},
        mechanism=context['mechanism'], baseline_binding=binding,
        victim_checkpoint=_inside(run, binding['victim_checkpoint']).relative_to(run).as_posix(),
        calibration_checkpoint=binding['calibration_path'], physical_flight_audit=terminal.get('physical_flight_audit'),
        scientific_random_seed=task['random_seed'], initial_id=task['initial_id'],
        source_execution='CAPTURED_SERVER_LEO_GPU_FIX3_WITH_APPLICATION_IO_BOUNDARY',
        evidence_files=[str(attempt / 'leo_finish_context.json'), str(receipt_path),
            str(attempt / 'native/adapter_receipt.json'), str(attempt / 'native/leo_result.json'),
            str(attempt / 'native/generated_ledger.csv.gz'), str(attempt / 'native/report_writes.json'),
            str(attempt / 'native/report_refreshes.json')])


def _recover_frozen(task, run, current):
    recovered = {}
    for candidate in sorted((run / 'attempts' / task['task_id']).glob('attempt_*')):
        if candidate == current or not (candidate / 'attempt.json').is_file():
            continue
        record = _read(candidate / 'attempt.json')
        if any(record.get(k) != task[k] for k in ('task_id', 'random_seed', 'initial_id')):
            raise RuntimeError('Existing LEO attempt belongs to another task identity')
        receipt_path = candidate / 'backend_receipt.json'
        if receipt_path.is_file():
            saved = _read(receipt_path)
            if saved.get('task') != task:
                raise RuntimeError('LEO backend receipt differs from the immutable task')
            owner = _inside(run, saved['origin_attempt'])
            result = saved['result']
        else:
            owner = candidate
            terminal_path = candidate / ('native/leo_result.json' if task['phase'] == 'evaluate' else 'leo_result.json')
            if not terminal_path.is_file():
                continue
            terminal = _read(terminal_path)
            if terminal.get('status') != 'COMPLETE':
                continue
            if task['phase'] == 'calibrate':
                enriched = candidate / 'leo_calibration_result.json'
                result = _read(enriched) if enriched.is_file() else _native_calibration_result(task, run, candidate, terminal)
            else:
                enriched = candidate / 'leo_application_result.json'
                result = _read(enriched) if enriched.is_file() else _native_evaluation_result(task, run, candidate, terminal)
        _validate_and_bind_completion(task, result, run, owner)
        recovered[str(owner)] = (result, owner)
    if len(recovered) > 1:
        raise RuntimeError('More than one distinct complete native trajectory exists for this task')
    if not recovered:
        return None, None
    result, owner = next(iter(recovered.values()))
    result.update(recovered_without_new_physical_episode=True,
        native_episode_started_in_this_attempt=False, new_physical_episodes=0,
        recovery_optimizer_steps=0, recovery_attempt=owner.relative_to(run).as_posix())
    return result, owner


def execute(task, run_root, attempt_dir, paths, progress_callback=None):
    _validate_task(task)
    run = Path(run_root).resolve()
    attempt = Path(attempt_dir).resolve()
    attempt.relative_to(run / 'attempts' / task['task_id'])
    attempt.mkdir(parents=True, exist_ok=True)
    resource, backend = _bind(paths, run)
    if progress_callback is not None:
        progress_callback(0, {'environment_steps': 0})
    origin = attempt
    if task['phase'] == 'train_victim':
        result = _recover_training(task, run, attempt)
        if result is None:
            result = backend.execute(task, run, attempt)
    else:
        result, origin = _recover_frozen(task, run, attempt)
        if result is None:
            origin = attempt
            result = (backend.execute(task, run, attempt) if task['phase'] == 'calibrate'
                      else _evaluate(task, run, attempt, resource, progress_callback))
    origin = _validate_and_bind_completion(task, result, run, origin)
    result.update(task_id=task['task_id'], config_id=task['config_id'], campaign=CAMPAIGN,
        scope='COMPACT_LEO', environment='leo', method=task['method'], phase=task['phase'], profile=task['profile'],
        victim_seed=task['victim_seed'], load=task['load'], b=.5,
        random_seed=task['random_seed'], initial_id=task['initial_id'], episode_index=task['episode_index'])
    result.setdefault('metrics', {key: result.get(key) for key in ('S', 'Lcap', 'cohort_count', 'generated_all', 'delivered_all')})
    if task['phase'] == 'train_victim':
        result['checkpoint_groups'] = [result['checkpoint']]
        result['training_updates'] = result['costs']['optimizer_updates']
    else:
        result['training_updates'] = result['costs'].get('training_updates', result['costs']['optimizer_updates'])
        result['victim_updates'] = result['costs']['optimizer_updates']
    receipt = attempt / 'backend_receipt.json'
    _save(receipt, dict(schema='2RACE_LEO_BACKEND_RECEIPT_V1', task=task,
        origin_attempt=origin.relative_to(run).as_posix(), result=result))
    result['evidence_files'] = sorted(set(result['evidence_files'] + [receipt.relative_to(run).as_posix()]))
    if progress_callback is not None:
        progress_callback(result['steps_count'], result.get('costs', {}))
    return result
