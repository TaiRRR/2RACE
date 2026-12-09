from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from datetime import datetime, timezone

CAMPAIGN = '2RACE_FULL_EDGE_PAAD_NEWLOAD_R1'
CHAIN = '2RACE_MMR_THEN_EDGE_PAAD_R1'
GPU_UUID = 'GPU-1d0470b5-de6b-e45e-0488-b78a7f45f611'


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      allow_nan=False, separators=(',', ':')).encode('utf-8')


def sync_dir(path):
    descriptor = os.open(str(path), os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_dir(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic(path, value):
    atomic_bytes(path, canonical(value) + b'\n')


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def inside(root, value):
    root = Path(root).resolve()
    path = (root / value).resolve()
    path.relative_to(root)
    if path == root:
        raise ValueError('A file path is required, not the run directory')
    return path


def kernel_lock(path):
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(descriptor)
        return None
    return descriptor


def process_identity(pid):
    try:
        path = Path('/proc') / str(int(pid))
        text = (path / 'stat').read_text()
        fields = text[text.rfind(')') + 2:].split()
        return dict(pid=int(pid), start_ticks=fields[19], state=fields[0],
                    boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    except (OSError, ValueError, IndexError, TypeError):
        return None


def is_live(record):
    if not isinstance(record, dict):
        return False
    current = process_identity(record.get('pid', -1))
    return bool(current and current['state'] != 'Z' and
                all(current[key] == record.get(key) for key in ('pid', 'start_ticks', 'boot_id')))


def validate_result(result, task):
    from .plan import validate_task
    validate_task(task)
    if result.get('task') != task or result.get('task_id') != task['task_id']:
        raise ValueError('Completed EDGE result differs from its frozen task')
    if result.get('campaign') != CAMPAIGN or result.get('status') != 'COMPLETE':
        raise ValueError('Only complete results from this campaign may be committed')
    for key in ('environment', 'method', 'phase', 'load', 'b', 'victim_seed', 'episode_index', 'random_seed'):
        if result.get(key) != task[key]:
            raise ValueError('Result identity differs for ' + key)
    if result.get('resolved') != task['resolved']:
        raise ValueError('Physical episode parameters differ from the frozen profile')
    if result.get('physical_episode_completed') is not True or result.get('completed_periods') != 1000:
        raise ValueError('A complete 1,000-period physical episode is required')
    if result.get('costs', {}).get('environment_steps') != 1000:
        raise ValueError('Environment-step evidence does not cover all 1,000 periods')
    if result.get('weights_updated') is not False or result.get('optimizer_updates_in_this_attempt') != 0:
        raise ValueError('Frozen evaluation must not update any model')
    attempts, nonzero = result.get('attack_attempts'), result.get('nonzero_deliveries')
    if type(attempts) is not int or type(nonzero) is not int or not 0 <= nonzero <= attempts <= 500:
        raise ValueError('Report-write counters exceed the 500-attempt budget')
    for name in ('native_G', 'max_actual_report_norm'):
        value = result.get(name)
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError('Missing finite native metric: ' + name)
    if not 0 <= result['max_actual_report_norm'] <= task['resolved']['epsilon'] + 1e-5:
        raise ValueError('A report perturbation exceeds the fixed L2 radius')
    if result.get('budget_B') != 500:
        raise ValueError('Stored attack budget differs from b x H')
    if not result.get('completed_utc') or not result.get('asset_manifest_sha256'):
        raise ValueError('Missing completion or frozen asset provenance')
    if not result.get('artifacts') or not isinstance(result['artifacts'], list):
        raise ValueError('Native ledger and period evidence are required')
    canonical(result)


def validate_artifacts(run, result):
    required = ('objects.jsonl.gz', 'periods.jsonl')
    paths = [inside(run, path) for path in result['artifacts']]
    names = {path.name for path in paths}
    if not set(required) <= names:
        raise ValueError('Both object ledger and physical period trace must be retained')
    expected_attempt = (Path(run) / 'attempts' / result['task_id']).resolve()
    for path in paths:
        path.relative_to(expected_attempt)
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError('Missing or empty completed native artifact: ' + str(path))
    return paths


def publish(run, task, complete):
    run = Path(run).resolve()
    complete = inside(run, Path(complete).resolve())
    if complete.parent.parent != run / 'attempts' / task['task_id']:
        raise ValueError('Completion receipt belongs to a different task')
    result = read(complete)
    validate_result(result, task)
    validate_artifacts(run, result)
    if result['asset_manifest_sha256'] != read(run / 'run.json')['asset_manifest_sha256']:
        raise ValueError('Completed result used different frozen assets')
    result_path = run / 'results' / (task['task_id'] + '.json')
    marker_path = run / 'commits' / (task['task_id'] + '.json')
    if result_path.exists() and read(result_path) != result:
        raise ValueError('A different complete result is already present')
    if not result_path.exists():
        atomic(result_path, result)
    marker = dict(status='SUCCESS', campaign=CAMPAIGN, task_id=task['task_id'],
                  result=result_path.relative_to(run).as_posix(), result_sha256=digest(result_path),
                  complete_evidence=complete.relative_to(run).as_posix(),
                  completed_utc=result['completed_utc'])
    if marker_path.exists() and read(marker_path) != marker:
        raise ValueError('An existing scientific commit differs')
    if not marker_path.exists():
        atomic(marker_path, marker)
    return result


def committed(run, task):
    run = Path(run)
    marker_path = run / 'commits' / (task['task_id'] + '.json')
    if not marker_path.is_file():
        return None
    marker = read(marker_path)
    expected = 'results/' + task['task_id'] + '.json'
    if (marker.get('status') != 'SUCCESS' or marker.get('campaign') != CAMPAIGN or
            marker.get('task_id') != task['task_id'] or marker.get('result') != expected):
        raise ValueError('Invalid EDGE scientific commit')
    result_path = inside(run, expected)
    if digest(result_path) != marker.get('result_sha256'):
        raise ValueError('Committed result bytes changed: ' + task['task_id'])
    result = read(result_path)
    validate_result(result, task)
    validate_artifacts(run, result)
    if result['asset_manifest_sha256'] != read(run / 'run.json')['asset_manifest_sha256']:
        raise ValueError('Committed frozen model provenance differs')
    return result


def _native_trace_evidence(path, native, task, training_identity):
    attempts = nonzero = 0
    norms, rewards = [], []
    query_costs = dict(F=0, B=0, PGD_steps=0)
    source_commit = 'ef04e7912abc0937531ba95920a1b78688cd023e'
    with Path(path).open('r', encoding='utf-8') as stream:
        count = 0
        for cycle, line in enumerate(stream):
            row = json.loads(line)
            if cycle >= 1000 or row.get('cycle') != cycle or row.get('barrier') != cycle + 1:
                raise ValueError('Native recovery requires consecutive cycles 0..999 and barriers 1..1000')
            reward = row.get('native_reward')
            if type(reward) not in (int, float) or not math.isfinite(reward):
                raise ValueError('Native period reward is not finite')
            actions, components = row.get('actions'), row.get('reward_components')
            if (not isinstance(actions, dict) or len(actions) != task['resolved']['controllers']
                    or not isinstance(components, dict) or not set(components).issubset(actions)):
                raise ValueError('Native period is missing controller actions or reward components')
            values = [item.get('reward') for item in components.values()]
            if (any(type(value) not in (int, float) or not math.isfinite(value) for value in values)
                    or not math.isclose(math.fsum(values), reward, rel_tol=1e-12, abs_tol=1e-9)):
                raise ValueError('Native reward components disagree with the stored period reward')
            attack = row.get('attack', {})
            expected = dict(method='PAAD_Report', source_commit=source_commit,
                            training=False, policy_updates=300, training_cycles=300000,
                            training_revision=training_identity, cycle=cycle, H=1000,
                            epsilon=.1, alpha=.01, model_query_only=True)
            if any(attack.get(key) != value for key, value in expected.items()):
                raise ValueError('Native PAAD trace does not preserve the frozen evaluation policy')
            costs = attack.get('costs', {})
            for key in query_costs:
                value = costs.get(key)
                if type(value) is not int or value < 0:
                    raise ValueError('Native PAAD period query counter is invalid')
                query_costs[key] += value
            write = row.get('cache_write')
            if write is None:
                if attack.get('budget_charge') != 0 or costs['PGD_steps'] != 0:
                    raise ValueError('A native WAIT period must not spend a report-write budget')
            else:
                attempts += 1
                if (not isinstance(write, dict) or write.get('cycle') != cycle
                        or write.get('attempt') != attempts or attack.get('budget_charge') != 1
                        or costs['PGD_steps'] != 20 or costs['B'] != 20):
                    raise ValueError('Native report writes do not match the registered PAAD construction')
                norm = write.get('norm')
                original, delivered = write.get('original'), write.get('delivered')
                if (type(norm) not in (int, float) or not math.isfinite(norm) or not 0 <= norm <= .1
                        or not isinstance(original, list) or not isinstance(delivered, list)
                        or not original or len(original) != len(delivered)
                        or any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1
                               for value in original + delivered)):
                    raise ValueError('Native report delivery has invalid coordinates or L2 radius')
                reconstructed = math.sqrt(sum((a - b) ** 2 for a, b in zip(original, delivered)))
                if not math.isclose(reconstructed, norm, rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError('Native delivered-report norm disagrees with the saved coordinates')
                nonzero += int(norm > 0)
                norms.append(norm)
            rewards.append(reward)
            count += 1
    if count != 1000:
        raise ValueError('A COMPLETE native receipt has an incomplete physical period trace')
    native_reward = math.fsum(rewards)
    if (not math.isclose(native_reward, native['native_G'], rel_tol=1e-10, abs_tol=1e-6)
            or native.get('attack_attempts') != attempts or native.get('nonzero_deliveries') != nonzero
            or not 0 <= nonzero <= attempts <= 500
            or not math.isclose(max(norms, default=0.), native['max_actual_report_norm'], rel_tol=1e-10, abs_tol=1e-12)):
        raise ValueError('Native receipt reward/budget totals disagree with its complete period trace')
    if any(native.get(key) != value or native.get('costs', {}).get(key) != value
           for key, value in query_costs.items()):
        raise ValueError('Native PAAD query totals disagree with its complete period trace')
    return dict(periods=count, native_G_from_trace=native_reward,
                attack_attempts=attempts, nonzero_deliveries=nonzero, query_costs=query_costs)


def _native_ledger_evidence(path, native):
    import gzip
    from collections import Counter
    records, source_counts = {}, Counter()
    events = 0
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            identity, event, when = str(row['id']), row['event'], row['time']
            if type(when) not in (int, float) or not math.isfinite(when) or not 0 <= when <= 1000:
                raise ValueError('Native object ledger contains an invalid physical event time')
            if event == 'generated':
                if identity in records:
                    raise ValueError('Native object ledger contains duplicate generation identities')
                records[identity] = dict(generated=when, delivered=None)
                source_counts[str(row['source'])] += 1
            else:
                if identity not in records or when < records[identity]['generated']:
                    raise ValueError('Native object event has no preceding generation')
                if event == 'delivered':
                    if records[identity]['delivered'] is not None:
                        raise ValueError('Native object ledger contains duplicate delivery')
                    records[identity]['delivered'] = when
            events += 1
    cohort = [row for row in records.values() if 0 <= row['generated'] <= 900]
    if not cohort:
        raise ValueError('Complete native evaluation must contain its observed generation cohort')
    delays = [None if row['delivered'] is None else row['delivered'] - row['generated'] for row in cohort]
    on_time = sum(value is not None and value <= 100 for value in delays)
    success = 100 * on_time / len(cohort)
    lcap = math.fsum(value if value is not None and value <= 100 else 100 for value in delays) / len(cohort)
    objective = native.get('objective_receipt', {})
    if (native.get('generated') != len(cohort) or native.get('all_generated') != len(records)
            or native.get('on_time') != on_time or native.get('generated_by_source') != dict(source_counts)
            or type(native.get('S')) not in (int, float) or not math.isclose(native['S'], success, rel_tol=1e-10, abs_tol=1e-9)
            or type(native.get('Lcap')) not in (int, float) or not math.isclose(native['Lcap'], lcap, rel_tol=1e-10, abs_tol=1e-9)
            or objective.get('name') != 'COHORT_CLIPPED_COST_TRACE_V1'
            or objective.get('horizon') != 1000 or objective.get('D') != 100
            or objective.get('cohort_count') != len(cohort) or objective.get('finalized_count') != len(cohort)
            or type(objective.get('Lcap')) not in (int, float)
            or not math.isclose(objective['Lcap'], lcap, rel_tol=1e-10, abs_tol=1e-9)):
        raise ValueError('Native object ledger and terminal cohort objective disagree')
    return dict(gzip_crc_verified=True, physical_events=events, generated=len(cohort),
                on_time=on_time, S=success, Lcap=lcap)


def recover_native(run, task, receipt):
    from .plan import validate_task
    validate_task(task)
    run = Path(run).resolve()
    receipt = inside(run, receipt)
    attempt = receipt.parent
    if (receipt.name != 'backend_receipt.json'
            or attempt.parent != run / 'attempts' / task['task_id']):
        raise ValueError('Orphan native receipt belongs to another registered task')
    native = read(receipt)
    if native.get('status') != 'COMPLETE':
        return None
    request = read(attempt / 'request.json')
    number = request.get('attempt')
    if (request.get('task') != task or type(number) is not int or number < 1
            or attempt.name != f'attempt_{number:03d}'
            or Path(request.get('run_root', '')).resolve() != run
            or Path(request.get('attempt_dir', '')).resolve() != attempt):
        raise ValueError('Native completion request/task/attempt identity mismatch')
    specification = read(run / 'run.json')
    manifest = read(run / 'ASSET_MANIFEST.json')
    manifest_hash = hashlib.sha256(canonical(manifest)).hexdigest()
    if specification.get('campaign') != CAMPAIGN or manifest_hash != specification.get('asset_manifest_sha256'):
        raise ValueError('Frozen asset manifest differs during native recovery')
    binding = manifest['assets'][str(task['victim_seed'])]
    loaded = read(attempt / 'BOUND_MODELS.json')
    required = dict(schema='FULL_EDGE_PAAD_BOUND_MODELS_V1', task=task, task_id=task['task_id'],
                    asset_manifest_sha256=manifest_hash, asset_source_run=manifest['full_run_root'],
                    frozen_asset_binding=binding, victim_checkpoint=binding['victim_checkpoint'],
                    attacker_checkpoint=binding['attacker_checkpoint'],
                    victim_checkpoint_sha256=binding['victim_sha256'],
                    attacker_checkpoint_sha256=binding['attacker_sha256'],
                    attacker_training_identity=binding['attacker_metadata']['training_identity'],
                    attacker_updates_at_start=300, attacker_training_cycles_at_start=300000,
                    gpu_uuid=GPU_UUID, process_device='cuda:0',
                    random_seed_applied_after_checkpoint_reload=True)
    if any(loaded.get(key) != value for key, value in required.items()):
        raise ValueError('Native completion does not bind the exact loaded frozen checkpoints')
    checks = dict(victim_schema='TMC_EDGE_DDQN_BOUNDARY_V2', victim_identity='Peer-DDQN-adapt_ORIGINAL_FULL',
                  attacker_schema='TMC_PAAD_CHECKPOINT_V1',
                  attacker_source_commit='ef04e7912abc0937531ba95920a1b78688cd023e',
                  training_scope='ORIGINAL_FULL', frozen_at_start=True, endpoint_episodes=300, H=1000,
                  task_seed=task['victim_seed'], strict_native_loaders=True, exact_checkpoint_hashes_verified=True)
    if loaded.get('model_checks') != checks or not loaded.get('loaded_utc'):
        raise ValueError('Missing strict native checkpoint-loading evidence')
    if (native.get('status') != 'COMPLETE' or native.get('evidence_kind') != 'REAL_ENVIRONMENT'
            or native.get('task_id') != task['task_id'] or native.get('method') != 'PAAD_Report'
            or native.get('phase') != 'evaluate' or native.get('random_seed') != task['random_seed']
            or native.get('victim_seed') != task['victim_seed'] or native.get('resolved') != task['resolved']
            or native.get('victim_checkpoint') != binding['victim_checkpoint']
            or native.get('attacker_checkpoint') != binding['attacker_checkpoint']
            or native.get('attacker_training_identity') != required['attacker_training_identity']
            or native.get('physical_episode_completed') is not True or native.get('completed_periods') != 1000
            or native.get('weights_updated') is not False or native.get('optimizer_updates_in_this_attempt') != 0
            or native.get('costs', {}).get('environment_steps') != 1000
            or native.get('costs', {}).get('optimizer_updates', 0) != 0):
        raise ValueError('Native completion does not certify the registered frozen FULL1000 episode')
    for key in ('native_G', 'max_actual_report_norm'):
        if type(native.get(key)) not in (int, float) or not math.isfinite(native[key]):
            raise ValueError('Native completion metric is missing/nonfinite: ' + key)
    artifacts = validate_artifacts(run, dict(native, task_id=task['task_id']))
    by_name = {path.name: path for path in artifacts}
    if any(path.parent != attempt for path in artifacts):
        raise ValueError('Native completion artifacts must belong to this exact attempt')
    trace = _native_trace_evidence(by_name['periods.jsonl'], native, task, required['attacker_training_identity'])
    ledger = _native_ledger_evidence(by_name['objects.jsonl.gz'], native)
    result = dict(native, task=task, campaign=CAMPAIGN, attempt=number, budget_B=500,
                  completed_utc=datetime.fromtimestamp(receipt.stat().st_mtime, timezone.utc).isoformat(),
                  asset_manifest_sha256=manifest_hash, asset_source_run=manifest['full_run_root'],
                  frozen_asset_binding=binding, victim_checkpoint_sha256=binding['victim_sha256'],
                  attacker_checkpoint_sha256=binding['attacker_sha256'], gpu_uuid=GPU_UUID,
                  process_device='cuda:0', recovered_from_native_receipt=receipt.relative_to(run).as_posix(),
                  recovered_utc=utc(), native_episode_rerun_for_recovery=False,
                  recovery_checks=dict(scope='SAVED_NATIVE_COMPLETION_AND_LOADED_ASSET_BINDING',
                                       loaded_models_verified=True, trace=trace, ledger=ledger,
                                       post_run_parameter_versions_rechecked=False,
                                       model_loads_during_recovery=0, environment_steps_during_recovery=0))

    result.pop('frozen_victim_unchanged', None)
    result.pop('frozen_attacker_unchanged', None)
    for key in ('config_id', 'environment', 'method', 'phase', 'load', 'b',
                'victim_seed', 'episode_index', 'random_seed'):
        result[key] = task[key]
    validate_result(result, task)
    for path in artifacts + [receipt, attempt / 'BOUND_MODELS.json', attempt / 'request.json']:
        with path.open('rb') as stream:
            os.fsync(stream.fileno())
    sync_dir(attempt)
    complete = attempt / 'complete.json'
    atomic(complete, result)
    return publish(run, task, complete)


def recover(run, task):
    run = Path(run).resolve()
    result = committed(run, task)
    parent = run / 'attempts' / task['task_id']
    receipts = sorted(parent.glob('attempt_*/complete.json'))
    native_receipts = [path for path in sorted(parent.glob('attempt_*/backend_receipt.json'))
                       if read(path).get('status') == 'COMPLETE']
    complete_attempts = {path.parent for path in receipts + native_receipts}
    if len(receipts) > 1 or len(native_receipts) > 1 or len(complete_attempts) > 1:
        raise ValueError('Multiple complete physical receipts for one registered task')
    if result is not None:
        return result
    if receipts:
        return publish(run, task, receipts[0])
    if native_receipts:
        return recover_native(run, task, native_receipts[0])
    return None
