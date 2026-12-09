from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import time

REV = 'RTX3090_SERVER_LEO_CHECKPOINT_READBACK_R1'
SOURCE = 'provenance/patches/RTX3090_SERVER_LEO_GPU_FIX3_R1/checkpoint_readback_r1'
STATE = 'engineering/' + REV
RUN_ID = 'R2_FIX1_2026-10-16T08-46-12.504156_00-00'
TASK_ID = 'tmc-leo-train_victim-s0-e000'
EXECUTION_REVISION = 'RTX3090_SERVER_LEO_GPU_FIX3_R1'
ATTEMPT = 'attempts/' + TASK_ID + '/attempt_04'
SEED = 'checkpoints/tmc/leo/seed_0'
STAGING = SEED + '/victim_episode_001.pending'
FINAL = SEED + '/victim_episode_001'
OLD_STATE = 'engineering/' + EXECUTION_REVISION
OLD_REPORT = OLD_STATE + '/LEO_GPU_TRIAL_REPORT.json'
REQUEST = OLD_STATE + '/TRIAL_REQUEST.json'
GRANT = OLD_STATE + '/ATTEMPT_04_GRANT.json'
JOURNAL = STATE + '/RECOVERY_JOURNAL.json'
RECEIPT = STATE + '/RECOVERY_RECEIPT.json'
COMMIT = 'commits/' + TASK_ID + '.json'
MARKER = 'COMPLETE.json'
JSON_LIMIT = 16 * 1024 * 1024
MANIFEST_LIMIT = 128 * 1024 * 1024
FILE_LIMIT = 8 * 1024 * 1024 * 1024
TOTAL_LIMIT = 16 * 1024 * 1024 * 1024
_HEX = re.compile(r'[0-9a-f]{64}\Z')


class RecoveryInvalid(RuntimeError):
    pass


def _need(condition, reason):
    if not condition:
        raise RecoveryInvalid(reason)


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _number(value, *, positive=False):
    return (type(value) in (int, float) and math.isfinite(value)
            and (value > 0 if positive else value >= 0))


def _utc(value):
    _need(isinstance(value, str), 'Missing evidence timestamp')
    parsed = dt.datetime.fromisoformat(value.replace('Z', '+00:00'))
    _need(parsed.tzinfo is not None, 'Evidence timestamp has no timezone')
    return parsed


def _at(base, relative):
    _need(isinstance(relative, str) and relative and '\\' not in relative,
          'Invalid relative evidence path')
    parts = PurePosixPath(relative).parts
    _need(not PurePosixPath(relative).is_absolute()
          and all(part not in ('', '.', '..') for part in parts)
          and '/'.join(parts) == relative, 'Noncanonical evidence path')
    current = Path(base)
    for part in parts:
        current = current / part
        _need(not current.is_symlink(), 'Symlink evidence refused: ' + relative)
    return current


def _regular(path, limit=FILE_LIMIT):
    info = Path(path).lstat()
    _need(stat.S_ISREG(info.st_mode) and info.st_size <= limit,
          'Evidence must be a bounded regular file: ' + str(path))
    return info


def _signature(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _fingerprint(path, *, optional=False, limit=FILE_LIMIT):
    path = Path(path)
    if not path.exists() and not path.is_symlink():
        _need(optional, 'Missing evidence: ' + str(path))
        return None
    before = _regular(path, limit)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        _need(_signature(os.fstat(stream.fileno())) == _signature(before),
              'Evidence identity changed while opening: ' + str(path))
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    _need(_signature(_regular(path, limit)) == _signature(before),
          'Evidence changed during read: ' + str(path))
    return dict(sha256=digest.hexdigest(), bytes=before.st_size)


def _read_bytes(path, limit=JSON_LIMIT):
    before = _regular(path, limit)
    data = Path(path).read_bytes()
    _need(len(data) == before.st_size and _signature(_regular(path, limit)) == _signature(before),
          'Evidence changed during bounded read: ' + str(path))
    return data


def _object(pairs):
    value = {}
    for key, item in pairs:
        _need(key not in value, 'Duplicate JSON evidence key: ' + key)
        value[key] = item
    return value


def _decode(data):
    def invalid(value):
        raise RecoveryInvalid('Nonfinite JSON evidence: ' + value)
    return json.loads(data.decode('utf-8-sig'), object_pairs_hook=_object, parse_constant=invalid)


def _read(path):
    value = _decode(_read_bytes(path))
    _need(isinstance(value, dict), 'Expected JSON object: ' + str(path))
    return value


def _sync(directory):
    descriptor = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_bytes(path, data, *, immutable=False):
    path = Path(path)
    _need(not path.is_symlink(), 'Refusing symlink output')
    if immutable and path.exists():
        _need(_read_bytes(path, max(JSON_LIMIT, len(data))) == data,
              'Existing immutable recovery evidence differs: ' + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.pending-' + str(os.getpid()))
    _need(not temporary.is_symlink(), 'Refusing symlink temporary output')
    with temporary.open('wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    _sync(path.parent)


def _write(path, value, *, immutable=False):
    data = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + '\n').encode('utf-8')
    _write_bytes(path, data, immutable=immutable)


def _outside_trial():
    _need(not os.environ.get('TMC_LEO_TRIAL_DEADLINE_MONOTONIC')
          and not os.environ.get('TMC_LEO_GPU_TRIAL'),
          'Recovery must run outside the finished trial process/environment; no deadline renewal')


def _root(root):
    root = Path(root).expanduser().resolve(strict=True)
    _need(root.is_dir(), 'Release root is not a directory')
    run = _at(root, 'runs/' + RUN_ID)
    _need(run.is_dir(), 'Original formal run is missing')
    return root, run


def _modules():
    from tmc_net import leo_checkpoint as boundary
    from . import leo_gpu_trial as trial
    from .store import Store
    return boundary, trial, Store


def _source(root):
    from .leo_checkpoint_patch import validate_amendment, qualification_paths
    from tmc_net.leo_gpu import require_qualification
    amendment = validate_amendment(root, require_receipt=True)
    _need(isinstance(amendment, dict)
          and amendment.get('revision') in (REV, 'RTX3090_SERVER_LEO_OPTIMIZER_READBACK_R3',
                                            'RTX3090_SERVER_LEO_QPATH_RESUME_R5',
                                            'RTX3090_SERVER_LEO_ROLLING_CHECKPOINTS_R6')
          and amendment.get('engineering_revision') == amendment.get('revision')
          and amendment.get('status') == 'VERIFIED_OFFLINE'
          and amendment.get('source_matches') is True and amendment.get('tests_passed') is True,
          'Qualified checkpoint-readback source amendment required')
    qualification = require_qualification(root)
    _need(isinstance(qualification, dict), 'Current GPU qualification is missing')
    binding = {key: amendment.get(key) for key in
               ('revision', 'manifest_digest', 'effective_manifest_digest')}
    binding['execution_manifest_digest'] = qualification.get('execution_manifest_digest')
    _need(all(isinstance(binding[key], str) and _HEX.fullmatch(binding[key])
              for key in ('manifest_digest', 'effective_manifest_digest', 'execution_manifest_digest')),
          'Source qualification lacks exact digest binding')
    source_amendment = qualification.get('source_amendment')
    _need(isinstance(source_amendment, dict)
          and all(source_amendment.get(key) == binding[key] for key in
                  ('revision', 'manifest_digest', 'effective_manifest_digest')),
          'GPU qualification does not bind the corrected source')
    relative = qualification.get('qualification_path')
    if isinstance(relative, str) and Path(relative).is_absolute():
        relative = Path(relative).relative_to(root).as_posix()
    manifest_path, qualification_path = qualification_paths(root)
    expected = qualification_path.relative_to(root).as_posix()
    _need(relative == expected, 'Unexpected amended GPU qualification path')
    manifest_relative = manifest_path.relative_to(root).as_posix()
    actual_manifest = _fingerprint(_at(root, manifest_relative), limit=JSON_LIMIT)
    _need(actual_manifest['sha256'] == binding['effective_manifest_digest']
          and qualification.get('source_manifest', {}).get('path') == manifest_relative
          and qualification.get('source_manifest', {}).get('sha256') == binding['effective_manifest_digest'],
          'GPU qualification does not bind the active effective source manifest')
    identity = _fingerprint(_at(root, relative), limit=JSON_LIMIT)
    _need(identity['sha256'] == qualification.get('qualification_sha256'),
          'GPU qualification receipt changed during validation')
    return binding, dict(path=relative, **identity)


def _historical_recovery_source(root, journal, active_source):
    revision = active_source.get('revision')
    if revision not in ('RTX3090_SERVER_LEO_QPATH_RESUME_R5', 'RTX3090_SERVER_LEO_ROLLING_CHECKPOINTS_R6'):
        return active_source
    if revision == 'RTX3090_SERVER_LEO_ROLLING_CHECKPOINTS_R6':
        from .leo_retention_patch import validate_amendment
    else:
        from .leo_qpath_patch import validate_amendment
    amendment = validate_amendment(root, require_receipt=True)
    predecessor = amendment.get('predecessor_r3')
    _need(isinstance(predecessor, dict) and set(predecessor) == {
              'revision', 'manifest_digest', 'effective_manifest_digest'}
          and predecessor.get('revision') == 'RTX3090_SERVER_LEO_OPTIMIZER_READBACK_R3'
          and all(amendment.get(k) == active_source.get(k) for k in
                  ('revision', 'manifest_digest', 'effective_manifest_digest')),
          'Current source does not explicitly preserve the original R3 recovery predecessor')
    source = dict(predecessor, execution_manifest_digest=active_source['execution_manifest_digest'])
    _need(journal.get('source_binding') == source,
          'The historical recovery is not the preserved original R3 recovery')
    state = SOURCE + '/optimizer_readback_r3'
    expected_manifest = state + '/EFFECTIVE_SOURCE_MANIFEST.json'
    expected_qualification = state + '/GPU_QUALIFICATION.json'
    _need(amendment.get('predecessor_r3_effective_manifest_path') == expected_manifest
          and amendment.get('predecessor_r3_qualification_path') == expected_qualification,
          'Historical R3 qualification path changed')
    manifest = _fingerprint(_at(root, expected_manifest), limit=JSON_LIMIT)
    qualification = _fingerprint(_at(root, expected_qualification), limit=JSON_LIMIT)
    old_receipt = _read(_at(root, expected_qualification))
    _need(manifest['sha256'] == predecessor['effective_manifest_digest']
          and journal.get('qualification_at_start') == dict(path=expected_qualification, **qualification)
          and old_receipt.get('status') == 'PASS'
          and old_receipt.get('source_manifest', {}).get('sha256') == predecessor['effective_manifest_digest'],
          'Original R3 source/GPU receipt differs from the completed recovery journal')
    return source


def _rows(path, maximum):
    data = _read_bytes(path, JSON_LIMIT)
    rows = []
    for line in data.splitlines():
        if line.strip():
            _need(len(rows) < maximum, 'Too many bounded operation records')
            row = _decode(line)
            _need(isinstance(row, dict), 'Operation record is not an object')
            rows.append(row)
    return rows


def _original_attempt(run, journal):
    if journal is None:
        return _read(_at(run, ATTEMPT + '/attempt.json'))
    return _read(_at(run, STATE + '/backups/' + ATTEMPT + '/attempt.json'))


def _fault_evidence(run, task, report, request, original_attempt):
    _need(report.get('schema') == 'LEO_GPU_TRIAL_REPORT_R1'
          and report.get('run_id') == RUN_ID and report.get('task') == task
          and report.get('attempt') == ATTEMPT and report.get('execution_revision') == EXECUTION_REVISION
          and report.get('status') == 'NEEDS_REVIEW'
          and report.get('boundary_commit_preserved') is False
          and report.get('result') is None and report.get('attempt_created') is True
          and report.get('cleanup_verified') is True and report.get('cleanup_error') is None
          and report.get('within_total_deadline') is True
          and report.get('total_seconds_limit') == 5400
          and _number(report.get('total_wall_seconds_including_cleanup'))
          and report['total_wall_seconds_including_cleanup'] <= 5400
          and 'KeyError' in str(report.get('primary_error', '')),
          'Original trial is not the narrowly supported cleaned-up HDF5 readback failure')
    _need(_utc(report.get('recorded_utc')) >= _utc(request.get('requested_utc')),
          'The failed report predates this exact request')
    _need(original_attempt.get('status') in ('FAILED', 'NEEDS_REVIEW')
          and original_attempt.get('fixture') is False
          and all(original_attempt.get(key) == task[key] for key in ('task_id', 'random_seed', 'initial_id'))
          and 'KeyError' in str(original_attempt.get('error', '')),
          'Original attempt is not the preserved failed fourth attempt')
    failure = _read(_at(run, ATTEMPT + '/last_worker_failure.json'))
    trace = failure.get('traceback', '')
    _need(failure.get('ok') is False and str(failure.get('error', '')).startswith('KeyError:')
          and isinstance(trace, str) and 'leo_checkpoint.py' in trace
          and 'inspect_data' in trace and 'model_weights/' in trace
          and 'KeyError' in trace and not failure.get('needs_review'),
          'Failure traceback does not identify the original HDF5 model-weight lookup')
    consumed = failure.get('consumed_progress', {})
    _need(consumed.get('report_cycles') == 80 and consumed.get('time') == 8,
          'Failed save did not retain the complete 80-cycle endpoint')
    segments = _rows(_at(run, ATTEMPT + '/native_operation_segments.jsonl'), 256)
    _need(segments and all(row.get('schema') == 'LEO_NATIVE_OPERATION_SEGMENT_V1'
          and row.get('op') in ('init', 'reset', 'advance', 'finish', 'save_checkpoint', 'rebind_model_checkpoint')
          and row.get('status') in ('COMPLETE', 'ERROR', 'INTERRUPTED')
          and _number(row.get('wall_seconds')) for row in segments),
          'Invalid native operation evidence')
    advances = [row for row in segments if row['op'] == 'advance']
    finishes = [row for row in segments if row['op'] == 'finish']
    saves = [row for row in segments if row['op'] == 'save_checkpoint']
    _need(len(advances) == 80 and all(row['status'] == 'COMPLETE' for row in advances)
          and [row.get('after', {}).get('cycle') for row in advances] == list(range(1, 81))
          and advances[-1].get('after', {}).get('env_now') == 8,
          'All eighty original advance operations must be complete')
    _need(len(finishes) == 1 and finishes[0]['status'] == 'COMPLETE'
          and finishes[0].get('after', {}).get('cycle') == 80
          and finishes[0].get('after', {}).get('env_now') == 8,
          'Original finish operation did not complete')
    _need(len(saves) == 1 and saves[0]['status'] == 'ERROR'
          and str(saves[0].get('error', '')).startswith('KeyError:')
          and saves[0].get('after', {}).get('cycle') == 80
          and saves[0].get('after', {}).get('env_now') == 8
          and segments.index(finishes[0]) > segments.index(advances[-1])
          and segments.index(saves[0]) > segments.index(finishes[0])
          and all(row['status'] == 'COMPLETE' for row in segments if row is not saves[0]),
          'Unexpected additional or incomplete native operation; retain failure for review')
    _need(type(failure.get('worker_pid')) is int and failure['worker_pid'] > 0
          and all(row.get('pid') == failure['worker_pid'] for row in segments),
          'Operation records do not belong to the failing native worker')
    measured = advances + finishes + saves
    _need(all(_number(row.get(phase, {}).get('cpu_seconds'))
              and type(row.get(phase, {}).get('rss_bytes')) is int
              and row[phase]['rss_bytes'] > 0
              for row in measured for phase in ('resource_before', 'resource_after')),
          'Original advance/finish/failed-save CPU or memory observation is missing')
    evidence = report.get('native_operation_evidence', {})
    _need(evidence.get('cpu_and_memory_observations_complete') is True
          and evidence.get('full_80_advance_and_save_timing') is False
          and evidence.get('segments') == segments,
          'Original report does not preserve the actual failed-save operation evidence')
    cycles = _rows(_at(run, ATTEMPT + '/completed_cycles.jsonl'), 80)
    _need(len(cycles) == 80 and [row.get('cycle') for row in cycles] == list(range(1, 81))
          and cycles[-1].get('time') == 8, 'Exact original completed-cycle evidence is missing')
    return dict(original_save_rpc_status='ERROR', original_finish_status='COMPLETE',
                original_advance_cycles_completed=80, original_physical_time=8,
                original_trial_status='NEEDS_REVIEW', original_boundary_commit_preserved=False,
                original_trial_wall_seconds_including_cleanup=report['total_wall_seconds_including_cleanup'],
                original_cleanup_verified=True, original_cpu_memory_observations_complete=True,
                failed_save_wall_seconds=saves[0]['wall_seconds'],
                original_failed_save_relabelled=False, consumed_progress=consumed)


def _evidence_paths(grant):
    immutable = [OLD_REPORT, REQUEST, GRANT, OLD_STATE + '/cleanup_inspection.json']
    immutable += [ATTEMPT + '/' + name for name in
                  ('leo_result.json', 'last_worker_failure.json', 'cost.json',
                   'native_operation_segments.jsonl', 'native_resource_receipt.json',
                   'native_cleanup.json', 'completed_cycles.jsonl')]
    original_failures = grant.get('original_failure_evidence', {})
    _need(isinstance(original_failures, dict) and original_failures,
          'Original grant failure-evidence binding is empty')
    immutable += list(original_failures)
    immutable.append(grant.get('discard_transaction'))
    _need(all(isinstance(path, str) for path in immutable), 'Invalid original evidence path')
    return sorted(set(immutable))


def _protected(run, grant):
    return {path: _fingerprint(_at(run, path), limit=JSON_LIMIT) for path in _evidence_paths(grant)}


def _checkpoint(run):
    staging, final = _at(run, STAGING), _at(run, FINAL)
    _need(not (staging.exists() and final.exists()), 'Both pending and final checkpoints exist')
    path = final if final.exists() else staging
    _need(path.is_dir(), 'Saved checkpoint is missing')
    return path


def _raw_snapshot(checkpoint):
    identity = _read(checkpoint / 'identity.json')
    agents = identity.get('per_agent', {})
    _need(isinstance(agents, dict) and len(agents) == 140
          and all(isinstance(key, str) and re.fullmatch(r'[A-Za-z0-9_-]{1,64}', key) for key in agents),
          'Saved checkpoint does not name exactly 140 safe satellite identities')
    names = {key + suffix for key in agents for suffix in ('_q.h5', '_target.h5')}
    names.update(('training_state.pkl', 'identity.json', 'boundary_context.json', 'terminal_result.json'))
    observed = {member.name for member in checkpoint.iterdir()}
    _need(observed in (names, names | {MARKER}),
          'Checkpoint contains missing or unexpected raw members')
    result = {name: _fingerprint(checkpoint / name) for name in sorted(names)}
    _need(sum(item['bytes'] for item in result.values()) <= TOTAL_LIMIT,
          'Checkpoint exceeds the bounded recovery data scope')
    return result


def _validate_journal(run, journal, task, source):
    _need(journal.get('schema') == 'LEO_CHECKPOINT_RECOVERY_JOURNAL_R1'
          and journal.get('revision') == REV and journal.get('run_id') == RUN_ID
          and journal.get('task') == task and journal.get('attempt') == ATTEMPT
          and journal.get('source_binding') == source
          and journal.get('staging') == STAGING and journal.get('final') == FINAL
          and journal.get('completion_marker_before') is None
          and journal.get('commit_before') is None,
          'Recovery journal does not bind this exact source/task/attempt')
    for category in ('protected_evidence', 'mutable_before'):
        values = journal.get(category)
        _need(isinstance(values, dict) and values, 'Recovery journal lacks before evidence')
        for relative, expected in values.items():
            backup = _at(run, STATE + '/backups/' + relative)
            _need(_fingerprint(backup, optional=True, limit=JSON_LIMIT) == expected,
                  'Original evidence backup changed: ' + relative)
            if category == 'protected_evidence':
                _need(_fingerprint(_at(run, relative), optional=True, limit=JSON_LIMIT) == expected,
                      'Original failure evidence changed: ' + relative)
    _need(_fingerprint(_at(run, STATE + '/source_gpu_qualification.json'), limit=JSON_LIMIT)
          == {key: journal['qualification_at_start'][key] for key in ('sha256', 'bytes')},
          'Initial source qualification backup changed')


def _audit(root, *, journal=None, inspect_workers=True):
    _outside_trial()
    root, run = _root(root)
    boundary, trial, _ = _modules()
    source, qualification = _source(root)
    task = trial.scientific(trial.exact_task(run))
    _need(task.get('task_id') == TASK_ID and task.get('environment') == 'leo'
          and task.get('phase') == 'train_victim' and task.get('victim_seed') == 0
          and task.get('episode_index') == 0 and task.get('load') == .25,
          'Only original LEO seed0/episode0 is eligible')
    grant = trial.require_grant(run, task)
    trial.validate_attempt(run, task, _at(run, ATTEMPT))
    request = _read(_at(run, REQUEST))
    _need(request.get('schema') == 'LEO_GPU_TRIAL_REQUEST_R1'
          and request.get('run_id') == RUN_ID and request.get('task') == task
          and request.get('attempt') == 'attempt_04' and request.get('execution_revision') == EXECUTION_REVISION
          and _number(request.get('total_seconds')) and request['total_seconds'] == 5400
          and request.get('grant_identity') == _fingerprint(_at(run, GRANT), limit=JSON_LIMIT)
          and request.get('manifest_digest') == grant.get('manifest_digest') == source['execution_manifest_digest']
          and request.get('authorization') == '--trial-one-episode --confirm-server-run'
          and request.get('no_automatic_resume') is True
          and isinstance(request.get('boot_id'), str) and request['boot_id']
          and _number(request.get('started_monotonic'), positive=True)
          and _number(request.get('deadline_monotonic'), positive=True)
          and request['deadline_monotonic'] == request['started_monotonic'] + 5400,
          'Exact original FIX3 request/grant identity changed')
    if journal is not None:
        _validate_journal(run, journal, task, source)
    original_attempt = _original_attempt(run, journal)
    report = _read(_at(run, OLD_REPORT))
    fault = _fault_evidence(run, task, report, request, original_attempt)
    checkpoint = _checkpoint(run)
    if journal is None:
        _need(checkpoint == _at(run, STAGING) and not (checkpoint / MARKER).exists(),
              'Only original markerless pending saves can begin a recovery transaction')
        for relative in (COMMIT, ATTEMPT + '/result.json', ATTEMPT + '/victim_training_receipt.json',
                         ATTEMPT + '/boundary_recovery.json'):
            _need(not _at(run, relative).exists(), 'Preexisting publication requires its original journal: ' + relative)
    raw_before = _raw_snapshot(checkpoint)
    if journal is not None:
        _need(raw_before == journal.get('raw_checkpoint_files'), 'Original saved checkpoint bytes changed')
    protected = _protected(run, grant)
    identity, context, terminal = boundary._metadata(checkpoint, task)
    _need(context.get('attempt_dir') == ATTEMPT
          and identity.get('execution_revision') == EXECUTION_REVISION
          and context.get('execution_revision') == EXECUTION_REVISION
          and terminal.get('execution_revision') == EXECUTION_REVISION
          and terminal == _read(_at(run, ATTEMPT + '/leo_result.json')),
          'Saved endpoint is not the exact original attempt04 terminal')
    _need(all(fault['consumed_progress'].get(key) == identity.get(field)
              for key, field in (('routing_decisions', 'native_routing_decisions'),
                                 ('optimizer_updates', 'optimizer_updates'))),
          'Failure endpoint counters differ from saved training state')
    progress = _read(_at(run, SEED + '/victim_progress.json'))
    boundary.validate_progress(progress, task, run, _at(run, ATTEMPT), _at(run, FINAL))
    inventory = boundary.readback(checkpoint)
    _need(isinstance(inventory, dict) and len(inventory.get('h5_files', [])) == 280
          and inventory.get('model_instances') == 0 and inventory.get('environment_starts') == 0
          and inventory.get('optimizer_steps') == 0,
          'Corrected data-only inspector did not validate all 280 saved models')
    _need(_raw_snapshot(checkpoint) == raw_before and _protected(run, grant) == protected,
          'Saved data or original failure evidence changed during full readback')
    workers = None
    if inspect_workers:
        from .process_safety import inspect_workers as inspect
        workers = inspect(root, run)
    return dict(schema='LEO_CHECKPOINT_RECOVERY_AUDIT_R1', revision=REV,
        status='READABLE_COMPLETE_ENDPOINT_CANDIDATE', read_only=True, run_id=RUN_ID,
        task=task, attempt=ATTEMPT, checkpoint=checkpoint.relative_to(run).as_posix(),
        source_binding=source, qualification_at_start=qualification,
        request_identity=protected[REQUEST], original_report_identity=protected[OLD_REPORT],
        protected_evidence=protected, raw_checkpoint_files=raw_before, readback=inventory,
        original_failure=fault, workers=workers, new_physical_episodes=0, new_optimizer_updates=0,
        scientific_commit_created=False, original_trial_report_unchanged=True,
        mid_episode_simulator_state_serialized=False)


def audit(root):
    root, run = _root(root)
    if _at(run, RECEIPT).exists():
        value = require_recovery_allowed(run, root=root)
        return dict(value, audit_read_only=True, status='ALREADY_RECOVERED')
    journal = _read(_at(run, JOURNAL)) if _at(run, JOURNAL).exists() else None
    return _audit(root, journal=journal)


def _boot():
    try:
        return Path('/proc/sys/kernel/random/boot_id').read_text(encoding='utf-8').strip()
    except OSError:
        return None


def _make_journal(root, run, audited, started):
    mutable = {relative: _fingerprint(_at(run, relative), optional=True, limit=JSON_LIMIT)
               for relative in (ATTEMPT + '/attempt.json', SEED + '/victim_progress.json',
                                'progress.json', ATTEMPT + '/result.json',
                                ATTEMPT + '/victim_training_receipt.json',
                                ATTEMPT + '/boundary_recovery.json', COMMIT)}
    _need(mutable[COMMIT] is None, 'A scientific commit appeared before recovery began')
    for relative, identity in {**audited['protected_evidence'], **mutable}.items():
        if identity is not None:
            original = _at(run, relative)
            data = _read_bytes(original)
            _need(dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data)) == identity,
                  'Before evidence changed before backup: ' + relative)
            _write_bytes(_at(run, STATE + '/backups/' + relative), data, immutable=True)
    qualification = audited['qualification_at_start']
    qbytes = _read_bytes(_at(root, qualification['path']))
    _need(dict(sha256=hashlib.sha256(qbytes).hexdigest(), bytes=len(qbytes))
          == {key: qualification[key] for key in ('sha256', 'bytes')},
          'Source GPU qualification changed before backup')
    _write_bytes(_at(run, STATE + '/source_gpu_qualification.json'), qbytes, immutable=True)
    journal = dict(schema='LEO_CHECKPOINT_RECOVERY_JOURNAL_R1', revision=REV,
        run_id=RUN_ID, task=audited['task'], attempt=ATTEMPT, staging=STAGING, final=FINAL,
        source_binding=audited['source_binding'], qualification_at_start=qualification,
        protected_evidence=audited['protected_evidence'], mutable_before=mutable,
        raw_checkpoint_files=audited['raw_checkpoint_files'], readback_at_start=audited['readback'],
        completion_marker_before=None, commit_before=None, original_failure=audited['original_failure'],
        recovery_started_utc=started['utc'], recovery_started_monotonic=started['monotonic'],
        recovery_boot_id=started['boot_id'], created_utc=_now(),
        scope='Existing saved bytes only; no native execution, attempt allocation, or original trial rewrite')
    _write(_at(run, JOURNAL), journal, immutable=True)
    return journal


def _provenance(run, journal):
    return dict(revision=REV, journal=JOURNAL, journal_identity=_fingerprint(_at(run, JOURNAL), limit=JSON_LIMIT),
        source_binding=journal['source_binding'], original_report=OLD_REPORT,
        original_report_identity=journal['protected_evidence'][OLD_REPORT],
        original_request_identity=journal['protected_evidence'][REQUEST],
        original_trial_status='NEEDS_REVIEW', original_save_rpc_status='ERROR',
        new_physical_episodes=0, new_optimizer_updates=0,
        native_save_completion_marker_created_during_original_trial=False)


def _after_stage(stage):
    pass


def _ensure_marker(root, run, journal, task):
    boundary, _, _ = _modules()
    checkpoint = _checkpoint(run)
    _need(_raw_snapshot(checkpoint) == journal['raw_checkpoint_files'], 'Raw data changed before sealing')
    if not (checkpoint / MARKER).exists():
        _need(checkpoint == _at(run, STAGING), 'Published directory has no completion marker')
        terminal = _read(checkpoint / 'terminal_result.json')
        prior_run = os.environ.get('TMC_RUN_ROOT')
        _need(prior_run is None or Path(prior_run).resolve() == run,
              'Existing TMC_RUN_ROOT belongs to another campaign')


        os.environ['TMC_RUN_ROOT'] = str(run)
        try:
            boundary.seal_checkpoint(checkpoint, task, ATTEMPT, terminal)
        finally:
            if prior_run is None:
                os.environ.pop('TMC_RUN_ROOT', None)
            else:
                os.environ['TMC_RUN_ROOT'] = prior_run
        _after_stage('native_marker_written')
    marker = _read(checkpoint / MARKER)
    provenance = _provenance(run, journal)
    existing = marker.get('recovery_provenance')
    _need(existing is None or existing == provenance, 'Completion marker belongs to another recovery')


    validated = boundary.validate_checkpoint(checkpoint, task, ATTEMPT)
    _need(validated['marker'].get('readback') == journal['readback_at_start']
          and _raw_snapshot(checkpoint) == journal['raw_checkpoint_files'],
          'Sealing changed original saved data or the actual readback inventory')
    if existing is None:
        marker['recovery_provenance'] = provenance
        _write(checkpoint / MARKER, marker)
    _after_stage('sealed')


def _full_tasks(run):
    path = _at(run, 'tasks.jsonl')
    _regular(path, MANIFEST_LIMIT)
    tasks = []
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.strip():
                _need(len(tasks) < 60000, 'Frozen campaign exceeds bounded manifest size')
                task = _decode(line.encode('utf-8'))
                _need(isinstance(task, dict), 'Malformed frozen task')
                tasks.append(task)
    _need(tasks, 'Frozen task manifest is empty')
    return tasks


def _payload_matches(value, payload, task):
    expected = dict(payload, task_id=TASK_ID, status='SUCCESS', fixture=False, task=task)
    return (set(value) == set(expected) | {'committed_utc'}
            and all(value.get(key) == item for key, item in expected.items())
            and isinstance(value.get('committed_utc'), str))


def _attempt_after_commit(run, journal, commit, *, repair_missing=False):
    original = _original_attempt(run, journal)
    current = _read(_at(run, ATTEMPT + '/attempt.json'))
    original_status = original['status']
    if current == original:
        _need(repair_missing, 'Scientific commit still needs its original post-commit bookkeeping')
        value = dict(original)
        histories = list(value.get('metadata_recoveries', []))
        histories.append(dict(recovered_utc=commit['committed_utc'], previous_status=original_status,
                              new_physical_episodes=0, optimizer_updates=0))
        value['metadata_recoveries'] = histories
        if 'wall_seconds' not in value:
            value['interrupted_wall_seconds_status'] = 'NOT_MEASURED_AT_CRASH; see native costs and consumed_progress'
        value.update(previous_status=original_status, status='SUCCESS')
        _write(_at(run, ATTEMPT + '/attempt.json'), value)
        current = value
    preserved_keys = set(original) - {'status', 'previous_status', 'metadata_recoveries'}
    _need(current.get('status') == 'SUCCESS' and current.get('previous_status') == original_status
          and all(current.get(key) == original[key] for key in preserved_keys),
          'Post-commit attempt metadata changed original failure/cost fields')
    histories = current.get('metadata_recoveries')
    old_histories = original.get('metadata_recoveries', [])
    _need(isinstance(histories, list) and len(histories) == len(old_histories) + 1
          and histories[:-1] == old_histories
          and histories[-1].get('previous_status') == original_status
          and histories[-1].get('new_physical_episodes') == 0
          and histories[-1].get('optimizer_updates') == 0,
          'Metadata recovery history is missing or duplicated')


def _validate_result(run, journal, task, payload=None):
    commit = _read(_at(run, COMMIT))
    _need(commit.get('task_id') == TASK_ID and commit.get('status') == 'SUCCESS'
          and commit.get('result') == ATTEMPT + '/result.json', 'Recovered scientific commit mismatch')
    result = _read(_at(run, ATTEMPT + '/result.json'))
    _need(result.get('task_id') == TASK_ID and result.get('status') == 'SUCCESS'
          and result.get('task') == task and result.get('fixture') is False
          and result.get('checkpoint') == FINAL and result.get('physical_episode_completed') is True
          and result.get('execution_revision') == EXECUTION_REVISION
          and result.get('native_episode_started_in_this_attempt') is False
          and result.get('new_physical_episodes') == 0 and result.get('recovery_optimizer_steps') == 0
          and result.get('recovery_provenance') == _provenance(run, journal),
          'Recovered result is not the exact data-only saved boundary')
    if payload is not None:
        _need(_payload_matches(result, payload, task), 'Interrupted result differs from audited recovery payload')
    return commit, result


def _elapsed(journal):
    start = journal.get('recovery_started_monotonic')
    if journal.get('recovery_boot_id') and journal['recovery_boot_id'] == _boot() and _number(start):
        value = time.monotonic() - start
        if _number(value):
            return value, 'Same-boot monotonic elapsed since recovery began, including interruption/downtime; separate from trial'
    return None, 'UNKNOWN across boot/clock change; no original trial duration was reassigned'


def recover(root, *, confirm_server_run=False):
    _need(confirm_server_run is True, 'Recovery requires --confirm-server-run')
    _outside_trial()
    root, run = _root(root)
    prior_run = os.environ.get('TMC_RUN_ROOT')
    _need(prior_run is None or Path(prior_run).resolve() == run,
          'Existing TMC_RUN_ROOT belongs to another campaign')
    started = dict(utc=_now(), monotonic=time.monotonic(), boot_id=_boot())
    from .launch_guard import LaunchGuard
    from .process_safety import assert_idle
    with LaunchGuard(root):
        assert_idle(root, run, archive_stale=False)
        if _at(run, RECEIPT).exists():
            return dict(require_recovery_allowed(run, root=root), status='ALREADY_RECOVERED')
        journal = _read(_at(run, JOURNAL)) if _at(run, JOURNAL).exists() else None
        audited = _audit(root, journal=journal, inspect_workers=False)
        if journal is None:
            journal = _make_journal(root, run, audited, started)
        _validate_journal(run, journal, audited['task'], audited['source_binding'])
        _after_stage('journaled')
        boundary, _, Store = _modules()
        task = audited['task']
        _ensure_marker(root, run, journal, task)
        payload = boundary.finalize_completed_boundary(task, run, _at(run, ATTEMPT))
        _need(isinstance(payload, dict) and payload.get('checkpoint') == FINAL
              and payload.get('physical_episode_completed') is True
              and payload.get('native_episode_started_in_this_attempt') is False
              and payload.get('new_physical_episodes') == 0 and payload.get('recovery_optimizer_steps') == 0,
              'Existing boundary finalizer did not produce a metadata-only result')
        payload = dict(payload, recovery_provenance=_provenance(run, journal),
            recovered_from_markerless_fix3_save=True,
            native_episode_started_in_this_attempt_scope='Metadata recovery invocation; original attempt04 performed the retained native work')
        _after_stage('published')
        _need(_raw_snapshot(_at(run, FINAL)) == journal['raw_checkpoint_files'],
              'Publication changed original raw checkpoint bytes')
        _validate_journal(run, journal, task, audited['source_binding'])
        store = Store(run, _full_tasks(run))
        result_path = _at(run, ATTEMPT + '/result.json')
        if result_path.exists():
            _need(_payload_matches(_read(result_path), payload, task),
                  'Existing result is not owned by this recovery journal')
        if TASK_ID not in store.committed:
            store.commit(task, _at(run, ATTEMPT), payload)
        _after_stage('committed')
        commit, result = _validate_result(run, journal, task, payload)
        _attempt_after_commit(run, journal, commit, repair_missing=True)
        store.snapshot(task, state='STOPPED', message='Original saved attempt04 boundary recovered; explicit normal resume remains a separate action')
        _after_stage('bookkeeping_complete')
        _validate_journal(run, journal, task, audited['source_binding'])
        _need(_raw_snapshot(_at(run, FINAL)) == journal['raw_checkpoint_files'],
              'Raw saved data changed after scientific commit')
        elapsed, scope = _elapsed(journal)
        receipt = dict(schema='LEO_CHECKPOINT_RECOVERY_RECEIPT_R1', revision=REV,
            status='COMPLETE_SAVED_BOUNDARY_RECOVERED', run_id=RUN_ID, task=task, attempt=ATTEMPT,
            source_binding=journal['source_binding'], qualification_at_recovery=audited['qualification_at_start'],
            journal=JOURNAL, journal_identity=_fingerprint(_at(run, JOURNAL), limit=JSON_LIMIT),
            original_report=OLD_REPORT, original_report_identity=journal['protected_evidence'][OLD_REPORT],
            original_request_identity=journal['protected_evidence'][REQUEST],
            original_trial_status='NEEDS_REVIEW', original_save_rpc_status='ERROR',
            original_trial_report_unchanged=True, original_failure_cost_files_unchanged=True,
            original_trial_wall_seconds_including_cleanup=journal['original_failure']['original_trial_wall_seconds_including_cleanup'],
            recovery_wall_seconds=elapsed, recovery_wall_seconds_scope=scope,
            this_invocation_wall_seconds=time.monotonic() - started['monotonic'],
            original_attempt_had_physical_work=True, new_physical_episodes=0, new_optimizer_updates=0,
            model_instances=0, environment_starts=0, checkpoint=FINAL,
            marker_identity=_fingerprint(_at(run, FINAL + '/' + MARKER), limit=JSON_LIMIT),
            commit=COMMIT, commit_identity=_fingerprint(_at(run, COMMIT), limit=JSON_LIMIT),
            result=ATTEMPT + '/result.json', result_identity=_fingerprint(result_path, limit=JSON_LIMIT),
            recovered_native_costs=result['costs'], normal_resume_allowed=True,
            automatic_campaign_resume=False, automatic_retry=False, no_new_attempt=True,
            recorded_utc=_now())
        _write(_at(run, RECEIPT), receipt, immutable=True)
        _after_stage('receipt_written')
        return require_recovery_allowed(run, root=root)


def require_recovery_allowed(run, *, root):
    _outside_trial()
    root, expected_run = _root(root)
    _need(Path(run).resolve() == expected_run, 'Recovery qualification is for another run')
    run = expected_run
    boundary, trial, _ = _modules()
    source, _ = _source(root)
    active_revision = source['revision']
    task = trial.scientific(trial.exact_task(run))
    trial.require_grant(run, task)
    trial.validate_attempt(run, task, _at(run, ATTEMPT))
    journal = _read(_at(run, JOURNAL))
    source = _historical_recovery_source(root, journal, source)
    _validate_journal(run, journal, task, source)
    receipt = _read(_at(run, RECEIPT))
    _need(receipt.get('schema') == 'LEO_CHECKPOINT_RECOVERY_RECEIPT_R1'
          and receipt.get('revision') == REV and receipt.get('status') == 'COMPLETE_SAVED_BOUNDARY_RECOVERED'
          and receipt.get('run_id') == RUN_ID and receipt.get('task') == task
          and receipt.get('attempt') == ATTEMPT and receipt.get('checkpoint') == FINAL
          and receipt.get('source_binding') == source
          and receipt.get('journal') == JOURNAL
          and receipt.get('journal_identity') == _fingerprint(_at(run, JOURNAL), limit=JSON_LIMIT)
          and receipt.get('original_report') == OLD_REPORT
          and receipt.get('original_report_identity') == journal['protected_evidence'][OLD_REPORT]
          and receipt.get('original_request_identity') == journal['protected_evidence'][REQUEST]
          and receipt.get('original_trial_status') == 'NEEDS_REVIEW'
          and receipt.get('original_save_rpc_status') == 'ERROR'
          and receipt.get('original_trial_report_unchanged') is True
          and receipt.get('original_failure_cost_files_unchanged') is True
          and receipt.get('new_physical_episodes') == 0 and receipt.get('new_optimizer_updates') == 0
          and receipt.get('model_instances') == 0 and receipt.get('environment_starts') == 0
          and receipt.get('normal_resume_allowed') is True,
          'Recovery receipt is not a complete source-bound metadata-only qualification')
    _need(not _at(run, STAGING).exists(), 'A conflicting pending checkpoint reappeared')
    checkpoint = _at(run, FINAL)
    if any(not (checkpoint / name).exists() for name in journal['raw_checkpoint_files']):
        _need(active_revision == 'RTX3090_SERVER_LEO_ROLLING_CHECKPOINTS_R6',
              'Missing recovered checkpoint data lacks a qualified retirement amendment')
        from .checkpoint_retention import require_retired_checkpoint


        retired = require_retired_checkpoint(run, FINAL, expected_task=task, expected_attempt=ATTEMPT,
            expected_raw_files=journal['raw_checkpoint_files'], expected_marker=receipt['marker_identity'])
        _need(isinstance(retired, dict) and retired.get('status') == 'HISTORICAL_CHECKPOINT_RETIRED'
              and retired.get('loadable') is False,
              'Retirement proof does not qualify historical audit without model loading')
        marker = _read(checkpoint / MARKER)
        _need(retired.get('marker') == marker, 'Original marker changed during retirement proof validation')
    else:
        _need(_raw_snapshot(checkpoint) == journal['raw_checkpoint_files'], 'Recovered raw checkpoint changed')
        marker = boundary.validate_checkpoint(checkpoint, task, ATTEMPT)['marker']
    _need(marker.get('recovery_provenance') == _provenance(run, journal)
          and marker.get('readback') == journal['readback_at_start'],
          'Recovered checkpoint marker/readback is not bound to this recovery')
    commit, _ = _validate_result(run, journal, task)
    _attempt_after_commit(run, journal, commit)
    for key, relative in (('marker_identity', FINAL + '/' + MARKER),
                          ('commit_identity', COMMIT), ('result_identity', ATTEMPT + '/result.json')):
        _need(receipt.get(key) == _fingerprint(_at(run, relative), limit=JSON_LIMIT),
              'Recovered published evidence changed: ' + relative)
    return receipt
