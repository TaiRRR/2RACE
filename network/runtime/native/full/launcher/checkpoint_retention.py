from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys
import uuid

REVISION = 'RTX3090_SERVER_LEO_ROLLING_CHECKPOINTS_R6'
RELEASE = 'RTX3090_SERVER_TMC_OBS_RIAL_R04_R31_R2'
RUN_ID = 'R2_FIX1_2026-10-16T08-46-12.504156_00-00'
STATE = 'engineering/' + REVISION
KEEP = 3
MAX_JSON = 32 * 1024 * 1024
MAX_TASKS = 128 * 1024 * 1024
LIMITS = {('leo', 'train_victim'): 30, ('edge', 'train_victim'): 120,
          ('leo', 'train_attacker'): 64, ('edge', 'train_attacker'): 64}
META = ('identity.json', 'boundary_context.json', 'terminal_result.json', 'COMPLETE.json')
TX_SCHEMA = 'TMC_CHECKPOINT_RETIREMENT_TRANSACTION_R6_V1'


class RetentionInvalid(RuntimeError):
    needs_review = True


def _fail(message):
    raise RetentionInvalid('CHECKPOINT_RETENTION_NEEDS_REVIEW: ' + message)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _canonical(value):
    if not isinstance(value, str) or any(c in value for c in ('\\', '\0', ':')):
        _fail('Noncanonical relative path')
    parts = PurePosixPath(value).parts
    if (not parts or value != '/'.join(parts) or value.startswith('/')
            or any(p in ('.', '..') for p in parts)
            or any(ord(c) < 32 for c in value)):
        _fail('Unsafe relative path: ' + repr(value))
    return parts


def _inside(base, relative):
    base = Path(base)
    path = base
    for part in _canonical(relative):
        path = path / part
        if path.is_symlink():
            _fail('Symlink is forbidden: ' + str(path))
    path.resolve().relative_to(base.resolve())
    return path


def _run(value):
    value = Path(value).absolute()

    path = Path(value.anchor)
    for part in value.parts[1:]:
        path /= part
        if path.is_symlink():
            _fail('Run ancestors cannot be symlinks')
    value = value.resolve()
    if value.name != RUN_ID or value.parent.name != 'runs' or not value.is_dir():
        _fail('This revision is bound to the original formal campaign')
    campaign = _read(_inside(value, 'run.json'))
    if campaign.get('fixture', False) is not False:
        _fail('Formal production campaign required')
    if campaign.get('run_id', RUN_ID) != RUN_ID:
        _fail('Campaign identity mismatch')
    return value, value.parent.parent


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            _fail('Duplicate JSON key: ' + key)
        result[key] = value
    return result


def _json(raw):
    return json.loads(raw, object_pairs_hook=_unique,
                      parse_constant=lambda value: _fail('Nonfinite JSON: ' + value))


def _read(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_JSON:
        _fail('Bounded regular JSON required: ' + str(path))
    return _json(path.read_text(encoding='utf-8-sig'))


def _fingerprint(path):
    path = Path(path)
    if path.is_symlink():
        _fail('Symlink file is forbidden: ' + str(path))
    before = path.stat()
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        _fail('Single-link regular file required: ' + str(path))
    digest = hashlib.sha256()
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
    fd = os.open(str(path), flags)
    try:
        current = os.fstat(fd)
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
                current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns):
            _fail('File changed before hashing: ' + str(path))
        with os.fdopen(fd, 'rb', closefd=False) as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        after = path.stat()
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
                after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
            _fail('File changed while hashing: ' + str(path))
    finally:
        os.close(fd)
    return dict(bytes=before.st_size, sha256=digest.hexdigest())


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _sync(directory):
    fd = os.open(str(directory), os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write(run, relative, value):
    path = _inside(run, relative)
    path.parent.mkdir(parents=True, exist_ok=True)

    ancestor = path.parent
    while ancestor != run:
        _sync(ancestor)
        _sync(ancestor.parent)
        ancestor = ancestor.parent
    temporary = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    try:
        with temporary.open('x', encoding='utf-8', newline='\n') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
        _sync(path.parent)
    finally:

        if temporary.exists():
            temporary.unlink()


def scientific(task):
    return {k: v for k, v in task.items() if k not in ('device_binding', 'calibration_checkpoint')}


def _series(task):
    key = (task.get('environment'), task.get('phase'), task.get('victim_seed'))
    if (task.get('suite') != 'tmc' or key[:2] not in LIMITS
            or type(key[2]) is not int or key[2] not in range(5)):
        _fail('Unregistered TMC training series')
    return key


def _selected(series):
    if series is None:
        return {(env, phase, seed) for env, phase in LIMITS for seed in range(5)}
    key = tuple(series)
    if len(key) != 3 or key[:2] not in LIMITS or type(key[2]) is not int or key[2] not in range(5):
        _fail('Expected (environment, training phase, seed 0..4)')
    return {key}


def _source_identity(root):
    from launcher.leo_retention_patch import validate_amendment
    from launcher.leo_gpu_chain import validate_sources
    amendment = validate_amendment(root, require_receipt=True)
    if (not amendment or amendment.get('revision') != REVISION
            or amendment.get('status') != 'VERIFIED_OFFLINE'
            or amendment.get('tests_passed') is not True):
        _fail('Verified R6 source qualification required')
    full = validate_sources(root, require_receipt=True)
    stable = {k: amendment[k] for k in ('revision', 'manifest_digest', 'effective_manifest_digest')}
    attached = full.get('checkpoint_amendment') or {}
    if any(attached.get(k) != v for k, v in stable.items()):
        _fail('Full source chain does not bind active R6')
    return dict(stable, fix3_manifest_digest=full['manifest_digest'])


@contextmanager
def _guard(root):
    if sys.platform != 'linux':
        _fail('Linux kernel start.guard is required')
    import fcntl
    path = _inside(root, 'runs/start.guard')

    fd = os.open(str(path), os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            _fail('Another launch/maintenance operation holds start.guard')
        if os.fstat(fd).st_ino != path.stat().st_ino:
            _fail('start.guard inode changed')
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _ownership(root, run, online):
    from launcher.process_safety import assert_idle, inspect_workers, read_process
    if not online:
        return assert_idle(root, run, archive_stale=False)
    report = inspect_workers(root, run)
    current = read_process(os.getpid())
    allowed_paths = {str(root / 'runs/worker.lock'), str(run / 'owner.json')}
    own_rows = [r for r in report['records'] if r.get('record_path') in allowed_paths]
    if len(own_rows) != 2:
        _fail('Online maintenance requires current owner and worker.lock')
    for row in own_rows:
        identity = row.get('identity') or {}
        if (row.get('status') != 'ACTIVE' or identity.get('pid') != os.getpid()
                or str(identity.get('start_ticks')) != str(current['start_ticks'])
                or identity.get('cmdline') != current['cmdline'] or identity.get('pending_exec')
                or identity.get('run_id') != run.name
                or identity.get('release_id') != RELEASE
                or Path(identity.get('run_root', '')).resolve() != run
                or 'launcher.coordinator' not in current['cmdline']):
            _fail('Online maintenance is not the exact current coordinator')
    for blocker in report['blockers']:
        if not isinstance(blocker, dict) or blocker.get('record_path') not in allowed_paths:
            _fail('Backend/native child is active or unverified: ' + str(blocker))
    return report


def _relative_pointer(run, value):
    if not isinstance(value, str) or not value:
        _fail('Checkpoint pointer must be a nonempty string')
    if Path(value).is_absolute():
        try:
            value = Path(value).relative_to(run).as_posix()
        except ValueError:
            _fail('Checkpoint pointer escapes this campaign')
    _inside(run, value)
    return value


def _pointers(run, value, label, pins):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ('checkpoint', 'victim_checkpoint', 'attacker_checkpoint', 'reliable_boundary') and isinstance(item, str):
                relative = _relative_pointer(run, item)
                pins.setdefault(relative, []).append(label + ':' + key)
            elif isinstance(item, (dict, list)):
                _pointers(run, item, label + ':' + key, pins)
    elif isinstance(value, list):
        for item in value:
            _pointers(run, item, label, pins)


def _tasks(run, selected):
    path = _inside(run, 'tasks.jsonl')
    if not path.is_file() or path.stat().st_size > MAX_TASKS:
        _fail('Bounded frozen task manifest required')
    tasks = {}; pins = {}
    with path.open(encoding='utf-8') as stream:
        for number, line in enumerate(stream):
            if number >= 200000 or len(line) > 1024 * 1024:
                _fail('Frozen task manifest exceeds bounded read')
            if not line.strip():
                continue
            task = _json(line)

            for key in ('checkpoint', 'victim_checkpoint', 'attacker_checkpoint'):
                value = task.get(key)
                if isinstance(value, str) and (value.startswith(('checkpoints/tmc/', 'attempts/'))
                                               or value.startswith(str(run) + '/')):
                    _pointers(run, {key: value}, 'frozen:' + task.get('task_id', '?'), pins)
            if (task.get('suite') != 'tmc' or (task.get('environment'), task.get('phase')) not in LIMITS):
                continue
            series = _series(task)
            if series not in selected:
                continue
            index = task.get('episode_index')
            expected_id = 'tmc-%s-%s-s%d-e%03d' % (*series, index) if type(index) is int else None
            if (type(index) is not int or index not in range(LIMITS[series[:2]])
                    or task.get('task_id') != expected_id or task.get('profile') != 'compact_train'
                    or task.get('config_id') != expected_id.rsplit('-e', 1)[0]
                    or expected_id in tasks):
                _fail('Frozen training task identity is invalid or duplicated')
            tasks[expected_id] = task
    for key in selected:
        actual = {t['episode_index'] for t in tasks.values() if _series(t) == key}
        if actual != set(range(LIMITS[key[:2]])):
            _fail('Frozen training series is incomplete: ' + str(key))
    return tasks, pins


def _record(run, task):
    tid = task['task_id']; commit_relative = 'commits/' + tid + '.json'
    path = _inside(run, commit_relative)
    if not path.exists():
        return None
    commit = _read(path)
    attempt_parts = _canonical(commit.get('result'))
    if (len(attempt_parts) != 4 or attempt_parts[:2] != ('attempts', tid)
            or re.fullmatch(r'attempt_0[1-4]', attempt_parts[2]) is None
            or attempt_parts[3] != 'result.json'
            or commit.get('task_id') != tid or commit.get('status') != 'SUCCESS'):
        _fail('Malformed durable commit: ' + tid)
    attempt = '/'.join(attempt_parts[:3])
    if attempt_parts[2] in ('attempt_03', 'attempt_04'):
        from launcher.leo_fix2 import validate_attempt_name
        validate_attempt_name(run, task, _inside(run, attempt))
    result = _read(_inside(run, commit['result']))
    record = _read(_inside(run, attempt + '/attempt.json'))
    if (result.get('status') != 'SUCCESS' or result.get('task_id') != tid
            or result.get('fixture', False) is not False
            or result.get('physical_episode_completed') is not True
            or scientific(result.get('task', {})) != scientific(task)
            or result.get('completed_episodes') != task['episode_index'] + 1
            or result.get('phase') != task['phase']
            or record.get('status') != 'SUCCESS' or record.get('fixture', False) is not False
            or any(record.get(k) != task[k] for k in ('task_id', 'random_seed', 'initial_id'))):
        _fail('Committed training boundary identity/completion mismatch: ' + tid)
    leo = task['environment'] == 'leo' and task['phase'] == 'train_victim'
    checkpoint = ('checkpoints/tmc/leo/seed_%d/victim_episode_%03d' %
                  (task['victim_seed'], task['episode_index'] + 1)) if leo else (
        attempt + ('/victim_boundary.pt' if task['phase'] == 'train_victim' else '/attacker_boundary.pt'))
    receipt_name = 'victim_training_receipt.json' if leo else 'backend_receipt.json'
    receipt_relative = attempt + '/' + receipt_name
    receipt = _read(_inside(run, receipt_relative))
    if (result.get('checkpoint') != checkpoint or receipt.get('checkpoint') != checkpoint
            or receipt.get('status') != 'COMPLETE' or receipt.get('task_id') != tid
            or receipt.get('phase') != task['phase']
            or receipt.get('physical_episode_completed') is not True
            or receipt.get('completed_episodes') != task['episode_index'] + 1
            or (not leo and receipt.get('reload_exact') is not True)):
        _fail('Native saved/reloaded boundary receipt mismatch: ' + tid)
    evidence_paths = [commit_relative, commit['result'], attempt + '/attempt.json', receipt_relative]
    for name in ('cost.json', 'leo_result.json', 'native_cleanup.json'):
        relative = attempt + '/' + name
        if _inside(run, relative).exists():
            evidence_paths.append(relative)
    evidence = {relative: _fingerprint(_inside(run, relative)) for relative in evidence_paths}
    return dict(task=scientific(task), task_id=tid, series=list(_series(task)),
                episode_index=task['episode_index'], checkpoint=checkpoint, attempt=attempt,
                kind='leo_victim' if leo else 'torch_boundary', evidence=evidence)


def _transaction_relative(tid):
    if re.fullmatch(r'tmc-(leo|edge)-train_(victim|attacker)-s[0-4]-e[0-9]{3}', tid) is None:
        _fail('Invalid retirement task name')
    return STATE + '/transactions/' + tid + '.json'


def _members(run, record, *, fingerprints=False):
    checkpoint = _inside(run, record['checkpoint'])
    if record['kind'] == 'torch_boundary':
        if not checkpoint.is_file() or checkpoint.is_symlink():
            _fail('Committed .pt payload is missing: ' + str(checkpoint))
        binaries = [record['checkpoint']]; metadata = {}
    else:
        identity = _read(checkpoint / 'identity.json')
        agents = identity.get('per_agent')
        if (not isinstance(agents, dict) or len(agents) != 140
                or any(re.fullmatch(r'[A-Za-z0-9_-]{1,64}', name) is None for name in agents)):
            _fail('Exact 140-agent LEO checkpoint inventory required')
        names = sorted(name + '_' + role + '.h5' for name in agents for role in ('q', 'target'))
        names.append('training_state.pkl')
        expected = set(names) | set(META)
        members = list(checkpoint.iterdir())
        if (len(members) != 285 or {p.name for p in members} != expected
                or any(p.is_symlink() or not p.is_file() for p in members)):
            _fail('Unexpected or incomplete LEO checkpoint members: ' + record['checkpoint'])
        marker = _read(checkpoint / 'COMPLETE.json')
        context = _read(checkpoint / 'boundary_context.json')
        terminal = _read(checkpoint / 'terminal_result.json')
        if (marker.get('schema') != 'LEO_COMPLETE_CHECKPOINT_FIX1_V1'
                or marker.get('task') != record['task'] or context.get('task') != record['task']
                or marker.get('attempt_dir') != record['attempt'] or context.get('attempt_dir') != record['attempt']
                or terminal.get('status') != 'COMPLETE' or terminal.get('engineering_errors')
                or marker.get('files') != {p.name: p.stat().st_size for p in members if p.name != 'COMPLETE.json'}):
            _fail('LEO saved boundary marker/context mismatch')
        binaries = [record['checkpoint'] + '/' + name for name in names]
        metadata = {record['checkpoint'] + '/' + name: _fingerprint(checkpoint / name) for name in META}
    identities = {relative: (_fingerprint(_inside(run, relative)) if fingerprints else
                            dict(bytes=_inside(run, relative).stat().st_size)) for relative in binaries}
    return identities, metadata


def _check_evidence(run, expected):
    for relative, identity in expected.items():
        if _fingerprint(_inside(run, relative)) != identity:
            _fail('Retained original evidence changed: ' + relative)


def _proof(run, tx, source, *, check_survivors=False):
    if (tx.get('schema') != TX_SCHEMA or tx.get('revision') != REVISION
            or tx.get('source_binding') != source or tx.get('run_id') != run.name
            or tx.get('status') not in ('PREPARED', 'DELETING', 'COMPLETED')
            or not isinstance(tx.get('plan'), dict) or tx.get('plan_digest') != _digest(tx['plan'])):
        _fail('Retirement journal source/schema/plan mismatch')
    plan = tx['plan']; record = plan['record']
    if tx.get('task_id') != record.get('task_id') or tx.get('source_binding') != plan.get('source_binding'):
        _fail('Retirement journal task/source identity mismatch')
    _check_evidence(run, record['evidence'])
    _check_evidence(run, plan['metadata_files'])

    if record['kind'] == 'leo_victim':
        cp = _inside(run, record['checkpoint'])
        identity = _read(cp / 'identity.json'); agents = identity.get('per_agent')
        if (not isinstance(agents, dict) or len(agents) != 140
                or any(re.fullmatch(r'[A-Za-z0-9_-]{1,64}', name) is None for name in agents)):
            _fail('Retired LEO agent inventory invalid')
        expected_names = {name + '_' + role + '.h5' for name in agents for role in ('q', 'target')} | {'training_state.pkl'}
        expected_paths = {record['checkpoint'] + '/' + name for name in expected_names}
        marker = _read(cp / 'COMPLETE.json')
        if (set(plan['metadata_files']) != {record['checkpoint'] + '/' + name for name in META}
                or marker.get('task') != record['task'] or marker.get('attempt_dir') != record['attempt']
                or set(marker.get('files', {})) != expected_names | set(META[:-1])):
            _fail('Retired metadata/marker whitelist mismatch')
        if any(p.name not in expected_names | set(META) or p.is_symlink() or not p.is_file() for p in cp.iterdir()):
            _fail('Unexpected member in historical checkpoint shell')
    elif record['kind'] == 'torch_boundary':
        filename = 'victim_boundary.pt' if record['task']['phase'] == 'train_victim' else 'attacker_boundary.pt'
        if record['checkpoint'] != record['attempt'] + '/' + filename or plan['metadata_files']:
            _fail('Retired .pt whitelist mismatch')
        expected_paths = {record['checkpoint']}; marker = None
    else:
        _fail('Unknown retirement kind')
    files = plan.get('binary_files', {})
    if (set(files) != expected_paths or set(tx.get('files', {})) != expected_paths
            or plan.get('validation', {}).get('status') != 'SAVED_DATA_VALIDATED'
            or plan.get('keep') != KEEP or len(plan.get('survivors', [])) < KEEP):
        _fail('Retirement prevalidated deletion inventory invalid')
    missing = []; remaining = []
    for relative, identity in files.items():
        file_state = tx['files'][relative]
        if file_state not in ('PLANNED', 'DELETING', 'DELETED'):
            _fail('Invalid file retirement state')
        path = _inside(run, relative)
        if path.exists():
            if file_state == 'DELETED' or _fingerprint(path) != identity:
                _fail('Historical binary changed/reappeared: ' + relative)
            remaining.append(relative)
        else:
            if file_state not in ('DELETING', 'DELETED'):
                _fail('Missing binary has no durable deletion intent: ' + relative)
            missing.append(relative)
    if tx['status'] == 'COMPLETED' and (remaining or any(v != 'DELETED' for v in tx['files'].values())):
        _fail('Completed retirement still has payloads or unfinished intents')
    if check_survivors:
        for survivor in plan['survivors']:
            _check_evidence(run, survivor['evidence'])
            _members(run, survivor)
    return dict(marker=marker, missing=missing, remaining=remaining,
                retirement_complete=tx['status'] == 'COMPLETED')


def _build_plan(run, selected, source):
    tasks, pins = _tasks(run, selected)
    for env, seed in {(key[0], key[2]) for key in selected}:
        prefix = 'checkpoints/tmc/%s/seed_%d/' % (env, seed)
        for name in ('victim_progress.json', 'attacker_progress.json', 'victim.json', 'attacker.json', 'FROZEN_RELEASE.json'):
            path = _inside(run, prefix + name)
            if path.exists():
                _pointers(run, _read(path), prefix + name, pins)
    groups = []; candidates = []; retired = []
    for key in sorted(selected):
        records = []
        for task in sorted((t for t in tasks.values() if _series(t) == key), key=lambda t: t['episode_index']):
            record = _record(run, task)
            if record is not None:
                records.append(record)

        if records and [r['episode_index'] for r in records] != list(range(len(records))):
            _fail('Successful training chain has a missing commit: ' + str(key))
        if records:
            prefix = 'checkpoints/tmc/%s/seed_%d/' % (key[0], key[2])
            progress_path = _inside(run, prefix + ('victim_progress.json' if key[1] == 'train_victim' else 'attacker_progress.json'))
            progress = _read(progress_path)
            if not progress.get('checkpoint'):
                _fail('Committed series lacks its live predecessor pointer')
        recent = records[-KEEP:]
        survivors = [r for r in records if r in recent or r['checkpoint'] in pins]
        kept = []
        for record in records:
            tx_path = _inside(run, _transaction_relative(record['task_id']))
            tx = _read(tx_path) if tx_path.exists() else None
            if record in survivors:
                if tx is not None:
                    _fail('A retirement candidate became a live/latest/frozen dependency')
                inventory, _ = _members(run, record)
                kept.append(dict(task_id=record['task_id'], checkpoint=record['checkpoint'],
                                 episode_index=record['episode_index'], bytes=sum(x['bytes'] for x in inventory.values()),
                                 reasons=(['LATEST_THREE_SUCCESSFUL_COMMITS'] if record in recent else []) + pins.get(record['checkpoint'], [])))
            elif tx is not None:
                proof = _proof(run, tx, source)
                if tx['plan']['record'] != record:
                    _fail('Current committed identity differs from retirement journal')
                if proof['retirement_complete']:
                    retired.append(dict(task_id=record['task_id'], checkpoint=record['checkpoint'],
                                        bytes=sum(x['bytes'] for x in tx['plan']['binary_files'].values())))
                else:
                    candidates.append(dict(record=record, survivors=survivors, resume=True,
                                           bytes=sum(tx['plan']['binary_files'][p]['bytes'] for p in proof['remaining'])))
            else:
                inventory, _ = _members(run, record)
                candidates.append(dict(record=record, survivors=survivors, resume=False,
                                       bytes=sum(x['bytes'] for x in inventory.values())))
        groups.append(dict(environment=key[0], phase=key[1], seed=key[2],
                           successful_commits=len(records), kept=kept))
    return dict(schema='TMC_CHECKPOINT_RETENTION_PLAN_R6_V1', revision=REVISION,
                status='READ_ONLY_PLAN', run_id=run.name, keep=KEEP,
                source_binding=source, series=groups, candidates=candidates,
                already_retired=retired, candidate_count=len(candidates),
                candidate_bytes=sum(x['bytes'] for x in candidates),
                native_episodes=0, optimizer_updates=0)


def plan_retention(run, *, series=None):
    run, root = _run(run)
    source = _source_identity(root)
    result = _build_plan(run, _selected(series), source)
    if _source_identity(root) != source:
        _fail('Source qualification changed during planning')
    return result


def _inspect_saved_payload(root, run, record):
    path = _inside(run, record['checkpoint']); task = record['task']
    if record['kind'] == 'leo_victim':
        from tmc_net.leo_checkpoint import validate_checkpoint
        data = validate_checkpoint(path, task, record['attempt'])
        return dict(status='SAVED_DATA_VALIDATED', kind='LEO_FULL_READBACK',
                    marker_readback_digest=_digest(data['marker']['readback']))


    import torch
    data = torch.load(path, map_location='cpu', weights_only=True)
    context = data.get('training_context') or {}
    if context.get('environment') != task['environment'] or context.get('victim_seed') != task['victim_seed']:
        _fail('Saved Torch boundary series context mismatch')
    if task['phase'] == 'train_victim':
        required = {'config', 'training_context', 'specifications', 'online', 'target', 'optimizers',
                    'replay', 'replay_capacity', 'updates', 'joint_steps', 'optimizer_step_reservations',
                    'rng', 'torch_rng', 'python_global_rng', 'numpy_rng', 'batch_size', 'frozen'}
        if (data.get('schema') != 'TMC_EDGE_DDQN_BOUNDARY_V2' or data.get('identity') != 'Peer-DDQN-adapt_COMPACT'
                or data.get('next_episode_boundary') != task['episode_index'] + 1
                or data.get('uncommitted_episode') is not False or not required.issubset(data)):
            _fail('Saved Edge complete model/optimizer/replay/RNG boundary mismatch')
    else:
        required = {'config', 'model', 'optimizer', 'rng', 'training_cycles', 'updates',
                    'pending', 'rollouts', 'update_receipts', 'reward_settlement', 'torch_global_rng'}
        expected = RELEASE + '__' + task['environment'] + '__PAAD__victim' + str(task['victim_seed'])
        if (data.get('schema') != 'TMC_PAAD_CHECKPOINT_V1' or not required.issubset(data)
                or data.get('config', {}).get('training_revision') != expected
                or data.get('updates') != task['episode_index'] + 1 or data.get('pending') is not None
                or data.get('rollouts') or data.get('training_cycles') != (task['episode_index'] + 1) * context.get('H', -1)):
            _fail('Saved PAAD complete policy/optimizer/RNG boundary mismatch')
    count = 0
    def finite(value):
        nonlocal count
        count += 1
        if count > 20000000:
            _fail('Saved tensor boundary exceeds finite validation budget')
        if torch.is_tensor(value):
            if (value.is_floating_point() or value.is_complex()) and not bool(torch.isfinite(value).all()):
                _fail('Nonfinite saved tensor')
        elif isinstance(value, float):
            import math
            if not math.isfinite(value):
                _fail('Nonfinite saved scalar')
        elif isinstance(value, dict):
            for item in value.values():
                finite(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                finite(item)
    finite(data)
    return dict(status='SAVED_DATA_VALIDATED', kind='TORCH_CPU_WEIGHTS_ONLY_DATA',
                serialized_schema=data['schema'], no_model_constructed=True)


def _validate_payload(root, run, record):
    environment = 'leo_gpu' if record['kind'] == 'leo_victim' else 'edge'
    binary_dir = _inside(root, '.venvs/' + environment + '/bin')
    python = binary_dir / 'python'


    if not python.is_file() or not os.access(python, os.X_OK):
        _fail('Installed %s data-inspection interpreter is missing' % environment)
    code = ("import json,sys; from pathlib import Path; "
            "root=Path(sys.argv[1]);sys.path[:0]=[str(root),str(root/'src')]; "
            "from launcher.checkpoint_retention import _inspect_saved_payload; "
            "x=json.load(sys.stdin);print(json.dumps(_inspect_saved_payload(root,Path(sys.argv[2]),x),allow_nan=False))")
    env = dict(os.environ, PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
               CUDA_VISIBLE_DEVICES='-1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', PYTHONPATH=str(root) + os.pathsep + str(root / 'src'))

    for key in ('TMC_FIX2_DEADLINE_EPOCH', 'TMC_LEO_TRIAL_DEADLINE_EPOCH',
                'TMC_LEO_TRIAL_DEADLINE_MONOTONIC'):
        env.pop(key, None)
    process = subprocess.run([str(python), '-I', '-B', '-c', code, str(root), str(run)],
                             input=json.dumps(record), capture_output=True, text=True,
                             timeout=1200, env=env)
    if process.returncode:
        _fail('Saved data readback rejected %s: %s' % (record['checkpoint'], process.stderr[-4000:]))
    result = _json(process.stdout)
    if result.get('status') != 'SAVED_DATA_VALIDATED':
        _fail('Data inspector did not validate saved checkpoint')
    return result


def _after_stage(stage, value):
    pass


def _retire(run, root, candidate, source, validated):
    record = candidate['record']; relative = _transaction_relative(record['task_id'])
    path = _inside(run, relative)
    if path.exists():
        tx = _read(path)
        _proof(run, tx, source, check_survivors=True)
        if tx['status'] == 'COMPLETED':
            return dict(task_id=record['task_id'], checkpoint=record['checkpoint'], bytes=0, status='ALREADY_RETIRED')
    else:
        before, metadata = _members(run, record, fingerprints=True)
        validation = _validate_payload(root, run, record)
        after, metadata_after = _members(run, record, fingerprints=True)
        if before != after or metadata != metadata_after:
            _fail('Checkpoint changed during saved-data audit')
        _check_evidence(run, record['evidence'])
        survivors = candidate['survivors']
        for survivor in survivors:
            if survivor['task_id'] not in validated:
                _members(run, survivor)
                _validate_payload(root, run, survivor)
                validated.add(survivor['task_id'])
        raw = ({Path(p).name: identity for p, identity in dict(before, **metadata).items()
                if Path(p).name != 'COMPLETE.json'} if record['kind'] == 'leo_victim' else {})
        plan = dict(record=record, source_binding=source, keep=KEEP, binary_files=before,
                    metadata_files=metadata, raw_files=raw,
                    marker_identity=metadata.get(record['checkpoint'] + '/COMPLETE.json'),
                    validation=validation, survivors=survivors,
                    validated_before_first_deletion_utc=_now())
        tx = dict(schema=TX_SCHEMA, revision=REVISION, run_id=run.name,
                  task_id=record['task_id'], source_binding=source, status='PREPARED',
                  plan=plan, plan_digest=_digest(plan),
                  files={p: 'PLANNED' for p in before}, native_episodes=0, optimizer_updates=0)
        _write(run, relative, tx)
        _after_stage('PREPARED', tx)
    _proof(run, tx, source, check_survivors=True)


    for survivor in candidate['survivors']:
        if survivor['task_id'] not in validated:
            _members(run, survivor)
            _validate_payload(root, run, survivor)
            validated.add(survivor['task_id'])
    if _source_identity(root) != source:
        _fail('Source changed before deletion')
    deleted_bytes = 0


    tx['status'] = 'DELETING'
    for member in tx['files']:
        if tx['files'][member] == 'PLANNED':
            tx['files'][member] = 'DELETING'
    _write(run, relative, tx)
    changed = 0
    for member, identity in tx['plan']['binary_files'].items():
        target = _inside(run, member)
        state = tx['files'][member]
        if state == 'DELETED':
            continue
        if target.exists() and _fingerprint(target) != identity:
            _fail('Candidate binary changed before deletion: ' + member)
        if not target.exists() and state != 'DELETING':
            _fail('No durable delete intent for missing binary')
        _after_stage('DELETE_INTENT', dict(task_id=record['task_id'], path=member))
        if target.exists():
            target.unlink(); _sync(target.parent)
            deleted_bytes += identity['bytes']
        _after_stage('UNLINKED', dict(task_id=record['task_id'], path=member))
        tx['files'][member] = 'DELETED'
        changed += 1
        if changed % 16 == 0:
            _write(run, relative, tx)
    _write(run, relative, tx)
    _proof(run, tx, source, check_survivors=True)
    if _source_identity(root) != source:
        _fail('Source changed before completed retirement publication')
    _after_stage('BEFORE_COMPLETE', tx)
    tx.update(status='COMPLETED', completed_utc=_now(),
              retired_bytes=sum(x['bytes'] for x in tx['plan']['binary_files'].values()))
    _write(run, relative, tx)
    _proof(run, tx, source)
    return dict(task_id=record['task_id'], checkpoint=record['checkpoint'],
                bytes=deleted_bytes, total_retired_bytes=tx['retired_bytes'], status='RETIRED')


def apply_retention(run, *, series=None, online=False, task=None):
    run, root = _run(run)
    if online:
        if task is None:
            _fail('Online maintenance requires the just-committed frozen task')
        requested = _series(task)
        if series is not None and tuple(series) != requested:
            _fail('Online series differs from committed task')
        series = requested
    with _guard(root):
        source = _source_identity(root)
        _ownership(root, run, online)
        plan = _build_plan(run, _selected(series), source)
        if online:
            frozen, _ = _tasks(run, {tuple(series)})
            if task['task_id'] not in frozen or scientific(task) != scientific(frozen[task['task_id']]):
                _fail('Online callback task differs from frozen manifest')
            record = _record(run, frozen[task['task_id']])
            if record is None:
                _fail('Online callback ran before durable successful commit')
        results = []; validated = set()
        for index, candidate in enumerate(plan['candidates'], 1):


            _ownership(root, run, online)
            if not online:
                row = candidate['record']
                print('清理 %d/%d：%s/%s/seed%d/第%d回合，正在核验已保存数据。' %
                      (index, len(plan['candidates']), *row['series'], row['episode_index'] + 1),
                      file=sys.stderr, flush=True)
            retired = _retire(run, root, candidate, source, validated)
            results.append(retired)
            if not online:
                print('清理 %d/%d 已完成：实际删除 %d 字节。' %
                      (index, len(plan['candidates']), retired['bytes']), file=sys.stderr, flush=True)
        result = dict(schema='TMC_CHECKPOINT_RETENTION_RESULT_R6_V1', revision=REVISION,
                      status='RETENTION_COMPLETE', run_id=run.name, keep=KEEP, online=online,
                      source_binding=source, retired=results,
                      retired_count=sum(x['status'] == 'RETIRED' for x in results),
                      deleted_bytes=sum(x['bytes'] for x in results),
                      already_retired_count=len(plan['already_retired']), series=plan['series'],
                      native_episodes=0, optimizer_updates=0, completed_utc=_now())

        if results:
            _write(run, STATE + '/operations/' + uuid.uuid4().hex + '.json', result)
        return result


def require_retired_checkpoint(run, relative, *, expected_task, expected_attempt,
                               expected_raw_files=None, expected_marker=None):
    run, root = _run(run); relative = _relative_pointer(run, relative)
    source = _source_identity(root)
    task = scientific(expected_task)
    requested_attempt = _relative_pointer(run, str(expected_attempt))
    tasks, _ = _tasks(run, {_series(task)})
    if tasks.get(task.get('task_id')) is None or scientific(tasks[task['task_id']]) != task:
        _fail('Historical retirement task is not frozen')
    tx = _read(_inside(run, _transaction_relative(task['task_id'])))
    plan = tx.get('plan', {}); record = plan.get('record', {})
    if (record.get('task') != task or record.get('checkpoint') != relative
            or record.get('attempt') != requested_attempt or record.get('kind') != 'leo_victim'
            or _record(run, tasks[task['task_id']]) != record
            or (expected_raw_files is not None and plan.get('raw_files') != expected_raw_files)
            or (expected_marker is not None and plan.get('marker_identity') != expected_marker)):
        _fail('Historical retirement does not bind the original recovery evidence')
    proof = _proof(run, tx, source)
    if not proof['missing']:
        _fail('Historical retirement proof is only for actually missing retired payloads')
    if _source_identity(root) != source:
        _fail('Source changed during historical retirement audit')
    return dict(status='HISTORICAL_CHECKPOINT_RETIRED', loadable=False,
                retirement_complete=proof['retirement_complete'], marker=proof['marker'],
                checkpoint=relative, task_id=task['task_id'], attempt=requested_attempt,
                original_raw_files=plan['raw_files'], marker_identity=plan['marker_identity'],
                journal=_transaction_relative(task['task_id']), plan_digest=tx['plan_digest'],
                missing_binary_count=len(proof['missing']), remaining_binary_count=len(proof['remaining']),
                source_binding=source)


def main(argv=None):
    parser = argparse.ArgumentParser(description='仅清理原正式训练链的旧成功 checkpoint；每链保留最新三份。')
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--run-id', default=RUN_ID)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--keep', type=int, choices=[KEEP], default=KEEP)
    parser.add_argument('--environment', choices=['leo', 'edge'])
    parser.add_argument('--phase', choices=['train_victim', 'train_attacker'])
    parser.add_argument('--seed', type=int, choices=range(5))
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args(argv)
    if args.run_id != RUN_ID:
        parser.error('本修订仅绑定原正式 run-id')
    values = (args.environment, args.phase, args.seed)
    if any(x is not None for x in values) and not all(x is not None for x in values):
        parser.error('--environment / --phase / --seed 必须同时指定')
    series = values if args.environment is not None else None
    try:
        run = args.root / 'runs' / args.run_id
        result = apply_retention(run, series=series) if args.apply else plan_retention(run, series=series)
    except Exception as exc:
        value = dict(status='NEEDS_REVIEW', revision=REVISION, error=str(exc),
                     native_episodes=0, optimizer_updates=0)
        print(json.dumps(value, ensure_ascii=False, indent=2) if args.json else '清理停止，保留现有证据：' + str(exc))
        return 2
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        if args.apply:
            print('清理完成：本次退役 %d 份；实际删除 %d 字节；此前已退役 %d 份。' %
                  (result['retired_count'], result['deleted_bytes'], result['already_retired_count']))
        else:
            print('只读计划：可退役 %d 份，%d 字节。使用 --apply 执行。' % (result['candidate_count'], result['candidate_bytes']))
        for group in result['series']:
            print('%s/%s/seed%d：保留 %s' % (group['environment'], group['phase'], group['seed'],
                  ', '.join(str(x['episode_index'] + 1) for x in group['kept']) or '尚无成功 checkpoint'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
