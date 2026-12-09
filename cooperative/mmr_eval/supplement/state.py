from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import tempfile
from datetime import datetime, timezone

CAMPAIGN = '2RACE_RIAL_MMR_TJL_SUPP2250_R1'
GPU_UUID = 'GPU-1d0470b5-de6b-e45e-0488-b78a7f45f611'


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sync_dir(path):
    fd = os.open(str(path), os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        sync_dir(path.parent)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      allow_nan=False, separators=(',', ':')).encode('utf-8')


def atomic(path, value):
    atomic_bytes(path, canonical(value) + b'\n')


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def inside(root, value):
    root = Path(root).resolve()
    path = (root / value).resolve()
    path.relative_to(root)
    if path == root:
        raise ValueError('A file path, not the campaign directory, is required')
    return path


def kernel_lock(path):
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    return fd


def process_identity(pid):
    try:
        root = Path('/proc') / str(int(pid))
        text = (root / 'stat').read_text()
        fields = text[text.rfind(')') + 2:].split()
        return dict(pid=int(pid), start_ticks=fields[19], state=fields[0],
                    boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    except (OSError, ValueError, IndexError):
        return None


def is_live(record):
    if not isinstance(record, dict):
        return False
    current = process_identity(record.get('pid', -1))
    return bool(current and current['state'] != 'Z' and
                all(current[k] == record.get(k) for k in ('pid', 'start_ticks', 'boot_id')))


def validate_result(result, task):
    if task.get('campaign') != CAMPAIGN or task.get('scope') != 'RIAL_MMR_TJL_SUPPLEMENT':
        raise ValueError('Result task is outside this MMR supplement')
    if task.get('system') != 'RIAL' or task.get('method') != 'MMR' or task.get('alias') != 'TJ-L':
        raise ValueError('This campaign only accepts RIAL/MMR/TJ-L results')
    if result.get('task') != task or result.get('task_id') != task['task_id']:
        raise ValueError('Completed result differs from its frozen task')
    if result.get('status') != 'COMPLETE':
        raise ValueError('Only complete scientific results can be committed')
    if task.get('scope') == 'RIAL_MMR_TJL_SUPPLEMENT':
        import math
        if not result.get('physical_tail_complete'):
            raise ValueError('MMR episode did not reach its native terminal boundary')
        steps = result.get('steps_count', 0)
        attacks = result.get('attacked_step', -1)
        changes = result.get('action_changed', -1)
        if not all(type(v) is int for v in (steps, attacks, changes)):
            raise ValueError('MMR counters must be integers')
        if not (steps == task['horizon'] == 60 and 0 <= changes <= attacks <= steps):
            raise ValueError('Invalid MMR episode or attack counters')
        if result.get('phi') != task['phi'] or result.get('q') is not None:
            raise ValueError('The completed MMR threshold differs from its frozen task')
        if not math.isclose(result.get('rho', -1), attacks / steps, rel_tol=0, abs_tol=1e-12):
            raise ValueError('Stored MMR frequency differs from completed integer counts')
        for value in (result.get('team_return'), (result.get('metrics') or {}).get('task_count')):
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError('Missing or nonfinite MMR task metric')
        if result.get('victim_updates', 0) or result.get('training_updates', 0):
            raise ValueError('MMR evaluation must keep the victim frozen')
    if task.get('environment') in ('edge', 'leo'):
        if not (result.get('physical_tail_complete') is True or
                result.get('physical_episode_completed') is True or
                result.get('actual_physical_episode_complete') is True):
            raise ValueError('Physical episode has not completed')
        actual = result.get('steps_count', result.get('completed_periods',
                            result.get('costs', {}).get('environment_steps')))
        if actual != task['resolved']['H']:
            raise ValueError('Completed physical step count differs from H')
        if task['phase'] == 'train_victim':
            if result.get('completed_episodes') != task['episode_index'] + 1:
                raise ValueError('Training checkpoint endpoint differs from task')
            if not result.get('checkpoint'):
                raise ValueError('Training requires its actual complete checkpoint')
        elif result.get('victim_updates', 0) != 0 or result.get('training_updates', 0) != 0:
            raise ValueError('Frozen evaluation cannot update victim weights')
    canonical(result)


def publish(run, task, complete):
    run = Path(run).resolve()
    complete = inside(run, Path(complete).resolve())
    result = read(complete)
    validate_result(result, task)
    path = run / 'results' / (task['task_id'] + '.json')
    marker_path = run / 'commits' / (task['task_id'] + '.json')
    if path.exists() and read(path) != result:
        raise ValueError('A different complete result already exists')
    if not path.exists():
        atomic(path, result)
    marker = dict(status='SUCCESS', campaign=CAMPAIGN, task_id=task['task_id'],
                  result=path.relative_to(run).as_posix(), result_sha256=digest(path),
                  complete_evidence=complete.relative_to(run).as_posix(),
                  completed_utc=result['completed_utc'])
    if marker_path.exists() and read(marker_path) != marker:
        raise ValueError('Existing scientific commit differs')
    if not marker_path.exists():
        atomic(marker_path, marker)
    return result


def recover(run, task):
    run = Path(run)
    marker = run / 'commits' / (task['task_id'] + '.json')
    if marker.is_file():
        saved = read(marker)
        expected = 'results/' + task['task_id'] + '.json'
        if saved.get('status') != 'SUCCESS' or saved.get('result') != expected:
            raise ValueError('Invalid scientific commit')
        result_path = inside(run, expected)
        if digest(result_path) != saved['result_sha256']:
            raise ValueError('Committed result content changed')
        result = read(result_path)
        validate_result(result, task)
        return result
    complete = sorted((run / 'attempts' / task['task_id']).glob('attempt_*/complete.json'))
    if len(complete) > 1:
        raise ValueError('One task has more than one complete physical result')
    if complete:
        return publish(run, task, complete[0])
    return None
