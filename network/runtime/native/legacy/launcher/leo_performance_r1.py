from __future__ import annotations

from collections import OrderedDict
import copy
from functools import wraps
import json
import os
from pathlib import Path
import stat
import sys
import time

REVISION = 'RTX3090_SERVER_LEO_PERFORMANCE_R1'
_ROLE = None
_ACTIVATED = False
_MAX_PAYLOAD_RESULTS = 32
_MAX_CALIBRATION_RESULTS = 32
_MAX_FROZEN_RESULTS = 12


def _invocation_module():


    args = getattr(sys, 'orig_argv', ())
    for index, value in enumerate(args[:-1]):
        if value == '-m':
            return args[index + 1]
    return None


def _identity(path):
    value = Path(path).lstat()
    return (value.st_dev, value.st_ino, value.st_mode, value.st_nlink,
            value.st_size, value.st_mtime_ns, value.st_ctime_ns)


def _dependencies(paths):
    def identity(path):
        direct = _identity(path)


        if stat.S_ISLNK(direct[2]):
            resolved = path.resolve()
            return direct, str(resolved), _identity(resolved)
        return direct, None, None
    return tuple((str(path), identity(path)) for path in sorted(set(map(Path, paths))))


def _same_dependencies(saved):
    try:
        return _dependencies(path for path, _ in saved) == tuple(sorted(saved))
    except (OSError, ValueError):
        return False


def _remember(cache, key, value, limit):
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > limit:
        cache.popitem(last=False)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False)


def _install_retention_cache(module):
    if getattr(module, '_performance_r1_installed', False):
        return
    original_apply = module.apply_retention
    original_validate = module._validate_payload
    original_fingerprint = module._fingerprint
    payload_results = OrderedDict()
    transaction = {'fingerprints': None, 'counters': None}

    def payload_signature(run, record):
        checkpoint = module._inside(Path(run), record['checkpoint'])
        paths = [checkpoint]
        if record['kind'] == 'leo_victim':
            paths.extend(checkpoint.iterdir())
        return _canonical(record), _dependencies(paths)

    @wraps(original_fingerprint)
    def fingerprint(path):
        cache = transaction['fingerprints']
        if cache is None:
            return original_fingerprint(path)


        before = _identity(path)
        if not stat.S_ISREG(before[2]) or before[3] != 1:
            return original_fingerprint(path)
        key = str(Path(path).absolute()), before
        if key in cache:
            transaction['counters']['sha_reuses'] += 1
            return dict(cache[key])
        result = original_fingerprint(path)
        if _identity(path) == before:
            cache[key] = dict(result)
        transaction['counters']['sha_reads'] += 1
        return result

    @wraps(original_validate)
    def validate_payload(root, run, record):
        counters = transaction['counters']
        if counters is None:
            return original_validate(root, run, record)
        key = str(Path(run).resolve()), record['checkpoint']
        before = payload_signature(run, record)
        cached = payload_results.get(key)
        if cached is not None and cached['signature'] == before:
            payload_results.move_to_end(key)
            counters['payload_readback_reuses'] += 1
            value = copy.deepcopy(cached['value'])
            value['performance_reuse'] = dict(
                revision=REVISION, scope='same_process_prior_real_readback',
                first_readback_completed_epoch=cached['completed_epoch'],
                current_member_identity_unchanged=True,
                persistent_or_cross_restart_cache=False)
            return value
        value = original_validate(root, run, record)
        counters['payload_readbacks'] += 1


        after = payload_signature(run, record)
        if before == after:
            _remember(payload_results, key, dict(
                signature=after, value=copy.deepcopy(value),
                completed_epoch=time.time()), _MAX_PAYLOAD_RESULTS)
        else:
            payload_results.pop(key, None)
        return value

    @wraps(original_apply)
    def apply_retention(run, *, series=None, online=False, task=None):
        if not online:
            return original_apply(run, series=series, online=online, task=task)
        counters = dict(payload_readbacks=0, payload_readback_reuses=0,
                        sha_reads=0, sha_reuses=0)
        previous = dict(transaction)
        transaction.update(fingerprints={}, counters=counters)
        try:
            result = original_apply(run, series=series, online=online, task=task)
            return dict(result, engineering_performance=dict(
                revision=REVISION, **counters,
                payload_cache='bounded_process_memory_only',
                hash_cache='current_retirement_call_only',
                original_ownership_lock_and_deletion_journal=True,
                original_full_readback_on_first_use=True,
                native_episodes_added=0, optimizer_updates_added=0))
        finally:


            transaction.update(previous)

    module._fingerprint = fingerprint
    module._validate_payload = validate_payload
    module.apply_retention = apply_retention
    module._performance_r1_installed = True


def _calibration_sources(task, committed, tasks):
    selected = []
    for tid, receipt in committed.items():
        row = tasks[tid]
        if (row['suite'] == 'tmc' and row['phase'] == 'calibrate'
                and all(row[key] == task[key]
                        for key in ('environment', 'victim_seed', 'load'))):
            selected.append((tid, row, receipt))
    return selected


def _calibration_dependencies(namespace, run_root, task, selected):
    paths = [namespace['calibration_path'](run_root, task)]
    for _, _, receipt in selected:
        result_path = namespace['inside'](run_root, receipt['result'])
        result = namespace['read_json'](result_path)
        scores = Path(result['calibration_scores_path'])
        if not scores.is_absolute():
            scores = namespace['inside'](run_root, scores)
        paths.extend((result_path, scores))
    return _dependencies(paths)


def install_runner(namespace):
    if _ROLE != 'launcher.coordinator' or namespace.get('_performance_r1_installed'):
        return
    original_aggregate = namespace['aggregate_calibration']
    original_freeze = namespace['freeze']
    calibration = OrderedDict()
    frozen = OrderedDict()

    @wraps(original_aggregate)
    def aggregate_calibration(run_root, task, committed, tasks):
        if task.get('environment') != 'leo':
            return original_aggregate(run_root, task, committed, tasks)
        selected = _calibration_sources(task, committed, tasks)
        key = (str(Path(run_root).resolve()), task['environment'],
               task['victim_seed'], task['load'], task['resolved']['H'],
               _canonical(sorted(selected, key=lambda row: row[0])))
        cached = calibration.get(key)
        if cached is not None and _same_dependencies(cached['dependencies']):
            calibration.move_to_end(key)
            return cached['path']
        result = original_aggregate(run_root, task, committed, tasks)
        _remember(calibration, key, dict(path=result, dependencies=
            _calibration_dependencies(namespace, run_root, task, selected)),
            _MAX_CALIBRATION_RESULTS)
        return result

    @wraps(original_freeze)
    def freeze(run_root, task, committed, tasks):
        if task.get('environment') != 'leo':
            return original_freeze(run_root, task, committed, tasks)
        phases = {'train_victim', 'validate_victim', 'calibrate',
                  'train_attacker', 'validate_attacker'}
        selected = [(tid, tasks[tid], receipt) for tid, receipt in committed.items()
                    if tasks[tid]['suite'] == 'tmc'
                    and tasks[tid]['environment'] == task['environment']
                    and tasks[tid]['victim_seed'] == task['victim_seed']
                    and tasks[tid]['phase'] in phases]
        key = (str(Path(run_root).resolve()), task['environment'],
               task['victim_seed'], task['resolved']['H'],
               _canonical(sorted(selected, key=lambda row: row[0])))
        cached = frozen.get(key)
        if cached is not None and _same_dependencies(cached['dependencies']):
            frozen.move_to_end(key)
            return copy.deepcopy(cached['value'])
        value = original_freeze(run_root, task, committed, tasks)
        base = Path(run_root) / 'checkpoints/tmc' / task['environment'] / (
            'seed_' + str(task['victim_seed']))
        dependencies = list(_dependencies(base / name for name in
            ('victim.json', 'attacker.json', 'FROZEN_RELEASE.json')))
        for load in (.25, .5, .75):
            calibration_task = dict(task, load=load)
            sources = _calibration_sources(calibration_task, committed, tasks)
            dependencies.extend(_calibration_dependencies(
                namespace, run_root, calibration_task, sources))
        _remember(frozen, key, dict(value=copy.deepcopy(value),
                                   dependencies=tuple(dependencies)),
                  _MAX_FROZEN_RESULTS)
        return value

    namespace['aggregate_calibration'] = aggregate_calibration
    namespace['freeze'] = freeze
    namespace['_performance_r1_installed'] = True


def activate_launcher():
    global _ROLE, _ACTIVATED
    if _ACTIVATED:
        return
    _ROLE = _invocation_module()
    _ACTIVATED = True
    if _ROLE == 'launcher.coordinator':
        from . import checkpoint_retention
        _install_retention_cache(checkpoint_retention)
    elif _ROLE == 'tmc_net.leo_worker':


        from .leo_performance_native_r1 import install_native_hooks
        install_native_hooks()


