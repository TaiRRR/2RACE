from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from edge_supplement.state import (CAMPAIGN, GPU_UUID, atomic, canonical, read, utc,
                                   kernel_lock, process_identity, is_live, recover,
                                   publish, committed)
from edge_supplement.plan import LOADS, build_tasks, freeze, summary

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'runs' / CAMPAIGN


class StageBusy(RuntimeError):
    pass


def settings():
    path = ROOT / 'runtime_settings.json'
    if not path.is_file():
        raise FileNotFoundError('请先运行此包的 INSTALL.py；尚未绑定原冻结模型。')
    return read(path)


def update(**fields):
    path = RUN / 'progress.json'
    value = read(path) if path.is_file() else {}
    value.update(fields, updated_utc=utc())
    atomic(path, value)


def stage_counts(tasks, completed):
    configs = Counter()
    loads = {f'{load:g}': 0 for load in LOADS}
    for task in tasks:
        if task['task_id'] in completed:
            configs[task['config_id']] += 1
            loads[f'{task["load"]:g}'] += 1
    return configs, loads


def worker_environment(attempt, task, lock_fd):
    cache = RUN / 'runtime_cache'
    temporary = attempt / 'tmp'
    for path in (temporary, cache / 'cuda', cache / 'xdg', cache / 'matplotlib'):
        path.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU_UUID, TMC_GPU_UUID=GPU_UUID,
               PYTHONHASHSEED=str(task['random_seed']), PYTHONDONTWRITEBYTECODE='1',
               PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
               CUBLAS_WORKSPACE_CONFIG=':4096:8',
               PYTHONPATH=os.pathsep.join([str(ROOT / 'native/full/src'),
                                          str(ROOT / 'native/full'), str(ROOT)]),
               TMC_APP_LOCK_FDS=str(lock_fd), TMPDIR=str(temporary), TMP=str(temporary),
               TEMP=str(temporary), CUDA_CACHE_PATH=str(cache / 'cuda'),
               XDG_CACHE_HOME=str(cache / 'xdg'), MPLCONFIGDIR=str(cache / 'matplotlib'))


    env.pop('TORCH_FORCE_WEIGHTS_ONLY_LOAD', None)
    env.pop('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', None)
    return env


def next_attempt(task):
    parent = RUN / 'attempts' / task['task_id']
    parent.mkdir(parents=True, exist_ok=True)
    previous = []
    for path in parent.glob('attempt_*'):
        suffix = path.name[len('attempt_'):]
        if path.is_dir() and suffix.isdigit():
            previous.append(path)
            metadata = path / 'attempt.json'
            if metadata.is_file():
                row = read(metadata)
                if row.get('status') == 'RUNNING':
                    row.update(status='INTERRUPTED', interruption_observed_utc=utc())
                    atomic(metadata, row)
    index = max([int(path.name.split('_')[-1]) for path in previous] + [0]) + 1
    path = parent / f'attempt_{index:03d}'
    path.mkdir()
    return path, index


def relay_progress(attempt):
    path = attempt / 'step_progress.json'
    if not path.is_file():
        return
    row = read(path)
    update(step=row.get('step', 0), total_steps=row.get('total_steps', 1000),
           stage=row.get('stage', 'EVALUATING'), step_updated_utc=row.get('updated_utc'))


def coordinator(descriptor):
    os.fstat(descriptor)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    def stop_at_boundary(*_):
        atomic(RUN / 'STOP.json', dict(reason='coordinator_signal', utc=utc()))

    signal.signal(signal.SIGTERM, stop_at_boundary)
    try:
        conf = settings()
        tasks = build_tasks()
        freeze(RUN, tasks, conf)
        interpreter = Path(conf['edge_python'])
        if not interpreter.is_file():
            raise FileNotFoundError('Original EDGE Python interpreter: ' + str(interpreter))
        atomic(RUN / 'owner.json', dict(coordinator=process_identity(os.getpid()), child=None))
        update(status='RUNNING', stage='RECOVERING_COMMITTED_EPISODES', current=None, error=None)
        completed = {}
        for task in tasks:
            result = recover(RUN, task)
            if result is not None:
                completed[task['task_id']] = result
        configurations, by_load = stage_counts(tasks, completed)
        update(status='RUNNING', total=len(tasks), registered_total=len(tasks),
               completed=len(completed), by_load=by_load,
               planned_by_load={f'{load:g}': 250 for load in LOADS}, current=None, error=None)
        if len(completed) < len(tasks):
            update(stage='CHECKING_BOUND_MODEL_FILES')
            from edge_supplement.assets import validate_bound_assets
            validate_bound_assets(conf)
        for task in tasks:
            if task['task_id'] in completed:
                continue
            if (RUN / 'STOP.json').is_file():
                update(status='STOPPED', current=None, stage='BOUNDARY_STOP')
                return 0
            attempt, number = next_attempt(task)
            request = dict(task=task, attempt=number, attempt_dir=str(attempt), run_root=str(RUN))
            atomic(attempt / 'request.json', request)
            update(status='RUNNING', current=task, attempt_dir=str(attempt), completed=len(completed),
                   config_done=configurations[task['config_id']], step=0, total_steps=1000,
                   stage='LOADING_FROZEN_MODELS', error=None)
            with (attempt / 'worker.log').open('ab', buffering=0) as log:
                child = subprocess.Popen([str(interpreter), '-B', str(ROOT / 'edge_worker.py'),
                       '--request', str(attempt / 'request.json')], cwd=ROOT,
                       env=worker_environment(attempt, task, descriptor), stdin=subprocess.DEVNULL,
                       stdout=log, stderr=log, pass_fds=(descriptor,))
                atomic(RUN / 'owner.json', dict(coordinator=process_identity(os.getpid()),
                                               child=process_identity(child.pid)))
                while child.poll() is None:
                    relay_progress(attempt)
                    time.sleep(1)
                return_code = child.returncode
            atomic(RUN / 'owner.json', dict(coordinator=process_identity(os.getpid()), child=None))
            receipt = attempt / 'complete.json'
            if not receipt.is_file():
                error_path = attempt / 'error.json'
                error = read(error_path) if error_path.is_file() else dict(
                    type='WorkerExit', message=f'EDGE worker exited {return_code}; inspect worker.log', utc=utc())
                update(status='FAILED', error=error)
                return return_code if return_code and return_code > 0 else 2
            result = publish(RUN, task, receipt)
            completed[task['task_id']] = result
            configurations[task['config_id']] += 1
            by_load[f'{task["load"]:g}'] += 1
            update(completed=len(completed), config_done=configurations[task['config_id']],
                   by_load=by_load, step=1000, stage='COMMITTED')
        update(status='EXPORTING', current=None, stage='EXPORTING', completed=len(completed), error=None)
        from edge_supplement.exporter import export_results
        export_results(ROOT, RUN, tasks, completed)
        destination = RUN / 'exports' / (CAMPAIGN + '_RESULTS.zip')
        update(status='COMPLETE', current=None, stage='EXPORTED', export_file=str(destination), error=None)
        return 0
    except BaseException as error:
        traceback.print_exc()
        update(status='FAILED', error=dict(type=type(error).__name__, message=str(error), utc=utc()))
        return 2
    finally:
        atomic(RUN / 'owner.json', dict(coordinator=None, child=None, finished_utc=utc()))
        os.close(descriptor)


def start():
    RUN.mkdir(parents=True, exist_ok=True)
    descriptor = kernel_lock(RUN / 'worker.lock')
    if descriptor is None:
        print('FULL EDGE PA-AD 阶段已在运行；沿用当前队列。', flush=True)
        return
    try:
        owner = read(RUN / 'owner.json') if (RUN / 'owner.json').is_file() else {}
        if any(is_live(owner.get(key)) for key in ('coordinator', 'child')):
            raise RuntimeError('An EDGE process remains alive; refusing a second queue')
        conf = settings()
        tasks = build_tasks()
        freeze(RUN, tasks, conf)
        if not Path(conf['edge_python']).is_file():
            raise FileNotFoundError('The original EDGE interpreter is unavailable')
        marker = RUN / 'STOP.json'
        if marker.exists():
            history = RUN / 'stop_history'
            history.mkdir(exist_ok=True)
            os.replace(marker, history / (str(time.time_ns()) + '.json'))
        update(status='STARTING', total=750, registered_total=750, current=None, error=None)
        with (RUN / 'launcher.log').open('ab', buffering=0) as log:
            process = subprocess.Popen([sys.executable, '-B', str(ROOT / 'edge_control.py'),
                       '_coordinator', '--lock-fd', str(descriptor)], cwd=ROOT,
                       stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                       start_new_session=True, pass_fds=(descriptor,))
        print(f'FULL EDGE PA-AD 已启动/恢复，后台 PID {process.pid}；固定 750 回合。', flush=True)
    finally:
        os.close(descriptor)


def verify(require_export=True):
    descriptor = kernel_lock(RUN / 'worker.lock')
    if descriptor is None:
        raise StageBusy('EDGE stage is still running or exporting')
    try:
        tasks = build_tasks()
        expected = b''.join(canonical(task) + b'\n' for task in tasks)
        if (RUN / 'tasks.jsonl').read_bytes() != expected:
            raise ValueError('Frozen EDGE task/seed manifest differs')
        progress = read(RUN / 'progress.json')
        if progress.get('status') != 'COMPLETE' or progress.get('completed') != 750:
            raise ValueError('EDGE progress is not complete')
        completed = {task['task_id']: committed(RUN, task) for task in tasks}
        if any(result is None for result in completed.values()):
            raise ValueError('EDGE has uncommitted registered episodes')
        configurations, _ = stage_counts(tasks, completed)
        if len(configurations) != 15 or set(configurations.values()) != {50}:
            raise ValueError('Not all 15 seed/load configurations have 50 complete results')
        result = dict(status='COMPLETE', completed=750, total=750,
                      completed_configurations=15, registered_configurations=15)
        if require_export:
            export_record = read(RUN / 'exports/EXPORT.json')
            for key, value in result.items():
                if export_record.get(key) != value:
                    raise ValueError('EDGE export incomplete: ' + key)
            archive = RUN / 'exports' / (CAMPAIGN + '_RESULTS.zip')
            if not archive.is_file() or archive.stat().st_size == 0:
                raise ValueError('EDGE final export ZIP is missing')
            result['export_file'] = str(archive)
        return result
    finally:
        os.close(descriptor)


def export():
    descriptor = kernel_lock(RUN / 'worker.lock')
    if descriptor is None:
        raise RuntimeError('EDGE is still running; final results will be exported automatically')
    try:
        tasks = build_tasks()
        freeze(RUN, tasks, settings())
        completed = {}
        for task in tasks:
            result = recover(RUN, task)
            if result is not None:
                completed[task['task_id']] = result
        _, by_load = stage_counts(tasks, completed)
        update(status='EXPORTING', stage='EXPORTING', current=None, completed=len(completed),
               by_load=by_load, total=750, registered_total=750, error=None)
        from edge_supplement.exporter import export_results
        export_results(ROOT, RUN, tasks, completed)
        destination = RUN / 'exports' / (CAMPAIGN + '_RESULTS.zip')
        update(status='COMPLETE' if len(completed) == 750 else 'STOPPED', stage='EXPORTED',
               export_file=str(destination), error=None)
        print(destination, flush=True)
    except BaseException as error:
        update(status='FAILED', error=dict(type=type(error).__name__, message=str(error), utc=utc()))
        raise
    finally:
        os.close(descriptor)


def diagnose():
    RUN.mkdir(parents=True, exist_ok=True)
    output = RUN / 'DIAGNOSTIC.txt'
    parts = [CAMPAIGN, 'UTC: ' + utc()]
    progress = read(RUN / 'progress.json') if (RUN / 'progress.json').is_file() else {}
    candidates = [ROOT / 'runtime_settings.json', RUN / 'progress.json', RUN / 'owner.json', RUN / 'launcher.log']
    if progress.get('attempt_dir'):
        attempt = Path(progress['attempt_dir'])
        candidates.extend(attempt / name for name in ('error.json', 'worker.log', 'request.json',
                          'python_faulthandler.log', 'java.log', 'runtime_identity.json'))
    for path in candidates:
        if path.is_file():
            with path.open('rb') as stream:
                stream.seek(max(0, path.stat().st_size - 30000))
                text = stream.read().decode('utf-8', errors='replace')
            parts += ['\nFILE: ' + str(path), text]
    from edge_supplement.state import atomic_bytes
    atomic_bytes(output, ('\n'.join(parts) + '\n').encode('utf-8'))
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('start', 'resume', 'stop', 'export', 'verify', 'plan', 'diagnose', '_coordinator'))
    parser.add_argument('--detach', action='store_true')
    parser.add_argument('--json', action='store_true')
    parser.add_argument('--lock-fd', type=int)
    args = parser.parse_args()
    try:
        if args.command in ('start', 'resume'):
            start()
        elif args.command == 'stop':
            atomic(RUN / 'STOP.json', dict(reason='user_boundary_stop', utc=utc()))
            print('已请求在当前 FULL EDGE 完整回合保存后停止。')
        elif args.command == 'export':
            export()
        elif args.command == 'verify':
            print(json.dumps(verify(), ensure_ascii=False, sort_keys=True))
        elif args.command == 'plan':
            print(json.dumps(summary(), ensure_ascii=False, indent=2))
        elif args.command == 'diagnose':
            diagnose()
        elif args.lock_fd is not None:
            return coordinator(args.lock_fd)
        else:
            raise ValueError('The coordinator requires its inherited lock descriptor')
        return 0
    except StageBusy as error:
        if args.json:
            print(json.dumps(dict(status='BUSY', message=str(error)), ensure_ascii=False))
        else:
            print(str(error), file=sys.stderr, flush=True)
        return 75
    except Exception as error:
        if args.json:
            print(json.dumps(dict(status='FAILED', type=type(error).__name__, message=str(error)), ensure_ascii=False))
        else:
            print(f'{type(error).__name__}: {error}', file=sys.stderr, flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
