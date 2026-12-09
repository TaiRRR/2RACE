from __future__ import annotations
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time
import traceback
import unicodedata
from supplement.state import (CAMPAIGN, GPU_UUID, atomic, read, utc, kernel_lock,
                              process_identity, is_live, recover, publish)
from supplement.plan import build_tasks, freeze, summary

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'runs' / CAMPAIGN


def settings():
    path = ROOT / 'runtime_settings.json'
    if not path.is_file():
        raise FileNotFoundError('Run INSTALL.py first; runtime_settings.json is missing')
    return read(path)


def paths():
    return dict(package_root=ROOT, rial_profile=ROOT / 'resources/RIAL')


def update(**fields):
    path = RUN / 'progress.json'
    row = read(path) if path.is_file() else {}
    row.update(fields, updated_utc=utc())
    atomic(path, row)


def empty_bin_state():
    return dict(bin_counts={'0.25': 0, '0.50': 0, '0.75': 0, 'OUT_OF_BIN': 0},
                high_bin_count=0,
                high_bin_by_model={f'model_{i}': 0 for i in range(3)},
                high_bin_by_threshold={f'model_{i}/P{p}': 0
                                       for i in range(3) for p in (1, 2, 3)})


def add_committed_counts(state, task, result):
    from supplement.exporter import bin_of
    label = bin_of(result['attacked_step'], result['steps_count'])
    state['bin_counts']['OUT_OF_BIN' if label is None else f'{label:.2f}'] += 1
    if label == 0.75:
        state['high_bin_count'] += 1
        state['high_bin_by_model'][task['model_id']] += 1
        state['high_bin_by_threshold'][task['model_id'] + '/' + task['threshold_id']] += 1


def worker_environment(attempt, task):
    cache = RUN / 'runtime_cache'
    temp = attempt / 'tmp'
    for path in (temp, cache / 'cuda', cache / 'xdg', cache / 'matplotlib'):
        path.mkdir(parents=True, exist_ok=True)
    return dict(os.environ, CUDA_VISIBLE_DEVICES=GPU_UUID,
                PYTHONHASHSEED=str(task['random_seed']),
                PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
                OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                NUMEXPR_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8',
                PYTHONPATH=os.pathsep.join([str(ROOT / 'native/obs/src'), str(ROOT)]),
                TMPDIR=str(temp), TMP=str(temp), TEMP=str(temp),
                CUDA_CACHE_PATH=str(cache / 'cuda'), XDG_CACHE_HOME=str(cache / 'xdg'),
                MPLCONFIGDIR=str(cache / 'matplotlib'))


def next_attempt(task):
    parent = RUN / 'attempts' / task['task_id']
    parent.mkdir(parents=True, exist_ok=True)
    previous = sorted(parent.glob('attempt_*'))
    for directory in previous:
        metadata = directory / 'attempt.json'
        if metadata.is_file():
            row = read(metadata)
            if row.get('status') == 'RUNNING':
                row.update(status='INTERRUPTED', interruption_observed_utc=utc())
                atomic(metadata, row)
    number = max([int(p.name.split('_')[-1]) for p in previous] + [0]) + 1
    attempt = parent / f'attempt_{number:03d}'
    attempt.mkdir()
    return attempt, number


def relay_progress(attempt):
    path = attempt / 'step_progress.json'
    if not path.is_file():
        return
    try:
        row = read(path)
    except (OSError, ValueError):
        return
    update(step=row.get('step', 0), total_steps=row.get('total_steps'),
           stage='EVALUATING', step_updated_utc=row.get('updated_utc'))


def coordinator(fd):
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    def boundary_stop(*_):
        atomic(RUN / 'STOP.json', dict(reason='coordinator_signal', utc=utc()))
    signal.signal(signal.SIGTERM, boundary_stop)
    try:
        tasks = build_tasks()
        resources = paths()
        freeze(RUN, tasks, resources)
        conf = settings()
        interpreter = Path(conf['obs_python'])
        if not interpreter.is_file():
            raise FileNotFoundError('Existing OBS interpreter: ' + str(interpreter))
        atomic(RUN / 'device.json', dict(physical_index=0, physical_uuid=GPU_UUID,
               process_device='cuda:0', sharing='ALLOWED', recorded_utc=utc()))
        atomic(RUN / 'owner.json', dict(coordinator=process_identity(os.getpid()), child=None))
        done = set()
        configurations = Counter()
        bin_state = empty_bin_state()
        for task in tasks:
            result = recover(RUN, task)
            if result is not None:
                done.add(task['task_id'])
                configurations[task['config_id']] += 1
                add_committed_counts(bin_state, task, result)
        update(status='RUNNING', completed=len(done), registered_total=len(tasks),
               current=None, error=None, **bin_state)
        for task in tasks:
            if task['task_id'] in done:
                continue
            if (RUN / 'STOP.json').is_file():
                update(status='STOPPED', current=None)
                return 0
            attempt, number = next_attempt(task)
            request = dict(task=task, attempt=number, attempt_dir=str(attempt),
                           run_root=str(RUN), paths={k: str(v) for k, v in resources.items()})
            atomic(attempt / 'request.json', request)
            update(status='RUNNING', current=task, attempt_dir=str(attempt),
                   completed=len(done), config_done=configurations[task['config_id']],
                   step=0, total_steps=task['horizon'], stage='LOADING_MODEL', error=None)
            with (attempt / 'worker.log').open('ab', buffering=0) as log:
                child = subprocess.Popen([str(interpreter), '-B', str(ROOT / 'worker.py'),
                       '--request', str(attempt / 'request.json')], cwd=ROOT,
                       env=worker_environment(attempt, task), stdin=subprocess.DEVNULL,
                       stdout=log, stderr=log, pass_fds=(fd,))
                atomic(RUN / 'owner.json', dict(coordinator=process_identity(os.getpid()),
                                               child=process_identity(child.pid)))
                while child.poll() is None:
                    relay_progress(attempt)
                    time.sleep(1)
                rc = child.returncode
            atomic(RUN / 'owner.json', dict(coordinator=process_identity(os.getpid()), child=None))
            complete = attempt / 'complete.json'
            if not complete.is_file():
                error_path = attempt / 'error.json'
                error = read(error_path) if error_path.is_file() else dict(message=f'Worker exit {rc}')
                update(status='FAILED', error=error)
                return rc or 2
            result = publish(RUN, task, complete)
            done.add(task['task_id'])
            configurations[task['config_id']] += 1
            add_committed_counts(bin_state, task, result)
            update(completed=len(done), config_done=configurations[task['config_id']],
                   step=result['steps_count'], stage='COMMITTED', **bin_state)
        update(status='EXPORTING', current=None, completed=len(done), error=None)
        from supplement.exporter import export
        destination = export(RUN, tasks, ROOT)
        update(status='COMPLETE', completed=len(done), current=None, error=None,
               export_file=str(destination))
        return 0
    except BaseException as error:
        traceback.print_exc()
        update(status='FAILED', error=dict(type=type(error).__name__, message=str(error), utc=utc()))
        return 2
    finally:
        atomic(RUN / 'owner.json', dict(coordinator=None, child=None, finished_utc=utc()))
        os.close(fd)


def start(attach=True):
    RUN.mkdir(parents=True, exist_ok=True)
    fd = kernel_lock(RUN / 'worker.lock')
    if fd is None:
        print('MMR 补充实验已在运行，继续显示当前进度。', flush=True)
    else:
        try:
            owner = read(RUN / 'owner.json') if (RUN / 'owner.json').is_file() else {}
            if any(is_live(owner.get(key)) for key in ('coordinator', 'child')):
                raise RuntimeError('A process for this MMR campaign is still active')
            tasks = build_tasks()
            freeze(RUN, tasks, paths())
            if not Path(settings()['obs_python']).is_file():
                raise FileNotFoundError('The configured OBS Python interpreter is unavailable')
            stop = RUN / 'STOP.json'
            if stop.is_file():
                history = RUN / 'stop_history'
                history.mkdir(exist_ok=True)
                os.replace(stop, history / (str(time.time_ns()) + '.json'))
            update(status='STARTING', registered_total=len(tasks), current=None, error=None)
            with (RUN / 'launcher.log').open('ab', buffering=0) as log:
                process = subprocess.Popen([sys.executable, '-B', str(ROOT / 'control.py'),
                           '_coordinator', '--lock-fd', str(fd)], cwd=ROOT,
                           stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                           start_new_session=True, pass_fds=(fd,))
            print(f'MMR 已启动/恢复，后台 PID {process.pid}，固定 {len(tasks)} 回合。', flush=True)
        finally:
            os.close(fd)
    if attach:
        monitor()


def _clip_terminal(text, columns):
    parts, used = [], 0
    for ch in str(text).replace('\n', ' ').replace('\r', ' '):
        if ord(ch) < 32 or ord(ch) == 127:
            continue
        width = 0 if unicodedata.combining(ch) else 2 if unicodedata.east_asian_width(ch) in ('W', 'F') else 1
        if used + width > max(1, columns - 1):
            break
        parts.append(ch)
        used += width
    return ''.join(parts)


def monitor_lines(row, status):
    completed, total = row.get('completed', 0), row.get('registered_total', 2250)
    task = row.get('current') or {}
    current = min(total, completed + int(bool(task) and status != 'COMPLETE'))
    bins = row.get('bin_counts') or empty_bin_state()['bin_counts']
    models = row.get('high_bin_by_model') or empty_bin_state()['high_bin_by_model']
    lines = [
        f'状态: {status}  已完成: {completed}/{total}  当前回合: {current}/{total}',
        f'当前步骤: {row.get("step", 0)}/{row.get("total_steps") or 60}  阶段: {row.get("stage", "—")}',
        f'b=0.75 已完成样本数: {row.get("high_bin_count", 0)}',
        'b=0.75 分模型: ' + '  '.join(f'm{i}={models.get(f"model_{i}", 0)}' for i in range(3)),
        f'其他分箱: b=0.25 {bins.get("0.25", 0)}  b=0.50 {bins.get("0.50", 0)}  OUT {bins.get("OUT_OF_BIN", 0)}',
    ]
    if task:
        lines.append(f'当前配置: {task["model_id"]}/{task["threshold_id"]}  phi={task["phi"]:.7g}  配置完成: {row.get("config_done", 0)}/250')
    if status == 'FAILED':
        lines.extend(['错误: ' + str((row.get('error') or {}).get('message', '')),
                      '诊断文件: bash DIAGNOSE.sh'])
    elif status == 'COMPLETE':
        lines.append('实验及导出完成；结果位于本运行目录的 exports。')
    else:
        lines.append('每5秒原位刷新；Ctrl+C 退出监控，后台继续。')
    return lines


def monitor(once=False):

    once = bool(once or not sys.stdout.isatty())
    alternate = not once
    final = None
    if alternate:
        sys.stdout.write('\033[?1049h\033[?25l\033[3J')
        sys.stdout.flush()
    try:
        while True:
            path = RUN / 'progress.json'
            row = read(path) if path.is_file() else {}
            owner_path = RUN / 'owner.json'
            owner = read(owner_path) if owner_path.is_file() else {}
            status = row.get('status', 'NOT_STARTED')
            if status in ('RUNNING', 'EXPORTING') and owner and not any(
                    is_live(owner.get(k)) for k in ('coordinator', 'child')):
                status = 'INTERRUPTED'
            if status == 'STARTING' and path.is_file() and time.time() - path.stat().st_mtime > 10:
                probe = kernel_lock(RUN / 'worker.lock')
                if probe is not None:
                    os.close(probe)
                    status = 'INTERRUPTED'
            final = (status, row.get('completed', 0), row.get('registered_total', 2250),
                     row.get('high_bin_count', 0))
            lines = monitor_lines(row, status)
            if alternate:
                size = shutil.get_terminal_size((100, 24))
                lines = [_clip_terminal(line, size.columns) for line in lines[:max(1, size.lines - 1)]]
                sys.stdout.write('\033[H\033[2J\033[3J' + '\n'.join(lines))
                sys.stdout.flush()
            else:
                print('\n'.join(lines), flush=True)
            if once or status in ('COMPLETE', 'FAILED', 'STOPPED', 'INTERRUPTED', 'NOT_STARTED'):
                break
            time.sleep(5)
    except KeyboardInterrupt:
        pass
    finally:
        if alternate:
            sys.stdout.write('\033[?25h\033[?1049l')
            sys.stdout.flush()
            if final:
                print(f'状态 {final[0]}，已完成 {final[1]}/{final[2]}，b=0.75 样本数 {final[3]}。')
                print('退出监控不停止后台实验。')


def export_results():
    fd = kernel_lock(RUN / 'worker.lock')
    if fd is None:
        raise RuntimeError('MMR is still running. Final results are exported automatically after 2250 episodes.')
    try:
        tasks = build_tasks()

        bin_state = empty_bin_state()
        completed = 0
        for task in tasks:
            result = recover(RUN, task)
            if result is not None:
                completed += 1
                add_committed_counts(bin_state, task, result)
        update(status='EXPORTING', completed=completed, registered_total=len(tasks),
               current=None, error=None, stage='EXPORTING', **bin_state)
        from supplement.exporter import export
        print('正在导出已完成回合、全部分箱和原始轨迹...', flush=True)
        destination = export(RUN, tasks, ROOT)
        update(status='COMPLETE' if completed == len(tasks) else 'STOPPED',
               stage='EXPORTED', export_file=str(destination), error=None)
        print(destination, flush=True)
        return destination
    except BaseException as error:
        update(status='FAILED', error=dict(type=type(error).__name__, message=str(error), utc=utc()))
        raise
    finally:
        os.close(fd)


def diagnose():
    output = RUN / 'DIAGNOSTIC.txt'
    RUN.mkdir(parents=True, exist_ok=True)
    parts = [CAMPAIGN, 'UTC: ' + utc()]
    for path in (ROOT / 'runtime_settings.json', RUN / 'progress.json', RUN / 'owner.json',
                 RUN / 'launcher.log'):
        if path.is_file():
            parts += ['\nFILE: ' + str(path), path.read_text(errors='replace')[-30000:]]
    progress = read(RUN / 'progress.json') if (RUN / 'progress.json').is_file() else {}
    if progress.get('attempt_dir'):
        attempt = Path(progress['attempt_dir'])
        for name in ('error.json', 'worker.log', 'request.json'):
            path = attempt / name
            if path.is_file():
                parts += ['\nFILE: ' + str(path), path.read_text(errors='replace')[-30000:]]
    output.write_text('\n'.join(parts) + '\n', encoding='utf-8')
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('start', 'resume', 'monitor', 'stop', 'export',
                                            'plan', 'diagnose', '_coordinator'))
    parser.add_argument('--detach', action='store_true')
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--lock-fd', type=int)
    args = parser.parse_args()
    if args.command in ('start', 'resume'):
        start(attach=not args.detach)
    elif args.command == 'monitor':
        monitor(args.once)
    elif args.command == 'stop':
        atomic(RUN / 'STOP.json', dict(reason='user_boundary_stop', utc=utc()))
        print('已请求停止；当前回合完整保存后退出。')
    elif args.command == 'export':
        export_results()
    elif args.command == 'plan':
        print(json.dumps(summary(build_tasks()), ensure_ascii=False, indent=2))
    elif args.command == 'diagnose':
        diagnose()
    elif args.lock_fd is not None:
        return coordinator(args.lock_fd)
    else:
        raise ValueError('The coordinator requires its inherited lock')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
