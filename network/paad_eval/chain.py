from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unicodedata
import zipfile


ROOT = Path(__file__).resolve().parent
CAMPAIGN = '2RACE_MMR_THEN_EDGE_PAAD_R1'
MMR_CAMPAIGN = '2RACE_RIAL_MMR_TJL_SUPP2250_R1'
EDGE_CAMPAIGN = '2RACE_FULL_EDGE_PAAD_NEWLOAD_R1'
GPU_UUID = 'GPU-1d0470b5-de6b-e45e-0488-b78a7f45f611'
RUN = ROOT / 'runs' / CAMPAIGN
TOTAL = 3000
POLL_SECONDS = 1.0
START_GRACE_SECONDS = 20.0


class ChainError(RuntimeError):
    pass


class StageBusy(ChainError):
    pass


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


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        sync_dir(path.parent)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def kernel_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    return fd


def lock_busy(path):
    if not Path(path).exists():
        return False
    fd = kernel_lock(path)
    if fd is None:
        return True
    os.close(fd)
    return False


def process_identity(pid):
    try:
        directory = Path('/proc') / str(int(pid))
        text = (directory / 'stat').read_text()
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


def settings():
    conf = read(ROOT / 'runtime_settings.json')
    conf.setdefault('mmr_python', sys.executable)
    for key in ('mmr_root', 'mmr_python', 'edge_python', 'full_root', 'full_run_root'):
        if not isinstance(conf.get(key), str) or not Path(conf[key]).is_absolute():
            raise ChainError('runtime_settings.json requires an absolute path: ' + key)
    if conf.get('gpu_uuid') != GPU_UUID:
        raise ChainError('The queue settings differ from the recorded GPU0 UUID')
    for filename in (Path(conf['mmr_root']) / 'control.py', ROOT / 'edge_control.py'):
        if not filename.is_file():
            raise FileNotFoundError(str(filename))
    if not Path(conf['mmr_python']).is_file():
        raise FileNotFoundError(conf['mmr_python'])
    return conf


def stages(conf):
    mmr_root = Path(conf['mmr_root']).resolve()
    return [
        dict(key='mmr', label='MMR / RIAL / TJ-L', root=mmr_root,
             run=mmr_root / 'runs' / MMR_CAMPAIGN, campaign=MMR_CAMPAIGN,
             python=conf['mmr_python'], control=mmr_root / 'control.py', total=2250,
             configurations=9, horizon=60),
        dict(key='edge', label='FULL EDGE / PA-AD', root=ROOT,
             run=ROOT / 'runs' / EDGE_CAMPAIGN, campaign=EDGE_CAMPAIGN,
             python=sys.executable, control=ROOT / 'edge_control.py', total=750,
             configurations=15, horizon=1000),
    ]


def freeze_chain(conf):
    value = dict(campaign=CAMPAIGN, total=TOTAL, physical_gpu=0, gpu_uuid=GPU_UUID,
                 mmr_root=str(Path(conf['mmr_root']).resolve()), edge_root=str(ROOT),
                 order=[dict(campaign=MMR_CAMPAIGN, episodes=2250),
                        dict(campaign=EDGE_CAMPAIGN, episodes=750)],
                 historical_mmr_episodes_in_queue=0,
                 transition='Complete scientific commits and successful export, with the stage lock released',
                 stop='Finish the active episode; do not start the next stage')
    path = RUN / 'PLAN.json'
    if path.exists() and read(path) != value:
        raise ChainError('This outer queue already has different frozen stage roots or counts')
    if not path.exists():
        atomic(path, value)
    return value


def stage_snapshot(stage):
    progress = stage['run'] / 'progress.json'
    owner_path = stage['run'] / 'owner.json'
    try:
        row = read(progress) if progress.is_file() else {}
        owner = read(owner_path) if owner_path.is_file() else {}
        if not isinstance(row, dict) or not isinstance(owner, dict):
            raise ValueError('Progress/owner must be JSON objects')
    except (OSError, ValueError) as error:
        return dict(status='READ_ERROR', recorded_status='READ_ERROR', completed=0,
                    total=stage['total'], active=lock_busy(stage['run'] / 'worker.lock'),
                    error=dict(message=str(error)), current=None)
    active = lock_busy(stage['run'] / 'worker.lock') or any(
        is_live(owner.get(key)) for key in ('coordinator', 'child', 'driver'))
    recorded = row.get('status', 'NOT_STARTED')
    status = recorded
    if not active and recorded in ('RUNNING', 'EXPORTING', 'VERIFYING'):
        status = 'INTERRUPTED'
    elif not active and recorded == 'STARTING' and progress.is_file():
        if time.time() - progress.stat().st_mtime > START_GRACE_SECONDS:
            status = 'INTERRUPTED'
    row = dict(row)
    row.update(status=status, recorded_status=recorded, total=stage['total'], active=active)
    return row


def safe_count(value):
    return value if type(value) is int and value >= 0 else 0


def update(conf, status, active_stage=None, **extra):
    snapshots = {stage['key']: stage_snapshot(stage) for stage in stages(conf)}
    old = read(RUN / 'progress.json') if (RUN / 'progress.json').is_file() else {}
    old.update(campaign=CAMPAIGN, status=status, active_stage=active_stage,
               completed=sum(safe_count(row.get('completed')) for row in snapshots.values()),
               total=TOTAL, stages=snapshots, updated_utc=utc(), **extra)
    atomic(RUN / 'progress.json', old)
    return old


def stage_command(stage, command, *arguments, timeout=300):
    result = subprocess.run(
        [stage['python'], '-B', str(stage['control']), command, *arguments],
        cwd=stage['root'], stdin=subprocess.DEVNULL, capture_output=True, text=True,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1'),
        timeout=timeout)
    if result.returncode:
        message = (result.stderr or result.stdout or f'exit {result.returncode}').strip()
        raise ChainError(stage['label'] + ' ' + command + ': ' + message[-12000:])
    if result.stdout.strip():
        print(stage['key'] + ': ' + result.stdout.strip(), flush=True)
    return result


MMR_VERIFY_SCRIPT = r'''
import hashlib,json,os,sys
from collections import Counter
from pathlib import Path
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
from supplement.plan import build_tasks
from supplement.state import CAMPAIGN,canonical,digest,inside,kernel_lock,read,validate_result
run=root/'runs'/CAMPAIGN
fd=kernel_lock(run/'worker.lock')
if fd is None:
    print(json.dumps({'status':'BUSY'}));raise SystemExit(75)
try:
    tasks=build_tasks()
    if CAMPAIGN!='2RACE_RIAL_MMR_TJL_SUPP2250_R1' or len(tasks)!=2250 or len({t['task_id'] for t in tasks})!=2250:
        raise ValueError('MMR frozen task identity/count mismatch')
    encoded=b''.join(canonical(t)+b'\n' for t in tasks)
    if (run/'tasks.jsonl').read_bytes()!=encoded:
        raise ValueError('MMR run manifest differs from its original task/seed builder')
    info=read(run/'run.json')
    if info.get('campaign')!=CAMPAIGN or info.get('total')!=2250:
        raise ValueError('MMR run identity/count mismatch')
    progress=read(run/'progress.json')
    if progress.get('status')!='COMPLETE' or progress.get('completed')!=2250:
        raise ValueError('MMR coordinator/export has not completed successfully')
    counts=Counter();high=0;evidence=hashlib.sha256()
    for task in tasks:
        tid=task['task_id'];marker=read(run/'commits'/(tid+'.json'))
        expected='results/'+tid+'.json'
        if marker.get('status')!='SUCCESS' or marker.get('campaign')!=CAMPAIGN or marker.get('task_id')!=tid or marker.get('result')!=expected:
            raise ValueError('Invalid MMR commit: '+tid)
        path=inside(run,expected);actual=digest(path)
        if actual!=marker.get('result_sha256'):
            raise ValueError('MMR committed result hash differs: '+tid)
        result=read(path);validate_result(result,task)
        counts[task['config_id']]+=1
        high+=int(5*result['steps_count']<8*result['attacked_step']<7*result['steps_count'])
        evidence.update((tid+' '+actual+'\n').encode())
    if len(counts)!=9 or set(counts.values())!={250}:
        raise ValueError('MMR complete configuration counts differ')
    exported=read(run/'exports/EXPORT.json')
    if not (exported.get('campaign')==CAMPAIGN and exported.get('status')=='COMPLETE'
        and exported.get('completed')==exported.get('total')==2250
        and exported.get('completed_configurations')==exported.get('registered_configurations')==9):
        raise ValueError('MMR final export is incomplete')
    if exported.get('high_bin_075')!=high:
        raise ValueError('MMR export high-bin count differs from committed integer counts')
    archive=run/'exports'/(CAMPAIGN+'_RESULTS.zip')
    if not archive.is_file() or archive.stat().st_size==0:
        raise ValueError('MMR final result ZIP is missing')
    print(json.dumps({'status':'COMPLETE','campaign':CAMPAIGN,'completed':2250,'total':2250,
        'completed_configurations':9,'registered_configurations':9,'high_bin_count':high,
        'task_manifest_sha256':hashlib.sha256(encoded).hexdigest(),
        'committed_results_digest':evidence.hexdigest(),'export_zip':str(archive),
        'source_files_modified':False},sort_keys=True))
finally:
    os.close(fd)
'''


def _validate_export_file(stage):
    metadata = read(stage['run'] / 'exports' / 'EXPORT.json')
    if not (metadata.get('status') == 'COMPLETE' and
            metadata.get('completed') == metadata.get('total') == stage['total'] and
            metadata.get('completed_configurations') ==
            metadata.get('registered_configurations') == stage['configurations']):
        raise ChainError(stage['label'] + ' final export metadata is incomplete')
    archive = stage['run'] / 'exports' / (stage['campaign'] + '_RESULTS.zip')
    if not archive.is_file() or archive.stat().st_size == 0:
        raise ChainError(stage['label'] + ' final result ZIP is missing')
    try:
        with zipfile.ZipFile(archive) as package:
            metadata_name = 'exports/EXPORT.json'
            if package.namelist().count(metadata_name) != 1:
                raise ValueError('Result ZIP must contain exactly one exports/EXPORT.json')
            if package.getinfo(metadata_name).file_size > 1024 * 1024:
                raise ValueError('Unexpected result export metadata size')
            embedded = json.loads(package.read(metadata_name).decode('utf-8-sig'))
            for key in ('status', 'completed', 'total', 'completed_configurations', 'registered_configurations'):
                if embedded.get(key) != metadata.get(key):
                    raise ValueError('Result ZIP/export metadata mismatch: ' + key)
    except (OSError, ValueError, zipfile.BadZipFile, KeyError) as error:
        raise ChainError(stage['label'] + ' result ZIP is incomplete: ' + str(error)) from error
    return archive


def verify_stage(stage):
    if stage['key'] == 'mmr':
        arguments = [stage['python'], '-B', '-c', MMR_VERIFY_SCRIPT, str(stage['root'])]
    else:
        arguments = [stage['python'], '-B', str(stage['control']), 'verify', '--json']
    result = subprocess.run(arguments, cwd=stage['root'], stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, timeout=300,
                            env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
    try:
        proof = json.loads(result.stdout)
    except (ValueError, TypeError):
        proof = None
    if result.returncode == 75 or (isinstance(proof, dict) and
                                  proof.get('status') in ('BUSY', 'RUNNING', 'STARTING', 'EXPORTING')):
        raise StageBusy(stage['label'] + ' is still active')
    if result.returncode or not isinstance(proof, dict):
        detail = (result.stderr or result.stdout or f'exit {result.returncode}').strip()
        raise ChainError(stage['label'] + ' completion verification failed: ' + detail[-12000:])
    if not (proof.get('status') == 'COMPLETE' and
            proof.get('completed') == proof.get('total') == stage['total'] and
            proof.get('completed_configurations') ==
            proof.get('registered_configurations') == stage['configurations']):
        raise ChainError(stage['label'] + ' completion proof has incomplete counts')
    proof['export_zip'] = str(_validate_export_file(stage))
    return proof


def stop_requested():
    return (RUN / 'STOP.json').is_file()


def drive_stage(conf, stage):
    snapshot = stage_snapshot(stage)
    if snapshot['status'] == 'READ_ERROR':
        raise ChainError(stage['label'] + ' progress cannot be read: ' + str(snapshot.get('error')))
    if stop_requested():
        return None
    attached_active = snapshot['active']
    launched_at = None
    if not snapshot['active'] and snapshot['status'] != 'COMPLETE':
        update(conf, 'RUNNING', stage['key'], transition='STARTING_STAGE', error=None)
        if stop_requested():
            return None

        stage_command(stage, 'resume', '--detach')
        launched_at = time.monotonic()
    stop_sent = False
    while True:
        snapshot = stage_snapshot(stage)
        update(conf, 'RUNNING', stage['key'], transition='WAITING_FOR_STAGE', error=None)
        if snapshot['status'] == 'READ_ERROR':
            raise ChainError(stage['label'] + ' progress cannot be read: ' + str(snapshot.get('error')))
        if stop_requested():
            if snapshot['active'] and not stop_sent:
                stage_command(stage, 'stop')
                stop_sent = True
            if not snapshot['active']:
                if snapshot['status'] == 'FAILED':
                    raise ChainError(stage['label'] + ' failed while stopping: ' +
                                     str((snapshot.get('error') or {}).get('message', '')))
                return None
            time.sleep(POLL_SECONDS)
            continue
        if not snapshot['active']:
            if snapshot['status'] == 'COMPLETE':
                update(conf, 'RUNNING', stage['key'], transition='VERIFYING_COMPLETION', error=None)
                try:
                    proof = verify_stage(stage)
                except StageBusy:
                    time.sleep(POLL_SECONDS)
                    continue
                atomic(RUN / (stage['key'].upper() + '_COMPLETE.json'),
                       dict(proof, verified_utc=utc()))
                return proof
            if snapshot['status'] == 'FAILED':
                raise ChainError(stage['label'] + ' failed: ' +
                                 str((snapshot.get('error') or {}).get('message', 'See stage progress/log')))
            if snapshot['status'] == 'STOPPED':
                return None
            if (attached_active and launched_at is None and
                    snapshot['status'] == 'INTERRUPTED'):


                if stop_requested():
                    return None
                stage_command(stage, 'resume', '--detach')
                launched_at = time.monotonic()
                continue
            if (launched_at is not None and snapshot['recorded_status'] == 'STARTING'
                    and time.monotonic() - launched_at < START_GRACE_SECONDS):
                time.sleep(POLL_SECONDS)
                continue
            raise ChainError(stage['label'] + ' has no live coordinator/worker (' +
                             snapshot['status'] + '); use RESUME_ALL.sh after resolving the interruption')
        time.sleep(POLL_SECONDS)


def export_bundle(conf, proofs=None):
    stage_list = stages(conf)
    proofs = proofs or {stage['key']: verify_stage(stage) for stage in stage_list}
    held = []
    temporary = None
    try:

        for stage in stage_list:
            fd = kernel_lock(stage['run'] / 'worker.lock')
            if fd is None:
                raise StageBusy(stage['label'] + ' is active; final bundle was not replaced')
            held.append(fd)
        archives = [(stage, _validate_export_file(stage)) for stage in stage_list]
        out = RUN / 'exports'
        out.mkdir(parents=True, exist_ok=True)
        destination = out / (CAMPAIGN + '_RESULTS.zip')
        fd, temporary = tempfile.mkstemp(prefix='.chain_export_', suffix='.zip', dir=out)
        os.close(fd)
        manifest = dict(campaign=CAMPAIGN, status='COMPLETE', completed=TOTAL, total=TOTAL,
                        exported_utc=utc(), historical_mmr_episodes_in_queue=0,
                        contents=[], completion_proofs=proofs)
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            for stage, source in archives:
                name = stage['key'].upper() + '/' + source.name
                checksum = hashlib.sha256()
                size = 0
                with source.open('rb') as stream, archive.open(name, 'w', force_zip64=True) as member:
                    while True:
                        chunk = stream.read(1024 * 1024)
                        if not chunk:
                            break
                        member.write(chunk)
                        checksum.update(chunk)
                        size += len(chunk)
                manifest['contents'].append(dict(stage=stage['key'], member=name,
                    source=str(source), bytes=size, sha256=checksum.hexdigest(),
                    completed=stage['total'], total=stage['total']))
            archive.writestr('CHAIN_EXPORT.json', json.dumps(manifest, ensure_ascii=False,
                              sort_keys=True, indent=2, allow_nan=False) + '\n')
        with open(temporary, 'rb') as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        temporary = None
        sync_dir(out)
        atomic(out / 'CHAIN_EXPORT.json', manifest)
        return destination
    finally:
        for fd in reversed(held):
            os.close(fd)
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def driver(fd):
    conf = None
    active_stage = None
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    def boundary_stop(*_):
        atomic(RUN / 'STOP.json', dict(reason='outer_driver_signal', utc=utc()))
    signal.signal(signal.SIGTERM, boundary_stop)
    signal.signal(signal.SIGINT, boundary_stop)
    try:
        conf = settings()
        freeze_chain(conf)
        atomic(RUN / 'owner.json', dict(driver=process_identity(os.getpid()), started_utc=utc()))
        proofs = {}
        for stage in stages(conf):
            active_stage = stage['key']
            if stop_requested():
                update(conf, 'STOPPED', active_stage, error=None)
                return 0
            proof = drive_stage(conf, stage)
            if proof is None or stop_requested():
                update(conf, 'STOPPED', active_stage, error=None)
                return 0
            proofs[stage['key']] = proof
        if stop_requested():
            update(conf, 'STOPPED', None, error=None)
            return 0
        update(conf, 'EXPORTING', None, transition='PACKAGING_STAGE_RESULTS', error=None)
        destination = export_bundle(conf, proofs)
        update(conf, 'COMPLETE', None, transition='COMPLETE', error=None, export_file=str(destination))
        print('Combined results: ' + str(destination), flush=True)
        return 0
    except BaseException as error:
        import traceback
        traceback.print_exc()
        detail = dict(type=type(error).__name__, message=str(error), utc=utc())
        if conf is not None:
            try:
                update(conf, 'FAILED', active_stage, error=detail)
            except BaseException:
                atomic(RUN / 'progress.json', dict(campaign=CAMPAIGN, status='FAILED',
                       active_stage=active_stage, total=TOTAL, error=detail, updated_utc=utc()))
        else:
            atomic(RUN / 'progress.json', dict(campaign=CAMPAIGN, status='FAILED',
                   total=TOTAL, error=detail, updated_utc=utc()))
        return 2
    finally:
        atomic(RUN / 'owner.json', dict(driver=None, finished_utc=utc()))
        os.close(fd)


def start(attach=True):
    conf = settings()
    RUN.mkdir(parents=True, exist_ok=True)
    fd = kernel_lock(RUN / 'chain.worker.lock')
    if fd is None:
        print('统一队列已在运行，继续显示当前进度。', flush=True)
    else:
        try:
            owner = read(RUN / 'owner.json') if (RUN / 'owner.json').is_file() else {}
            if is_live(owner.get('driver')):
                raise ChainError('An existing outer driver is still active')
            freeze_chain(conf)
            stop = RUN / 'STOP.json'
            if stop.exists():
                history = RUN / 'stop_history'
                history.mkdir(exist_ok=True)
                os.replace(stop, history / (str(time.time_ns()) + '.json'))
            update(conf, 'STARTING', None, error=None)
            with (RUN / 'driver.log').open('ab', buffering=0) as log:
                child = subprocess.Popen(
                    [sys.executable, '-B', str(ROOT / 'chain.py'), '_driver', '--lock-fd', str(fd)],
                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                    start_new_session=True, pass_fds=(fd,),
                    env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1'))
            print(f'统一队列已启动/恢复，后台 PID {child.pid}；MMR 2250 后接 EDGE PA-AD 750。', flush=True)
        finally:
            os.close(fd)
    if attach:
        monitor()


def request_stop():
    conf = settings()
    atomic(RUN / 'STOP.json', dict(reason='user_boundary_stop', utc=utc()))


    for stage in stages(conf):
        if stage_snapshot(stage)['active']:
            stage_command(stage, 'stop')
    print('已请求停止；当前回合完整提交后退出，并阻止启动下一阶段。', flush=True)


def export_results():
    conf = settings()
    fd = kernel_lock(RUN / 'chain.worker.lock')
    if fd is None:
        raise ChainError('统一队列仍在运行；全部完成后会自动打包两阶段结果。')
    try:
        destination = export_bundle(conf)
        update(conf, 'COMPLETE', None, transition='COMPLETE', error=None, export_file=str(destination))
        print(destination, flush=True)
        return destination
    finally:
        os.close(fd)


def _clip_terminal(text, columns):
    parts, used = [], 0
    for char in str(text).replace('\r', ' ').replace('\n', ' '):
        if ord(char) < 32 or ord(char) == 127:
            continue
        width = 0 if unicodedata.combining(char) else 2 if unicodedata.east_asian_width(char) in ('W', 'F') else 1
        if used + width > max(1, columns - 1):
            break
        parts.append(char)
        used += width
    return ''.join(parts)


def monitor_snapshot(conf):
    path = RUN / 'progress.json'
    row = read(path) if path.is_file() else {}
    owner = read(RUN / 'owner.json') if (RUN / 'owner.json').is_file() else {}
    status = row.get('status', 'NOT_STARTED')
    busy = lock_busy(RUN / 'chain.worker.lock') or is_live(owner.get('driver'))
    if status in ('RUNNING', 'EXPORTING', 'STARTING') and not busy:
        status = 'INTERRUPTED'
    snapshots = {stage['key']: stage_snapshot(stage) for stage in stages(conf)}
    row = dict(row, status=status, stages=snapshots,
               completed=sum(safe_count(item.get('completed')) for item in snapshots.values()), total=TOTAL)
    return row


def monitor_lines(row):
    phase = row.get('active_stage')
    group = row.get('stages') or {}
    mmr, edge = group.get('mmr', {}), group.get('edge', {})
    mmr_models = mmr.get('high_bin_by_model') or {}
    edge_loads = edge.get('by_load') or {}
    planned_loads = edge.get('planned_by_load') or {'0.375': 250, '0.5': 250, '0.75': 250}
    edge_status = edge.get('status', 'NOT_STARTED')
    if edge_status == 'NOT_STARTED':
        edge_status = 'QUEUED（等待 MMR 完成）'
    active = mmr if phase == 'mmr' else edge if phase == 'edge' else {}
    task = active.get('current') or {}
    lines = [
        'MMR 交通补充 → FULL EDGE PA-AD 补充（GPU0）',
        f'整体状态: {row.get("status", "NOT_STARTED")}  已完成: {row.get("completed", 0)}/{TOTAL}',
        f'阶段1 MMR: {mmr.get("status", "NOT_STARTED")}  已完成 {mmr.get("completed", 0)}/2250',
        f'  b=0.75 累计: {mmr.get("high_bin_count", 0)}  ' +
        '  '.join(f'm{i}={mmr_models.get(f"model_{i}", 0)}' for i in range(3)),
        f'阶段2 EDGE PA-AD: {edge_status}  已完成 {edge.get("completed", 0)}/750',
        '  分负载完成: ' + '  '.join(
            f'{float(load):g}: {edge_loads.get(load, 0)}/{planned_loads.get(load, 250)}'
            for load in ('0.375', '0.5', '0.75')),
    ]
    if task:
        if phase == 'mmr':
            lines.append(f'当前配置: MMR {task.get("model_id", "—")}/{task.get("threshold_id", "—")} '
                         f'phi={task.get("phi", "—")}  配置完成 {active.get("config_done", 0)}/250')
        elif phase == 'edge':
            lines.append(f'当前配置: EDGE seed={task.get("victim_seed", "—")} '
                         f'load={task.get("load", "—")} b={task.get("b", "—")}  '
                         f'配置完成 {active.get("config_done", 0)}/50')
        lines.append(f'当前配置回合: {safe_count(task.get("episode_index")) + 1}  '
                     f'环境步: {active.get("step", 0)}/{active.get("total_steps") or (60 if phase == "mmr" else 1000)}  '
                     f'执行阶段: {active.get("stage", "—")}')
    elif row.get('transition'):
        lines.append('调度阶段: ' + str(row['transition']))
    lines.append('最近更新: ' + str(active.get('updated_utc') or row.get('updated_utc', '—')))
    if row.get('status') == 'FAILED':
        lines.append('错误: ' + str((row.get('error') or {}).get('message', 'See DIAGNOSE.sh')))
    elif row.get('status') == 'INTERRUPTED':
        lines.append('外层调度已中断；执行 RESUME_ALL.sh 会接续已有进度和活跃子阶段。')
    elif row.get('status') == 'COMPLETE':
        lines.append('两阶段及统一打包完成；可执行 EXPORT_ALL.sh 再次生成统一结果包。')
    elif stop_requested():
        lines.append('停止已请求：等待当前回合完整提交，不启动下一阶段。')
    lines.append('每5秒原位刷新；Ctrl+C 只退出监控，后台队列继续。')
    return lines


def monitor(once=False):
    conf = settings()
    once = bool(once or not sys.stdout.isatty())
    alternate = not once
    final = None
    if alternate:


        sys.stdout.write('\033[3J\033[2J\033[H\033[?1049h\033[?25l\033[3J')
        sys.stdout.flush()
    try:
        while True:
            row = monitor_snapshot(conf)
            final = (row['status'], row['completed'])
            lines = monitor_lines(row)
            if alternate:
                size = shutil.get_terminal_size((110, 24))
                lines = [_clip_terminal(line, size.columns) for line in lines[:max(1, size.lines - 1)]]
                sys.stdout.write('\033[H\033[2J\033[3J' + '\n'.join(lines))
                sys.stdout.flush()
            else:
                print('\n'.join(lines), flush=True)
            if once or row['status'] in ('COMPLETE', 'FAILED', 'STOPPED', 'INTERRUPTED', 'NOT_STARTED'):
                break
            time.sleep(5)
    except KeyboardInterrupt:
        pass
    finally:
        if alternate:
            sys.stdout.write('\033[?25h\033[?1049l')
            sys.stdout.flush()
            if final:
                print(f'统一队列状态 {final[0]}，已完成 {final[1]}/{TOTAL}。退出监控不停止后台实验。')


def tail_text(path, size=30000):
    path = Path(path)
    if not path.is_file():
        return None
    with path.open('rb') as stream:
        stream.seek(max(0, path.stat().st_size - size))
        return stream.read().decode('utf-8', errors='replace')


def diagnose():
    conf = settings()
    RUN.mkdir(parents=True, exist_ok=True)
    parts = [CAMPAIGN, 'UTC: ' + utc()]
    paths = [ROOT / 'runtime_settings.json', RUN / 'PLAN.json', RUN / 'progress.json',
             RUN / 'owner.json', RUN / 'driver.log']
    for stage in stages(conf):
        paths += [stage['run'] / name for name in ('progress.json', 'owner.json', 'launcher.log')]
        progress = stage['run'] / 'progress.json'
        try:
            row = read(progress) if progress.is_file() else {}
            if row.get('attempt_dir'):
                attempt = Path(row['attempt_dir']).resolve()
                attempt.relative_to(stage['run'].resolve())
                paths += [attempt / name for name in ('error.json', 'worker.log', 'request.json')]
        except (OSError, ValueError):
            pass
    for path in paths:
        text = tail_text(path)
        if text is not None:
            parts += ['\nFILE: ' + str(path), text]
    destination = RUN / 'DIAGNOSTIC.txt'
    destination.write_text('\n'.join(parts) + '\n', encoding='utf-8-sig')
    print(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('start', 'resume', 'monitor', 'stop', 'export',
                                            'diagnose', '_driver'))
    parser.add_argument('--detach', action='store_true')
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--lock-fd', type=int)
    args = parser.parse_args()
    if args.command in ('start', 'resume'):
        start(attach=not args.detach)
    elif args.command == 'monitor':
        monitor(args.once)
    elif args.command == 'stop':
        request_stop()
    elif args.command == 'export':
        export_results()
    elif args.command == 'diagnose':
        diagnose()
    elif args.lock_fd is not None:
        return driver(args.lock_fd)
    else:
        raise ChainError('The driver requires its inherited outer queue lock')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ChainError, OSError, ValueError) as error:
        print(type(error).__name__ + ': ' + str(error), file=sys.stderr)
        raise SystemExit(2)
