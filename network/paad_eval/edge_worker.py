from __future__ import annotations

import argparse
import faulthandler
import os
from pathlib import Path
import signal
import sys
import time
import traceback
from edge_supplement.state import (CAMPAIGN, GPU_UUID, atomic, read, utc, inside,
                                   sync_dir, validate_result, validate_artifacts)
from edge_supplement.plan import validate_task

ROOT = Path(__file__).resolve().parent


def execute_request(request):
    task = request['task']
    validate_task(task)
    run = Path(request['run_root']).resolve()
    attempt = inside(run, request['attempt_dir'])
    if attempt.parent != run / 'attempts' / task['task_id']:
        raise ValueError('Attempt directory does not belong to the registered task')
    conf = read(ROOT / 'runtime_settings.json')
    record = read(run / 'run.json')
    if record['campaign'] != CAMPAIGN:
        raise ValueError('Wrong evaluation campaign')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != GPU_UUID or conf['gpu_uuid'] != GPU_UUID:
        raise ValueError('Worker is not bound to the recorded physical GPU0 UUID')
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    def stop_at_boundary(*_):
        atomic(run / 'STOP.json', dict(reason='worker_signal', utc=utc()))

    signal.signal(signal.SIGTERM, stop_at_boundary)
    start = time.monotonic()
    state = dict(campaign=CAMPAIGN, task=task, task_id=task['task_id'],
                 status='RUNNING', attempt=request['attempt'], started_utc=utc())
    atomic(attempt / 'attempt.json', state)
    atomic(attempt / 'runtime_identity.json', dict(pid=os.getpid(), ppid=os.getppid(),
           executable=sys.executable, cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
           process_device='cuda:0', gpu_physical_index=0, recorded_utc=utc()))
    previous_progress = [0.0, None]

    def progress(stage, step, total):
        now = time.monotonic()
        if now - previous_progress[0] < 1 and step not in (0, total):
            return
        atomic(attempt / 'step_progress.json', dict(task_id=task['task_id'],
               stage=stage, step=int(step), total_steps=int(total), updated_utc=utc()))
        previous_progress[:] = [now, stage]

    with (attempt / 'python_faulthandler.log').open('a', buffering=1) as fault_stream:
        faulthandler.enable(file=fault_stream, all_threads=True)
        if hasattr(signal, 'SIGUSR2'):
            faulthandler.register(signal.SIGUSR2, file=fault_stream, all_threads=True, chain=False)
        try:
            progress('LOADING_FROZEN_MODELS', 0, 1000)
            from edge_supplement.backend import execute
            result = dict(execute(task, conf, run, attempt, progress))
            result.update(task=task, task_id=task['task_id'], campaign=CAMPAIGN,
                          attempt=request['attempt'], completed_utc=utc(), budget_B=500,
                          worker_elapsed_seconds=time.monotonic() - start,
                          asset_manifest_sha256=record['asset_manifest_sha256'],
                          asset_source_run=conf['full_run_root'],
                          frozen_asset_binding=conf['assets'][str(task['victim_seed'])])
            for key in ('config_id', 'environment', 'method', 'phase', 'load', 'b',
                        'victim_seed', 'episode_index', 'random_seed'):
                result[key] = task[key]
            validate_result(result, task)
            evidence_paths = validate_artifacts(run, result)

            for path in evidence_paths + [attempt / 'backend_receipt.json', attempt / 'cost.json', attempt / 'costs.json']:
                if path.is_file():
                    with path.open('rb') as stream:
                        os.fsync(stream.fileno())
            sync_dir(attempt)
            atomic(attempt / 'complete.json', result)
            state.update(status='COMPLETE', finished_utc=utc(), wall_seconds=time.monotonic() - start)
            atomic(attempt / 'attempt.json', state)
            return 0
        except BaseException as error:
            atomic(attempt / 'error.json', dict(task_id=task['task_id'], type=type(error).__name__,
                   message=str(error), utc=utc(), traceback=traceback.format_exc()))
            state.update(status='FAILED', error=str(error), wall_seconds=time.monotonic() - start)
            atomic(attempt / 'attempt.json', state)
            traceback.print_exc()
            return 2
        finally:
            if hasattr(signal, 'SIGUSR2'):
                faulthandler.unregister(signal.SIGUSR2)
            faulthandler.disable()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True)
    raise SystemExit(execute_request(read(parser.parse_args().request)))
