from __future__ import annotations
import argparse
import faulthandler
import os
from pathlib import Path
import signal
import sys
import time
import traceback
from supplement.state import (CAMPAIGN, GPU_UUID, atomic, read, utc,
                              inside, validate_result)


def execute_request(request):
    task = request['task']
    run = Path(request['run_root']).resolve()
    out = inside(run, request['attempt_dir'])
    _fault_stream = (out/'python_faulthandler.log').open('a', buffering=1)
    faulthandler.enable(file=_fault_stream, all_threads=True)
    if hasattr(signal, 'SIGUSR2'):
        try:
            faulthandler.register(signal.SIGUSR2, file=_fault_stream, all_threads=True, chain=False)
        except (RuntimeError, OSError, ValueError):
            pass
    atomic(out/'runtime_identity.json', dict(
        pid=os.getpid(), ppid=os.getppid(), executable=sys.executable,
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        tmc_gpu_uuid=os.environ.get('TMC_GPU_UUID'),
        python_faulthandler=True, recorded_utc=utc()))
    if task['campaign'] != CAMPAIGN or read(run/'run.json')['campaign'] != CAMPAIGN:
        raise ValueError('Wrong supplemental campaign')
    if out.parent != run/'attempts'/task['task_id']:
        raise ValueError('Attempt does not belong to this task')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != GPU_UUID:
        raise ValueError('Worker CUDA UUID does not match coordinator-bound GPU UUID')
    paths = {k:Path(v) for k,v in request['paths'].items()}
    package = paths['package_root']
    environment = task['environment']
    name = 'full' if environment == 'edge' else 'legacy' if environment == 'leo' else 'obs'
    resource = paths['full_root' if name == 'full' else 'legacy_root' if name == 'legacy' else 'obs_root']
    sys.path[:0] = [str(package/'native'/name/'src'), str(package/'native'/name), str(package)]
    sys.path.append(str(resource))
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    def stop_at_boundary(*_):
        atomic(run/'STOP.json', dict(reason='own_worker_signal', utc=utc()))
    signal.signal(signal.SIGTERM, stop_at_boundary)
    start = time.monotonic()
    state = dict(task=task, task_id=task['task_id'], random_seed=task['random_seed'],
        initial_id=task['initial_id'], fixture=False, attempt=request['attempt'],
        status='RUNNING', campaign=CAMPAIGN, started_utc=utc(), observed_costs={})
    atomic(out/'attempt.json', state)
    last_write = 0.

    def progress(step=0, costs=None, **fields):
        nonlocal last_write
        now = time.monotonic()
        total = fields.get('total_steps', fields.get('total_cycles', task.get('resolved',{}).get('H')))
        if now - last_write < 5 and step != total:
            return
        observed = dict(costs or {})
        observed.update(fields)
        atomic(out/'step_progress.json', dict(task_id=task['task_id'],
            cycle_completed=step, total_cycles=total,
            stage=observed.get('stage', task['phase']), observed_costs=observed,
            elapsed_seconds=now-start, updated_utc=utc()))
        last_write = now

    try:
        if environment == 'edge':
            from supplement.edge import execute
        elif environment == 'leo':
            from supplement.leo import execute
        else:
            from supplement.baseline import execute
        backend = execute(task, run, out, paths, progress)
        result = dict(backend, task=task, task_id=task['task_id'],
            attempt=request['attempt'], completed_utc=utc(), campaign=CAMPAIGN,
            worker_elapsed_seconds=time.monotonic()-start)
        for key in ('scope','environment','phase','method','config_id'):
            result.setdefault(key, task.get(key))

        evidence = []
        for rel in result.get('evidence_files', []):
            p = Path(rel)
            if p.is_absolute():
                p = inside(run,p)
            elif (run/p).is_file():
                p = inside(run,p)
            else:
                p = inside(run,out/p)
            if not p.is_file():
                raise FileNotFoundError('Declared completion evidence: '+str(p))
            with p.open('rb') as stream:
                os.fsync(stream.fileno())
            evidence.append(p.relative_to(run).as_posix())
        result['evidence_files'] = evidence
        validate_result(result, task)
        atomic(out/'complete.json',result)
        state.update(status='COMPLETE',finished_utc=utc(),wall_seconds=time.monotonic()-start)
        atomic(out/'attempt.json',state)
        return 0
    except BaseException as error:
        payload = dict(task_id=task['task_id'],type=type(error).__name__,
            message=str(error),utc=utc(),traceback=traceback.format_exc())
        atomic(out/'error.json',payload)
        if not (out/'complete.json').exists():
            state.update(status='FAILED',error=str(error),wall_seconds=time.monotonic()-start)
            atomic(out/'attempt.json',state)
        traceback.print_exc()
        return 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request',required=True)
    return execute_request(read(parser.parse_args().request))


if __name__ == '__main__':
    raise SystemExit(main())
