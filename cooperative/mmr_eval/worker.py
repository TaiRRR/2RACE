import argparse
import os
from pathlib import Path
import signal
import sys
import time
import traceback
from supplement.state import CAMPAIGN, GPU_UUID, atomic, read, utc, inside, validate_result


def execute_request(request):
    task = request['task']
    run = Path(request['run_root']).resolve()
    out = inside(run, request['attempt_dir'])
    if task['campaign'] != CAMPAIGN or read(run / 'run.json')['campaign'] != CAMPAIGN:
        raise ValueError('Wrong MMR supplement campaign')
    if out.parent != run / 'attempts' / task['task_id']:
        raise ValueError('Attempt directory does not belong to this task')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != GPU_UUID:
        raise ValueError('Worker must use the recorded physical GPU0 binding')
    paths = {k: Path(v) for k, v in request['paths'].items()}
    sys.path[:0] = [str(paths['package_root'] / 'native/obs/src'), str(paths['package_root'])]
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    def boundary_stop(*_):
        atomic(run / 'STOP.json', dict(reason='worker_signal', utc=utc()))
    signal.signal(signal.SIGTERM, boundary_stop)
    start = time.monotonic()
    state = dict(task=task, task_id=task['task_id'], attempt=request['attempt'],
                 status='RUNNING', campaign=CAMPAIGN, started_utc=utc())
    atomic(out / 'attempt.json', state)

    def progress(step=0, total_steps=None, **_):
        atomic(out / 'step_progress.json', dict(task_id=task['task_id'], step=step,
               total_steps=total_steps or task['horizon'], updated_utc=utc()))
    try:
        from supplement.baseline import execute
        result = dict(execute(task, run, out, paths, progress), campaign=CAMPAIGN,
                      attempt=request['attempt'], worker_elapsed_seconds=time.monotonic() - start)
        for key in ('scope', 'environment', 'phase', 'method', 'config_id'):
            result.setdefault(key, task[key])
        validate_result(result, task)
        atomic(out / 'complete.json', result)
        state.update(status='COMPLETE', finished_utc=utc(), wall_seconds=time.monotonic() - start)
        atomic(out / 'attempt.json', state)
        return 0
    except BaseException as error:
        atomic(out / 'error.json', dict(task_id=task['task_id'], type=type(error).__name__,
               message=str(error), utc=utc(), traceback=traceback.format_exc()))
        state.update(status='FAILED', error=str(error), wall_seconds=time.monotonic() - start)
        atomic(out / 'attempt.json', state)
        traceback.print_exc()
        return 2


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True)
    raise SystemExit(execute_request(read(parser.parse_args().request)))
