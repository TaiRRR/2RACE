from __future__ import annotations
import datetime
import json
import os
from pathlib import Path
import sys


def report(task, attempt_dir, stage, *, cycle_completed=None, total_cycles=None):
    if task.get('environment') not in ('leo','edge'):
        return
    leo=task['environment']=='leo'
    row = dict(schema='LEO_STEP_PROGRESS_V1' if leo else 'TMC_STEP_PROGRESS_V1', task_id=task['task_id'],
        phase=task['phase'], episode_index=task.get('episode_index'),
        cycle_completed=cycle_completed, total_cycles=total_cycles,
        stage=stage, updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        pid=os.getpid())
    path = Path(attempt_dir) / ('leo_step_progress.json' if leo else 'step_progress.json')
    temporary = path.with_name(path.name + '.pending.' + str(os.getpid()))
    try:
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(row, stream, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
        os.replace(temporary, path)
    except OSError as exc:

        print('LEO_STEP_PROGRESS_UNAVAILABLE: ' + str(exc), file=sys.stderr, flush=True)
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
