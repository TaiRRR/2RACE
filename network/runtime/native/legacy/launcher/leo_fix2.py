from __future__ import annotations
import math
import os
import time
import sys
from pathlib import Path
from .common import ROOT, RELEASE_ID, atomic_json, read_json, read_jsonl, inside, now

REVISION = 'RTX3090_SERVER_LEO_RUNTIME_FIX2'
RUN_ID = 'R2_FIX1_2026-10-16T08-46-12.504156_00-00'
TASK_ID = 'tmc-leo-train_victim-s0-e000'
ATTEMPT = 'attempt_03'
TOTAL_SECONDS = 5400.0
CLEANUP_RESERVE = 5.0
STATE = 'engineering/' + REVISION
DEADLINE_ENV = 'TMC_LEO_TRIAL_DEADLINE_MONOTONIC'
TRIAL_ENV = 'TMC_LEO_FIX2_TRIAL'


def scientific(task):
    return {k:v for k,v in task.items() if k not in ('device_binding','calibration_checkpoint')}


def exact_task(run_root, task=None):
    root = Path(run_root).resolve()
    if root.name != RUN_ID: raise RuntimeError('FIX2_EXACT_RUN_REQUIRED')
    found = [t for t in read_jsonl(root/'tasks.jsonl') if t.get('task_id') == TASK_ID]
    if len(found) != 1: raise RuntimeError('FIX2_EXACT_FROZEN_TASK_REQUIRED')
    frozen = found[0]
    expected = dict(suite='tmc', environment='leo', phase='train_victim', victim_seed=0,
        episode_index=0, random_seed=11000000, initial_id='train_victim-leo-0-0-0',
        load=.25, profile='compact_train', method='CLEAN', config_id='tmc-leo-train_victim-s0')
    if any(frozen.get(k) != v for k,v in expected.items()): raise RuntimeError('FIX2_TARGET_IDENTITY_MISMATCH')
    if task is not None and scientific(task) != scientific(frozen): raise RuntimeError('FIX2_FROZEN_TASK_CHANGED')
    return frozen


def state_path(root, name): return Path(root)/STATE/name


def boot_id():
    if sys.platform!='linux':return None
    try:return Path('/proc/sys/kernel/random/boot_id').read_text().strip() or None
    except OSError:return None


def measured_elapsed(request):
    current=boot_id()
    if not current or request.get('boot_id')!=current:return None
    value=time.monotonic()-request['started_monotonic']
    return value if math.isfinite(value) and value>=0 else None


def deadline_remaining(*, cleanup=False):
    raw = os.environ.get(DEADLINE_ENV)
    if raw is None: return None
    deadline = float(raw)
    if not math.isfinite(deadline): raise RuntimeError('FIX2_INVALID_ABSOLUTE_DEADLINE')
    remaining = deadline - time.monotonic() - (0 if cleanup else CLEANUP_RESERVE)
    if remaining <= 0: raise TimeoutError('NEEDS_REVIEW: FIX2 total 5400-second deadline exhausted')
    return remaining


def requires_review(task, directory=None, error=None):
    if task.get('environment') != 'leo': return False
    text = (type(error).__name__+': '+str(error or '')).lower()


    if any(s in text for s in ('failed_upstream_software_event', 'leo_qpath_invariant',
            'leo_downlink_qpath_boundary_mismatch',
            'native frozen full-episode invariants failed',
            'training did not complete its full native episode')):
        return True
    if task.get('phase') != 'train_victim':
        return bool(getattr(error, 'needs_review', False) or 'needs_review' in text)
    if getattr(error, 'needs_review', False) or any(s in text for s in
            ('timeout', 'deadline', 'needs_review', 'uncommitted', 'boundaryinvalid', 'rpc_timed_out')):
        return True
    return bool(directory and (Path(directory)/'native_rpc_timeout.json').is_file())


def require_grant(run_root, task, *, starting=False):
    root = Path(run_root).resolve(); exact_task(root, task)
    if not state_path(root,'ATTEMPT_03_GRANT.json').is_file():
        raise RuntimeError('NEEDS_REVIEW: exact once-only attempt03 grant is absent')
    grant = read_json(state_path(root, 'ATTEMPT_03_GRANT.json'))
    required = dict(schema='LEO_FIX2_EXACT_ATTEMPT_GRANT_V1', run_id=RUN_ID, task=scientific(task),
        attempt=ATTEMPT, execution_revision=REVISION, max_additional_attempts=1,
        global_retry_cap_changed=False, user_confirmation='--authorize-attempt-03')
    if any(grant.get(k) != v for k,v in required.items()): raise RuntimeError('FIX2_EXACT_GRANT_INVALID')
    installed=read_json(root.parent.parent/'provenance/patches'/REVISION/'transaction.json')
    if installed.get('status')!='APPLIED_COMPLETE' or installed.get('manifest_digest')!=grant.get('manifest_digest'):
        raise RuntimeError('FIX2_GRANT_INSTALLED_SOURCE_MISMATCH')
    for number in (1,2):
        original=read_json(root/'attempts'/TASK_ID/('attempt_%02d'%number)/'attempt.json')
        if (original.get('status')!='FAILED' or original.get('task_id')!=TASK_ID
                or original.get('random_seed')!=11000000 or original.get('initial_id')!='train_victim-leo-0-0-0'
                or original.get('fixture') is not False or not isinstance(original.get('wall_seconds'),(float,int))
                or original['wall_seconds']<=0):
            raise RuntimeError('FIX2_ORIGINAL_FAILED_ATTEMPT_NOT_PRESERVED')
    transaction = read_json(inside(root, grant['discard_transaction']))
    if (transaction.get('status') != 'APPLIED' or scientific(transaction.get('task',{})) != scientific(task)
            or transaction.get('action') != 'EXPLICIT_DISCARD_UNCOMMITTED_UPDATES_AND_QUARANTINE'):
        raise RuntimeError('FIX2_EXPLICIT_DISCARD_TRANSACTION_REQUIRED')
    if starting:
        if os.environ.get(TRIAL_ENV) != RUN_ID: raise RuntimeError('FIX2_ATTEMPT03_ONLY_CONTROLLED_TRIAL')
        deadline_remaining()
        request = read_json(state_path(root, 'TRIAL_REQUEST.json'))
        if (request.get('task') != scientific(task) or request.get('run_id') != RUN_ID
                or request.get('attempt') != ATTEMPT or request.get('total_seconds') != TOTAL_SECONDS
                or str(request.get('deadline_monotonic')) != os.environ.get(DEADLINE_ENV)):
            raise RuntimeError('FIX2_TRIAL_REQUEST_MISMATCH')
        if request.get('boot_id')!=boot_id():raise RuntimeError('FIX2_TRIAL_REQUEST_BOOT_CHANGED; no deadline renewal')
    return grant


def validate_attempt_name(run_root, task, attempt, *, record=None):
    root = Path(run_root).resolve(); attempt = Path(attempt).resolve()
    if attempt.parent != root/'attempts'/task['task_id']: raise RuntimeError('Attempt path differs from task')
    if task.get('campaign') == '2RACE_NETWORK_SUPPLEMENT_R1':
        import re
        if not re.fullmatch(r'attempt_[0-9]{3,}', attempt.name):
            raise RuntimeError('R1 attempt must use its own monotonic attempt_NNN identifier')
        campaign = read_json(root / 'run.json')
        if campaign.get('campaign') != task['campaign']:
            raise RuntimeError('R1 checkpoint attempt belongs to another campaign')
        record = read_json(attempt / 'attempt.json') if record is None else record
        if any(record.get(key) != task[key] for key in ('task_id', 'random_seed', 'initial_id')):
            raise RuntimeError('R1 attempt identity differs from the registered task')
        return
    if attempt.name in ('attempt_01', 'attempt_02'): return
    if (root.name == RUN_ID and task.get('task_id') == 'tmc-leo-train_victim-s0-e017'
            and attempt.name == 'attempt_03'):
        from tools.leo_qpath_recover import validate_attempt
        return validate_attempt(root, task, attempt, record=record)
    if attempt.name == 'attempt_04':
        from .leo_gpu_trial import validate_attempt
        return validate_attempt(root, task, attempt, record=record)
    if attempt.name != ATTEMPT: raise RuntimeError('NO_ATTEMPT04_OR_GLOBAL_RETRY_EXTENSION')
    grant = require_grant(root, task)
    record = read_json(attempt/'attempt.json') if record is None else record
    if record.get('fix2_grant') != STATE+'/ATTEMPT_03_GRANT.json' or record.get('execution_revision') != REVISION:
        raise RuntimeError('FIX2_ATTEMPT03_RECORD_NOT_BOUND_TO_GRANT')
    if record.get('grant_manifest_digest') != grant['manifest_digest']:
        raise RuntimeError('FIX2_ATTEMPT03_ENGINEERING_BINDING_CHANGED')


def before_begin(run_root, task, prior):
    if task.get('environment') != 'leo': return {}
    if task.get('phase') != 'train_victim':
        for directory in prior:
            row = read_json(directory/'attempt.json')
            if row.get('status') == 'NEEDS_REVIEW' or requires_review(task,directory,row.get('error')):
                raise RuntimeError('NEEDS_REVIEW: rejected LEO native trajectory; no automatic retry allocated')
        return {}
    if (Path(run_root).name == RUN_ID and task.get('task_id') == 'tmc-leo-train_victim-s0-e017'
            and len(prior) >= 2):
        from tools.leo_qpath_recover import before_begin as before_qpath_begin
        return before_qpath_begin(run_root, task, prior)
    if len(prior) == 3 and Path(run_root).name == RUN_ID and task.get('task_id') == TASK_ID:
        from .leo_gpu_trial import before_begin as before_gpu_begin
        return before_gpu_begin(run_root, task, prior)
    if len(prior) == 2 and Path(run_root).name == RUN_ID and task.get('task_id') == TASK_ID:
        grant = require_grant(run_root, task, starting=True)
        if [p.name for p in prior] != ['attempt_01','attempt_02']:
            raise RuntimeError('FIX2_ORIGINAL_ATTEMPT_SET_CHANGED')
        return dict(fix2_grant=STATE+'/ATTEMPT_03_GRANT.json', execution_revision=REVISION,
                    grant_manifest_digest=grant['manifest_digest'])
    for directory in prior:
        row = read_json(directory/'attempt.json')
        if row.get('status') in ('RUNNING','INTERRUPTED','NEEDS_REVIEW') or requires_review(task,directory,row.get('error')):
            raise RuntimeError('NEEDS_REVIEW: incomplete LEO boundary; no automatic retry allocated')
    return {}


def cost_supplement(run_root, *, write=False):
    root=Path(run_root).resolve(); task=exact_task(root)
    directory=root/'attempts'/TASK_ID/'attempt_01'
    timeout=read_json(directory/'native_rpc_timeout.json')
    attempt=read_json(directory/'attempt.json')
    boundary=timeout.get('last_completed_boundary',{})
    if (timeout.get('status')!='NATIVE_RPC_TIMEOUT' or timeout.get('op')!='advance'
            or boundary.get('cycle')!=39 or boundary.get('routing_decisions')!=913314
            or boundary.get('optimizer_updates')!=451439 or attempt.get('task_id')!=TASK_ID
            or attempt.get('random_seed')!=11000000):
        raise RuntimeError('FIX2_ORIGINAL_OBSERVATION_MISMATCH: preserve for new review')
    value=dict(schema='LEO_FAILED_COST_SUPPLEMENT_V1',execution_revision=REVISION,
        run_id=RUN_ID,task_id=TASK_ID,attempt='attempt_01',status='OBSERVED_LOWER_BOUND',
        source=(directory/'native_rpc_timeout.json').relative_to(root).as_posix(),
        observed_utc=timeout.get('observed_utc'),last_completed_boundary=boundary,
        native_routing_decisions_lower_bound=913314,optimizer_updates_lower_bound=451439,
        wall_seconds=attempt.get('wall_seconds'),additional_work_after_observation=None,
        additional_work_status='UNKNOWN; not zero',exact_total_native_cost_known=False,
        original_cost_and_progress_unchanged=True,physical_resume_available=False)
    path=state_path(root,'FAILED_COST_SUPPLEMENT.json')
    if path.exists() and read_json(path)!=value: raise RuntimeError('FIX2_COST_SUPPLEMENT_CONFLICT')
    if write and not path.exists(): atomic_json(path,value)
    return value


def require_resume_allowed(run_root, *, root=ROOT):
    run_root=Path(run_root).resolve()
    if run_root.name == RUN_ID and (Path(root)/'provenance/patches/RTX3090_SERVER_LEO_GPU_FIX3_R1/transaction.json').exists():
        from .leo_gpu_trial import require_resume_allowed as require_gpu_resume
        return require_gpu_resume(run_root, root=root)
    if run_root.name != RUN_ID or not (Path(root)/'provenance/patches'/REVISION/'transaction.json').exists(): return
    report=read_json(state_path(run_root,'LEO_RUNTIME_TRIAL_REPORT.json')) if state_path(run_root,'LEO_RUNTIME_TRIAL_REPORT.json').exists() else {}
    if report.get('status') not in ('TRIAL_COMMITTED','COMPLETE_SAVED_BOUNDARY_RECOVERED') or report.get('cleanup_verified') is not True:
        raise RuntimeError('FIX2_CONTROLLED_TRIAL_REQUIRED: review/recover or run the single authorized episode before normal resume')
    if report.get('status')=='TRIAL_COMMITTED':
        import math
        elapsed=report.get('total_wall_seconds_including_cleanup')
        if (report.get('within_total_deadline') is not True or type(elapsed) not in (int,float)
                or not math.isfinite(elapsed) or not 0<=elapsed<=TOTAL_SECONDS):
            raise RuntimeError('FIX2_TOTAL_TIME_EVIDENCE_REQUIRED: full trial including cleanup must be measured within 5400 seconds')
        evidence=report.get('native_operation_evidence',{})
        if (evidence.get('full_80_advance_and_save_timing') is not True
                or evidence.get('cpu_and_memory_observations_complete') is not True):
            raise RuntimeError('FIX2_PASSIVE_RESOURCE_EVIDENCE_REQUIRED: retain commit and review before normal resume')
    task=exact_task(run_root)
    marker=read_json(run_root/'commits'/(TASK_ID+'.json'))
    result=read_json(inside(run_root,marker['result']))
    if (report.get('task')!=scientific(task) or report.get('result')!=marker['result']
            or marker.get('task_id')!=TASK_ID or marker.get('status')!='SUCCESS'
            or result.get('status')!='SUCCESS' or result.get('physical_episode_completed') is not True
            or scientific(result.get('task',{}))!=scientific(task)):
        raise RuntimeError('FIX2_TRIAL_COMMIT_EVIDENCE_MISMATCH')
    from .engineering import require_train_parity
    require_train_parity(root)
