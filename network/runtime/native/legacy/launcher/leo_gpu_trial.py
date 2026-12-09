from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .common import ROOT, RELEASE_ID, atomic_json, read_json, read_jsonl, inside, now
from .leo_fix2 import (RUN_ID, TASK_ID, exact_task, scientific, boot_id,
                      measured_elapsed, deadline_remaining, DEADLINE_ENV)
from tmc_net.leo_gpu import (REVISION, GPU_UUID, MODE_ENV, STATE as SOURCE_STATE,
                            QUALIFICATION, require_qualification)

STATE = 'engineering/' + REVISION
ATTEMPT = 'attempt_04'
TOTAL_SECONDS = 5400.0
TRIAL_ENV = 'TMC_LEO_GPU_TRIAL'
GRANT = 'ATTEMPT_04_GRANT.json'
REPORT = 'LEO_GPU_TRIAL_REPORT.json'


def state_path(run, name):
    return Path(run) / STATE / name


def fingerprint(path):
    path=Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 2*1024*1024:
        raise RuntimeError('GPU_TRIAL_REQUIRES_BOUNDED_REGULAR_EVIDENCE: ' + str(path))
    data=path.read_bytes()
    return dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))


def original_failures(run):
    run=Path(run);task=exact_task(run); evidence={}
    for index in (1,2,3):
        directory=run/'attempts'/TASK_ID/('attempt_%02d'%index)
        path=directory/'attempt.json'; row=read_json(path)
        if (row.get('status')!='FAILED' or row.get('fixture') is not False
                or any(row.get(k)!=task[k] for k in ('task_id','random_seed','initial_id'))
                or type(row.get('wall_seconds')) not in (int,float) or row['wall_seconds']<=0):
            raise RuntimeError('GPU_TRIAL_ORIGINAL_FAILURE_IDENTITY_CHANGED')
        evidence[path.relative_to(run).as_posix()]=fingerprint(path)
    directory=run/'attempts'/TASK_ID/'attempt_03'
    for name in ('cost.json','leo_result.json','completed_cycles.jsonl',
                 'native_operation_segments.jsonl','native_cleanup.json'):
        path=directory/name;evidence[path.relative_to(run).as_posix()]=fingerprint(path)
    terminal=read_json(directory/'leo_result.json')
    if (terminal.get('status')!='FAILED_UPSTREAM_SOFTWARE_EVENT'
            or terminal.get('training') is not True or terminal.get('time')!=8
            or not terminal.get('engineering_errors')):
        raise RuntimeError('GPU_TRIAL_EXPECTED_FAILED_SIMULATOR_BOUNDARY_CHANGED')
    if any((directory/name).exists() for name in ('result.json','victim_training_receipt.json')):
        raise RuntimeError('GPU_TRIAL_RESULT_OR_SAVED_RECEIPT_REQUIRES_RECOVERY_REVIEW')
    return evidence


def no_complete_boundary(run):
    run=Path(run);task=exact_task(run)
    if (run/'commits'/(TASK_ID+'.json')).exists():
        raise RuntimeError('COMMITTED_IDENTITY_MUST_NOT_START_AGAIN')
    directory=run/'checkpoints/tmc/leo/seed_0'
    if any((directory/name).exists() for name in ('victim_episode_001','victim_episode_001.pending')):
        raise RuntimeError('SAVED_BOUNDARY_REQUIRES_READBACK_REVIEW: never discard to grant a new run')
    return task


def require_discard(run):
    run=Path(run);task=no_complete_boundary(run)
    progress=read_json(run/'checkpoints/tmc/leo/seed_0/victim_progress.json')
    if (progress.get('pending_episode') is not None or progress.get('next_episode')!=0
            or progress.get('checkpoint') is not None):
        raise RuntimeError('EXPLICIT_ATTEMPT03_DISCARD_REQUIRED: review then --confirm-discard-uncommitted')
    relative=progress.get('last_recovery_transaction','')
    expected='checkpoints/tmc/leo/seed_0/recovery_transactions/'+TASK_ID+'__attempt_03.json'
    if relative!=expected:
        raise RuntimeError('EXACT_ATTEMPT03_DISCARD_TRANSACTION_REQUIRED')
    transaction=read_json(inside(run,relative))
    pending=transaction.get('before',{}).get('pending_episode',{})
    if (transaction.get('status')!='APPLIED' or transaction.get('after')!=progress
            or scientific(transaction.get('task',{}))!=scientific(task)
            or pending.get('attempt_dir')!='attempts/'+TASK_ID+'/attempt_03'
            or transaction.get('action')!='EXPLICIT_DISCARD_UNCOMMITTED_UPDATES_AND_QUARANTINE'
            or transaction.get('cost_files_unchanged') is not True):
        raise RuntimeError('EXACT_ATTEMPT03_DISCARD_TRANSACTION_MISMATCH')
    return relative


def require_grant(run, task=None, *, starting=False):
    run=Path(run).resolve();task=exact_task(run,task)
    if not state_path(run,GRANT).is_file():
        raise RuntimeError('GPU_EXACT_ATTEMPT04_GRANT_REQUIRED: no automatic extension of FIX2')
    value=read_json(state_path(run,GRANT))
    expected=dict(schema='LEO_GPU_EXACT_ATTEMPT_GRANT_R1',run_id=RUN_ID,
        task=scientific(task),attempt=ATTEMPT,execution_revision=REVISION,
        max_additional_attempts=1,global_retry_cap_changed=False,
        user_confirmation='--authorize-attempt-04',total_seconds=TOTAL_SECONDS,
        physical_gpu_uuid=GPU_UUID)
    if any(value.get(k)!=v or type(value.get(k)) is not type(v) for k,v in expected.items()):
        raise RuntimeError('GPU_TRIAL_EXACT_GRANT_INVALID')
    source=read_json(run.parent.parent/SOURCE_STATE/'transaction.json')
    if source.get('status')!='APPLIED_COMPLETE' or source.get('manifest_digest')!=value.get('manifest_digest'):
        raise RuntimeError('GPU_TRIAL_GRANTED_SOURCE_CHANGED')
    if value.get('original_failure_evidence')!=original_failures(run):
        raise RuntimeError('GPU_TRIAL_ORIGINAL_FAILURE_EVIDENCE_CHANGED')
    transaction_path=inside(run,value.get('discard_transaction',''))
    transaction=read_json(transaction_path)
    if (transaction.get('status')!='APPLIED'
            or scientific(transaction.get('task',{}))!=scientific(task)
            or fingerprint(transaction_path)!=value.get('discard_transaction_identity')):
        raise RuntimeError('GPU_TRIAL_DISCARD_EVIDENCE_CHANGED')
    if starting:
        if os.environ.get(TRIAL_ENV)!=RUN_ID or os.environ.get(MODE_ENV)!=REVISION:
            raise RuntimeError('GPU_ATTEMPT04_REQUIRES_EXPLICIT_CONTROLLED_TRIAL')
        request=read_json(state_path(run,'TRIAL_REQUEST.json'))
        if (request.get('schema')!='LEO_GPU_TRIAL_REQUEST_R1' or request.get('run_id')!=RUN_ID
                or request.get('task')!=scientific(task) or request.get('attempt')!=ATTEMPT
                or request.get('execution_revision')!=REVISION or request.get('total_seconds')!=TOTAL_SECONDS
                or request.get('grant_identity')!=fingerprint(state_path(run,GRANT))
                or request.get('manifest_digest')!=value['manifest_digest']
                or request.get('boot_id')!=boot_id()
                or str(request.get('deadline_monotonic'))!=os.environ.get(DEADLINE_ENV)
                or type(request.get('started_monotonic')) not in (int,float)
                or not math.isfinite(request['started_monotonic'])
                or type(request.get('deadline_monotonic')) not in (int,float)
                or not math.isfinite(request['deadline_monotonic'])
                or request['deadline_monotonic']!=request['started_monotonic']+TOTAL_SECONDS):
            raise RuntimeError('GPU_TRIAL_REQUEST_OR_DEADLINE_CHANGED: no renewed deadline')
        deadline_remaining()
    return value


def validate_attempt(run, task, directory, *, record=None):
    run=Path(run).resolve();directory=Path(directory).resolve()
    if directory!=run/'attempts'/TASK_ID/ATTEMPT:
        raise RuntimeError('GPU_GRANT_DOES_NOT_EXTEND_OTHER_ATTEMPTS_OR_IDENTITIES')
    grant=require_grant(run,task)
    row=read_json(directory/'attempt.json') if record is None else record
    if (row.get('fix3_grant')!=STATE+'/'+GRANT or row.get('execution_revision')!=REVISION
            or row.get('grant_manifest_digest')!=grant['manifest_digest']
            or row.get('grant_identity')!=fingerprint(state_path(run,GRANT))):
        raise RuntimeError('GPU_ATTEMPT04_NOT_BOUND_TO_ITS_NEW_GRANT')


def before_begin(run, task, prior):
    if [Path(p).name for p in prior]!=['attempt_01','attempt_02','attempt_03']:
        raise RuntimeError('NO_ATTEMPT05_OR_GLOBAL_RETRY_EXTENSION')
    grant=require_grant(run,task,starting=True)
    require_discard(run)
    return dict(fix3_grant=STATE+'/'+GRANT,execution_revision=REVISION,
        grant_manifest_digest=grant['manifest_digest'],grant_identity=fingerprint(state_path(run,GRANT)))


def review(root=ROOT):
    from .process_safety import inspect_workers
    root=Path(root).resolve();run=root/'runs'/RUN_ID;task=exact_task(run)
    processes=inspect_workers(root,run)
    result=dict(schema='LEO_GPU_RETRY_REVIEW_R1',run_id=RUN_ID,task=scientific(task),
        read_only=True,workers=processes,proposed_attempt=ATTEMPT,total_seconds=TOTAL_SECONDS,
        maximum_new_physical_episodes=1,automatic_campaign_resume=False,
        unchanged_global_retry_cap=True,existing_attempts_preserved=True,
        initialization='PINNED_AUTHOR_INITIALIZATION; SAME SEED AND ORIGINAL EPISODE ZERO',
        gpu_qualification_available=(root/QUALIFICATION).is_file())
    if (run/'attempts'/TASK_ID/ATTEMPT).exists():
        result['status']='ATTEMPT04_ALREADY_CONSUMED_NO_NEW_RUN'
    else:
        no_complete_boundary(run)
        result['original_failure_evidence']=original_failures(run)
        try:
            result['discard_transaction']=require_discard(run)
            result['status']='READY_FOR_EXPLICIT_GPU_GRANT' if processes['safe_to_modify'] else 'WORKER_REVIEW_REQUIRED'
        except RuntimeError as exc:
            result.update(status='EXPLICIT_DISCARD_REVIEW_REQUIRED',reason=str(exc))
    report=state_path(run,REPORT)
    if report.is_file():result['trial_report']=read_json(report)
    return result


def authorize(root=ROOT):
    from .launch_guard import LaunchGuard
    from .process_safety import assert_idle
    root=Path(root).resolve();run=root/'runs'/RUN_ID
    with LaunchGuard(root):
        assert_idle(root,run,archive_stale=False)
        if state_path(run,GRANT).is_file():
            require_grant(run)
            return dict(status='GRANT_ALREADY_EXISTS',consumed=(run/'attempts'/TASK_ID/ATTEMPT).exists(),new_physical_episodes=0)
        if (run/'attempts'/TASK_ID/ATTEMPT).exists() or state_path(run,'TRIAL_REQUEST.json').exists():
            raise RuntimeError('GPU_TRIAL_ALREADY_CONSUMED_OR_REQUESTED: no renewal')
        evidence=original_failures(run);discard=require_discard(run);task=exact_task(run)
        qualification=require_qualification(root)
        grant=dict(schema='LEO_GPU_EXACT_ATTEMPT_GRANT_R1',run_id=RUN_ID,task=scientific(task),
            attempt=ATTEMPT,execution_revision=REVISION,max_additional_attempts=1,
            global_retry_cap_changed=False,user_confirmation='--authorize-attempt-04',
            physical_gpu_uuid=GPU_UUID,total_seconds=TOTAL_SECONDS,
            manifest_digest=qualification['execution_manifest_digest'],
            qualification_identity=fingerprint(root/QUALIFICATION),
            discard_transaction=discard,discard_transaction_identity=fingerprint(inside(run,discard)),
            original_failure_evidence=evidence,authorized_utc=now(),
            initialization='PINNED_AUTHOR_INITIALIZATION; original episode0/seed/load; no failed weights reused')
        atomic_json(state_path(run,GRANT),grant)
        return dict(status='EXACT_GPU_ATTEMPT04_AUTHORIZED',grant=STATE+'/'+GRANT,
            new_physical_episodes=0,total_seconds=TOTAL_SECONDS,no_attempt05=True)


def _write_report(run, value):
    path=state_path(run,REPORT)
    if path.exists():
        previous=read_json(path)
        if previous==value:return
        atomic_json(state_path(run,'report_history/'+now().replace(':','-')+'.json'),previous)
    atomic_json(path,value)


def _durable_commit(run, task, directory):
    run=Path(run);directory=Path(directory)
    expected='attempts/'+TASK_ID+'/'+ATTEMPT+'/result.json'
    marker_path=run/'commits'/(TASK_ID+'.json')
    result_path=inside(run,expected)
    if (directory!=result_path.parent or marker_path.is_symlink() or result_path.is_symlink()
            or not marker_path.is_file() or not result_path.is_file()):
        return False
    marker=read_json(marker_path);result=read_json(result_path)
    if (marker.get('task_id')!=TASK_ID or marker.get('status')!='SUCCESS'
            or marker.get('result')!=expected or result.get('task_id')!=TASK_ID
            or result.get('status')!='SUCCESS' or result.get('fixture') is not False
            or result.get('execution_revision')!=REVISION
            or result.get('physical_episode_completed') is not True
            or scientific(result.get('task',{}))!=scientific(task)):
        return False
    validate_attempt(run,task,directory)
    return True


def require_resume_allowed(run, *, root=ROOT):
    run=Path(run)
    recovery = run/'engineering/RTX3090_SERVER_LEO_CHECKPOINT_READBACK_R1/RECOVERY_RECEIPT.json'
    if recovery.exists() or recovery.is_symlink():
        from .leo_checkpoint_recovery import require_recovery_allowed
        return require_recovery_allowed(run, root=root)
    if not state_path(run,REPORT).is_file():
        raise RuntimeError('GPU_SINGLE_TRIAL_REPORT_REQUIRED: trial is unfinished or has not started')
    report=read_json(state_path(run,REPORT))
    elapsed=report.get('total_wall_seconds_including_cleanup')
    if (report.get('schema')!='LEO_GPU_TRIAL_REPORT_R1' or report.get('status')!='TRIAL_COMMITTED'
            or report.get('execution_revision')!=REVISION or report.get('run_id')!=RUN_ID
            or report.get('cleanup_verified') is not True or report.get('within_total_deadline') is not True
            or type(elapsed) not in (int,float) or not math.isfinite(elapsed) or not 0<=elapsed<=TOTAL_SECONDS
            or report.get('native_operation_evidence',{}).get('full_80_advance_and_save_timing') is not True
            or report.get('native_operation_evidence',{}).get('cpu_and_memory_observations_complete') is not True):
        raise RuntimeError('GPU_SINGLE_TRIAL_MUST_COMMIT_AND_CLEAN_UP_BEFORE_NORMAL_RESUME')
    task=exact_task(run);marker=read_json(run/'commits'/(TASK_ID+'.json'))
    expected='attempts/'+TASK_ID+'/'+ATTEMPT+'/result.json'
    result=read_json(inside(run,marker['result']))
    if (report.get('task')!=scientific(task) or report.get('result')!=expected
            or marker.get('result')!=expected or marker.get('task_id')!=TASK_ID or marker.get('status')!='SUCCESS'
            or result.get('status')!='SUCCESS' or result.get('execution_revision')!=REVISION
            or result.get('physical_episode_completed') is not True or scientific(result.get('task',{}))!=scientific(task)):
        raise RuntimeError('GPU_TRIAL_SCIENTIFIC_COMMIT_IDENTITY_MISMATCH')
    validate_attempt(run,task,inside(run,expected).parent)
    require_qualification(root)
    return report


def start(root=ROOT, *, confirm_server_run=False):
    if not confirm_server_run:raise RuntimeError('GPU trial requires --confirm-server-run')
    if sys.platform!='linux':raise RuntimeError('GPU server trial is Linux-only')
    started=time.monotonic();deadline=started+TOTAL_SECONDS
    old_alarm=signal.getsignal(signal.SIGALRM)
    previous=os.environ.get(DEADLINE_ENV)
    os.environ[DEADLINE_ENV]=str(deadline)
    def expired(*_):
        raise TimeoutError('GPU trial foreground preflight/start exhausted its fixed 5400-second budget')
    signal.signal(signal.SIGALRM,expired)
    signal.setitimer(signal.ITIMER_REAL,TOTAL_SECONDS-5.)
    try:
        return _start(root,started=started,deadline=deadline)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old_alarm)
        if previous is None:os.environ.pop(DEADLINE_ENV,None)
        else:os.environ[DEADLINE_ENV]=previous


def _start(root, *, started, deadline):
    from .launch_guard import LaunchGuard
    from .process_safety import assert_idle
    from .coordinator import process_identity
    from .gpu import bind
    root=Path(root).resolve();run=root/'runs'/RUN_ID
    with LaunchGuard(root):
        if state_path(run,'TRIAL_REQUEST.json').exists() or (run/'attempts'/TASK_ID/ATTEMPT).exists():
            return dict(status='ALREADY_REQUESTED_NO_NEW_ATTEMPT_OR_DEADLINE',run_id=RUN_ID,
                        report=str(state_path(run,REPORT)))
        assert_idle(root,run,archive_stale=True)
        task=no_complete_boundary(run);require_discard(run)
        grant=require_grant(run,task)
        qualification=require_qualification(root)
        if fingerprint(root/QUALIFICATION)!=grant['qualification_identity']:
            raise RuntimeError('GPU_QUALIFICATION_CHANGED_AFTER_GRANT')
        from . import cli
        cli.smoke_requirements([task])
        from tmc_net.leo_runtime import preflight
        prior=os.environ.get(MODE_ENV);os.environ[MODE_ENV]=REVISION
        try:
            preflight_result=preflight(root)
        finally:
            if prior is None:os.environ.pop(MODE_ENV,None)
            else:os.environ[MODE_ENV]=prior
        if not preflight_result['ready']:
            raise RuntimeError('GPU_LEO_PREFLIGHT_FAILED: '+json.dumps(preflight_result['blockers']))
        origin=boot_id()
        if not origin or time.monotonic()>=deadline-15:
            raise RuntimeError('GPU_TRIAL_PREFLIGHT_DEADLINE_OR_BOOT_ID_UNAVAILABLE')
        request=dict(schema='LEO_GPU_TRIAL_REQUEST_R1',run_id=RUN_ID,task=scientific(task),
            attempt=ATTEMPT,execution_revision=REVISION,total_seconds=TOTAL_SECONDS,
            started_monotonic=started,deadline_monotonic=deadline,boot_id=origin,requested_utc=now(),
            manifest_digest=qualification['execution_manifest_digest'],grant_identity=fingerprint(state_path(run,GRANT)),
            authorization='--trial-one-episode --confirm-server-run',no_automatic_resume=True)
        env,_=bind();env.update({MODE_ENV:REVISION,TRIAL_ENV:RUN_ID,DEADLINE_ENV:str(deadline),
            'PYTHONPATH':str(root)+os.pathsep+str(root/'src'),'PYTHONNOUSERSITE':'1','PYTHONUNBUFFERED':'1'})
        atomic_json(state_path(run,'TRIAL_REQUEST.json'),request)
        stop=run/'STOP_REQUEST.json'
        if stop.exists():os.replace(stop,state_path(run,'PRE_TRIAL_STOP_REQUEST.json'))
        log=(run/'coordinator.log').open('a',encoding='utf-8')
        command=['nohup',sys.executable,'-m','launcher.coordinator',str(run),'--gpu-trial-one']
        try:
            child=subprocess.Popen(command,cwd=root,env=env,stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        except BaseException as exc:
            _write_report(run,dict(schema='LEO_GPU_TRIAL_REPORT_R1',run_id=RUN_ID,task=scientific(task),
                execution_revision=REVISION,status='NEEDS_REVIEW',primary_error=repr(exc),
                attempt_created=False,new_physical_episodes=0,automatic_retry=False,recorded_utc=now()))
            raise
        finally:log.close()
        atomic_json(root/'runs/worker.lock',dict(process_identity(child.pid),pending_exec=True,
            run_id=RUN_ID,run_root=str(run),release_id=RELEASE_ID,trial_one_episode=True,execution_revision=REVISION))
    return dict(status='STARTED_ONE_GPU_EPISODE',run_id=RUN_ID,attempt=ATTEMPT,
        total_seconds=TOTAL_SECONDS,automatic_campaign_resume=False,monitor_only_does_not_control_worker=True)


def run_one(run):
    from .coordinator import NativeWorker,process_identity,HardTrialDeadline
    from .gpu import bind
    from .store import Store
    from .process_safety import inspect_workers
    from .engineering import require_verified
    from .leo_fix2_trial import operation_evidence
    run=Path(run).resolve();root=run.parent.parent
    task=exact_task(run);request=read_json(state_path(run,'TRIAL_REQUEST.json'))
    if sys.platform!='linux' or root!=ROOT:
        raise RuntimeError('GPU_TRIAL_REQUIRES_THIS_EXACT_INSTALLED_LINUX_ROOT')
    if (run/'attempts'/TASK_ID/ATTEMPT).exists():
        raise RuntimeError('GPU_ATTEMPT04_ALREADY_ALLOCATED: existing attempt/report remain unchanged')


    claim_cutoff=min(request['deadline_monotonic']-5.,time.monotonic()+2.)
    while True:
        lock=root/'runs/worker.lock'
        owner=read_json(lock) if lock.is_file() else {}
        if owner.get('pid')==os.getpid() and owner.get('run_id')==RUN_ID:
            break
        if time.monotonic()>=claim_cutoff:
            raise RuntimeError('GPU_COORDINATOR_NOT_BOUND_TO_STARTER_OWNER: no attempt allocated')
        time.sleep(.02)
    old_alarm=signal.getsignal(signal.SIGALRM)
    worker=None;store=None;directory=run/'attempts'/TASK_ID/ATTEMPT
    identity=None;primary=None;cleanup_error=None;inspection=None;committed=False;stopping=False;attempt_created=False
    def request_stop(*_):
        nonlocal stopping
        stopping=True
    def deadline_error(*_):
        raise HardTrialDeadline('NEEDS_REVIEW: fixed GPU trial deadline reached')
    signal.signal(signal.SIGALRM,deadline_error)
    try:
        signal.setitimer(signal.ITIMER_REAL,max(.001,deadline_remaining()))
        grant=require_grant(run,task,starting=True)
        verified=require_verified(root);qualification=require_qualification(root)
        if fingerprint(root/QUALIFICATION)!=grant['qualification_identity']:
            raise RuntimeError('GPU_TRIAL_QUALIFICATION_CHANGED_AFTER_GRANT')
        campaign=read_json(run/'run.json')
        if (campaign.get('authorization')!='--confirm-server-run' or campaign.get('release_id')!=RELEASE_ID
                or campaign.get('engineering_manifest_digest')!=verified['manifest_digest']):
            raise RuntimeError('FROZEN_CAMPAIGN_ENGINEERING_IDENTITY_CHANGED')
        store=Store(run,list(read_jsonl(run/'tasks.jsonl')))
        env,binding=bind(run)
        env.update({MODE_ENV:REVISION,TRIAL_ENV:RUN_ID,DEADLINE_ENV:str(request['deadline_monotonic']),
            'TMC_RUN_ROOT':str(run),'PYTHONPATH':str(root)+os.pathsep+str(root/'src'),
            'PYTHONNOUSERSITE':'1','PYTHONUNBUFFERED':'1'})
        worker=NativeWorker(run,env)
        identity=dict(process_identity(os.getpid()),run_id=RUN_ID,run_root=str(run),release_id=RELEASE_ID,
            ordering_policy=campaign.get('ordering_policy'),engineering_revision=campaign.get('engineering_revision'),
            execution_revision=REVISION,trial_one_episode=True)
        atomic_json(run/'owner.json',identity);atomic_json(root/'runs/worker.lock',identity)
        signal.signal(signal.SIGTERM,request_stop)
        signal.signal(signal.SIGHUP,signal.SIG_IGN);signal.signal(signal.SIGINT,signal.SIG_IGN)
        if stopping or (run/'STOP_REQUEST.json').exists():raise RuntimeError('GPU trial stopped before native start')
        task=dict(task,device_binding=binding)
        directory=store.begin(task)
        attempt_created=True
        payload=worker.execute(task,directory)
        deadline_remaining()
        if payload.get('execution_revision')!=REVISION:
            raise RuntimeError('GPU_TRIAL_BACKEND_EXECUTION_REVISION_MISMATCH')
        store.commit(task,directory,payload);committed=True
    except BaseException as exc:
        primary=type(exc).__name__+': '+str(exc)
        if store is not None and attempt_created and not committed:
            marker_path=run/'commits'/(TASK_ID+'.json')
            if marker_path.exists() or marker_path.is_symlink():


                try:
                    committed=_durable_commit(run,task,directory)
                    if not committed:primary+='; existing commit evidence retained but not proved'
                except BaseException as second:
                    primary+='; existing commit evidence retained for review: '+repr(second)
            else:
                try:store.failure(task,directory,exc)
                except BaseException as second:primary+='; failure bookkeeping: '+repr(second)
    finally:


        def hard_cleanup(*_):
            if worker is not None:worker.force_owned_now()
            raise HardTrialDeadline('GPU trial hard cleanup cutoff; preserve ownership evidence')
        signal.signal(signal.SIGALRM,hard_cleanup)
        try:
            remaining=request['deadline_monotonic']-time.monotonic()
            if remaining<=0:hard_cleanup()
            signal.setitimer(signal.ITIMER_REAL,remaining)
            if worker is not None:
                if attempt_created:worker.capture_owned_resources(directory)
                worker.close()
            inspection=inspect_workers(root,run)
            blockers=[r for r in inspection['blockers'] if not isinstance(r,dict)
                or r.get('role') not in ('coordinator_lock','coordinator_owner')
                or r.get('identity',{}).get('pid')!=os.getpid()]
            if blockers:raise RuntimeError('Native cleanup ownership is not completely proved')
            if identity is not None:
                lock=root/'runs/worker.lock'
                if lock.is_file() and read_json(lock).get('pid')==os.getpid():
                    atomic_json(run/'owner_finished.json',dict(identity,finished_utc=now()))
                    lock.unlink()
        except BaseException as exc:
            cleanup_error=type(exc).__name__+': '+str(exc)
        finally:
            signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old_alarm)
        elapsed=measured_elapsed(request)
        within=type(elapsed) in (float,int) and math.isfinite(elapsed) and 0<=elapsed<=TOTAL_SECONDS
        evidence=operation_evidence(directory)
        accepted=(committed and primary is None and cleanup_error is None and within
            and evidence.get('full_80_advance_and_save_timing') is True
            and evidence.get('cpu_and_memory_observations_complete') is True)
        result_path='attempts/'+TASK_ID+'/'+ATTEMPT+'/result.json'
        result=read_json(inside(run,result_path)) if committed else {}
        report=dict(schema='LEO_GPU_TRIAL_REPORT_R1',run_id=RUN_ID,task=scientific(task),
            attempt='attempts/'+TASK_ID+'/'+ATTEMPT,execution_revision=REVISION,
            status='TRIAL_COMMITTED' if accepted else 'NEEDS_REVIEW',primary_error=primary,
            cleanup_error=cleanup_error,cleanup_verified=cleanup_error is None and inspection is not None,
            total_wall_seconds_including_cleanup=elapsed,within_total_deadline=within,total_seconds_limit=TOTAL_SECONDS,
            result=result_path if committed else None,boundary_commit_preserved=committed,
            attempt_created=attempt_created,new_physical_episodes=1 if committed else None,
            physical_episode_count_scope='Committed episode count; unsuccessful initialization/partial work requires retained native evidence',
            native_costs=result.get('costs'),native_operation_evidence=evidence,
            automatic_retry=False,automatic_campaign_resume=False,no_attempt05=True,recorded_utc=now())
        if inspection is not None:atomic_json(state_path(run,'cleanup_inspection.json'),inspection)
        _write_report(run,report)
        if store is not None:
            store.snapshot(task,state='STOPPED' if accepted else 'NEEDS_REVIEW',
                message='GPU single-episode gate passed; explicit resume required' if accepted else 'GPU trial needs review; no automatic retry')
    return 0 if report['status']=='TRIAL_COMMITTED' else 2
