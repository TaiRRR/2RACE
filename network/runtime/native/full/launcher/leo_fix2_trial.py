from __future__ import annotations
import os
import math
import json
import signal
import sys
import time
from datetime import datetime
from pathlib import Path
from .common import ROOT, atomic_json, read_json, read_jsonl, now, inside
from .leo_fix2 import (REVISION,RUN_ID,TASK_ID,ATTEMPT,STATE,TOTAL_SECONDS,DEADLINE_ENV,TRIAL_ENV,
    exact_task,scientific,state_path,require_grant,cost_supplement,deadline_remaining,boot_id,measured_elapsed)


def review(root=ROOT):
    from patch_tools.fix2_site_check import inspect_site
    from .process_safety import inspect_workers
    from tmc_net.leo_checkpoint import discover_completed_boundary
    root=Path(root).resolve();run=root/'runs'/RUN_ID
    site=inspect_site(root,installed=True);task=exact_task(run)
    candidates=[]
    for attempt in sorted((run/'attempts'/TASK_ID).glob('attempt_*'),reverse=True):
        try:
            value=discover_completed_boundary(task,run,attempt)
            candidates.append(dict(attempt=attempt.name,status='COMPLETE_METADATA_RECOVERY_AVAILABLE' if value else 'NO_COMPLETE_CHECKPOINT'))
        except Exception as exc:
            candidates.append(dict(attempt=attempt.name,status='INCOMPLETE_OR_INVALID',error=type(exc).__name__+': '+str(exc)))
    return dict(status='FIX2_REVIEW_ONLY',read_only=True,site=site,boundaries=candidates,
        workers=inspect_workers(root,run),failed_cost=cost_supplement(run),
        rule='Full validated saved boundary wins. Explicit discard is required only when no complete boundary exists.')


def authorize(root=ROOT):
    from .engineering import require_fix2_verified,require_train_parity
    from .launch_guard import LaunchGuard
    from .process_safety import assert_idle
    root=Path(root).resolve();run=root/'runs'/RUN_ID
    with LaunchGuard(root):
        assert_idle(root,run,archive_stale=True)
        verification=require_fix2_verified(root);require_train_parity(root)
        inspection=review(root)
        if any(c['status']=='COMPLETE_METADATA_RECOVERY_AVAILABLE' for c in inspection['boundaries']):
            return dict(status='COMPLETE_METADATA_RECOVERY_REQUIRED',grant_created=False,
                        action='Use --trial-one-episode --confirm-server-run for metadata-only commit; do not discard')
        task=exact_task(run)
        if state_path(run,'ATTEMPT_03_GRANT.json').exists() and (run/'attempts'/TASK_ID/ATTEMPT).exists():
            require_grant(run,task)
            return dict(status='EXACT_GRANT_ALREADY_CONSUMED',new_native_episodes=0,no_attempt04=True,
                        action='Review retained attempt03 and recover complete metadata only if available')
        progress=read_json(run/'checkpoints/tmc/leo/seed_0/victim_progress.json')
        if progress.get('pending_episode') is not None or progress.get('next_episode')!=0 or progress.get('checkpoint') is not None:
            raise RuntimeError('FIX2_EXPLICIT_DISCARD_REQUIRED: preserve state; run leo_recover_boundary review then confirm-discard')
        directory=run/'checkpoints/tmc/leo/seed_0'
        if any((directory/name).exists() for name in ('victim_episode_001','victim_episode_001.pending')):
            raise RuntimeError('FIX2_SAVED_BOUNDARY_REQUIRES_REVIEW_NOT_NEW_GRANT')
        transaction_path=progress.get('last_recovery_transaction')
        if not transaction_path:raise RuntimeError('FIX2_EXPLICIT_DISCARD_TRANSACTION_REQUIRED')
        transaction=read_json(inside(run,transaction_path))
        if transaction.get('after')!=progress or transaction.get('status')!='APPLIED' or scientific(transaction.get('task',{}))!=scientific(task):
            raise RuntimeError('FIX2_DISCARD_TRANSACTION_PROGRESS_MISMATCH')
        grant=dict(schema='LEO_FIX2_EXACT_ATTEMPT_GRANT_V1',run_id=RUN_ID,task=scientific(task),attempt=ATTEMPT,
            execution_revision=REVISION,max_additional_attempts=1,global_retry_cap_changed=False,
            user_confirmation='--authorize-attempt-03',discard_transaction=transaction_path,
            manifest_digest=verification['manifest_digest'],initialization='PINNED_AUTHOR_INITIALIZATION; episode 0; no TEST_ONLY checkpoint')
        path=state_path(run,'ATTEMPT_03_GRANT.json')
        if path.exists() and read_json(path)!=grant:raise RuntimeError('FIX2_EXISTING_GRANT_CONFLICT')
        if not path.exists():atomic_json(path,grant)
        require_grant(run,task)
        cost_supplement(run,write=True)
        return dict(status='EXACT_ATTEMPT03_AUTHORIZED',grant=path.relative_to(run).as_posix(),
            consumed=(run/'attempts'/TASK_ID/ATTEMPT).exists(),new_native_episodes=0,no_attempt04=True)


def operation_evidence(attempt):
    attempt=Path(attempt);path=attempt/'native_operation_segments.jsonl'
    value=dict(status='NOT_RECORDED',source=path.name,segments=[],advance_segments_observed=None,
        advance_wall_seconds_observed=None,save_checkpoint_wall_seconds=None,
        full_80_advance_and_save_timing=False,cpu_and_memory_observations_complete=False,
        unknown_unobserved_work=True,scope='Passive scalar operation boundaries only; not a physical checkpoint')
    def finite_number(number):
        try:return type(number) in (int,float) and math.isfinite(number) and number>=0
        except OverflowError:return False
    try:
        if path.exists():
            if path.stat().st_size>2*1024*1024:raise ValueError('Operation evidence exceeds bounded one-episode read')
            value['status']='RECORDED'
            with path.open(encoding='utf-8') as stream:
                for index,line in enumerate(stream):
                    if index>=256:raise ValueError('Operation evidence exceeds 256 bounded entries')
                    if not line.strip():continue
                    row=json.loads(line)
                    if (row.get('schema')!='LEO_NATIVE_OPERATION_SEGMENT_V1'
                            or row.get('op') not in ('init','reset','advance','finish','save_checkpoint','rebind_model_checkpoint')
                            or row.get('status') not in ('COMPLETE','ERROR','INTERRUPTED')
                            or not finite_number(row.get('wall_seconds'))):
                        raise ValueError('Invalid or incomplete operation evidence row')
                    value['segments'].append(row)
            advances=[r for r in value['segments'] if r['op']=='advance']
            saves=[r for r in value['segments'] if r['op']=='save_checkpoint' and r['status']=='COMPLETE']
            value['advance_segments_observed']=len(advances)
            value['advance_wall_seconds_observed']=sum(r['wall_seconds'] for r in advances) if advances else None
            value['save_checkpoint_wall_seconds']=sum(r['wall_seconds'] for r in saves) if saves else None
            value['full_80_advance_and_save_timing']=(len(advances)==80 and bool(saves)
                and all(r['status']=='COMPLETE' for r in advances)
                and [r.get('after',{}).get('cycle') for r in advances]==list(range(1,81))
                and advances[-1].get('after',{}).get('env_now')==8)
            measured=advances+saves
            value['cpu_and_memory_observations_complete']=bool(measured) and all(
                finite_number(r.get(phase,{}).get('cpu_seconds'))
                and type(r.get(phase,{}).get('rss_bytes')) is int and r[phase]['rss_bytes']>0
                for r in measured for phase in ('resource_before','resource_after'))
            value['unknown_unobserved_work']=not value['full_80_advance_and_save_timing']
    except (OSError,ValueError,TypeError,AttributeError) as exc:
        value.update(status='PARTIAL_OR_UNREADABLE',error=type(exc).__name__+': '+str(exc),
                     full_80_advance_and_save_timing=False,unknown_unobserved_work=True)
    for name,key in (('native_passive_heartbeat.json','last_passive_observation'),
                     ('native_rpc_timeout.json','timeout_observation')):
        try:
            source=attempt/name
            if source.is_file() and source.stat().st_size<=256*1024:value[key]=read_json(source)
            else:value[key]=None
        except (OSError,ValueError):value[key]=None
    return value


def committed_report(run,store,*,metadata_only):
    task=exact_task(run);marker=store.committed[TASK_ID]
    result=read_json(inside(run,marker['result']))
    if result.get('physical_episode_completed') is not True:raise RuntimeError('Trial commit lacks physical completion')
    request_path=state_path(run,'TRIAL_REQUEST.json')
    request=read_json(request_path) if request_path.exists() else {}
    attempt=inside(run,marker['result']).parent
    recovered_fix2=metadata_only and (attempt.name==ATTEMPT or result.get('execution_revision')==REVISION)
    receipt=dict(schema='LEO_RUNTIME_TRIAL_REPORT_V1',run_id=RUN_ID,task=scientific(task),
        status=('BOUNDARY_RECOVERED_NEEDS_RUNTIME_REVIEW' if recovered_fix2 else 'COMPLETE_SAVED_BOUNDARY_RECOVERED') if metadata_only else 'TRIAL_COMMITTED',
        result=marker['result'],attempt=attempt.relative_to(run).as_posix(),
        execution_revision=result.get('execution_revision','ORIGINAL_SAVED_EXECUTION_NOT_FIX2'),
        new_physical_episodes=0 if metadata_only else 1,
        new_optimizer_updates=0 if metadata_only else result['costs']['optimizer_updates'],
        native_costs=result.get('costs'),resource_receipt=result.get('resource_receipt'),
        native_operation_evidence=operation_evidence(attempt),
        boundary=dict(physical_time=result.get('time'),report_cycles=80,complete_checkpoint=result.get('checkpoint')),
        total_wall_seconds=None if metadata_only else measured_elapsed(request),
        total_wall_seconds_status='METADATA_RECOVERY_NOT_HISTORICAL_COMPUTE_COST' if metadata_only else 'SAME_BOOT_MONOTONIC_OR_UNKNOWN',
        total_seconds_limit=TOTAL_SECONDS,stopped_after_single_identity=True,automatic_campaign_resume=False,
        resource_feasibility='NOT_TESTED_BY_FIX2' if metadata_only else 'OBSERVED_ONE_ORIGINAL_EPISODE_ONLY',
        cleanup_verified=bool(metadata_only),recorded_utc=now())
    if recovered_fix2:
        receipt['runtime_review_reason']='FIX2 completed checkpoint recovered after interruption; original full 5400-second save/commit/cleanup success not proved'
        receipt['normal_resume_allowed']=False
    _write_report(run,receipt)
    return receipt


def _write_report(run,value):
    path=state_path(run,'LEO_RUNTIME_TRIAL_REPORT.json')
    if path.exists():
        previous=read_json(path)
        if previous==value:return
        atomic_json(state_path(run,'trial_report_history/'+now().replace(':','-')+'.json'),previous)
    atomic_json(path,value)


def _same_requested_trial(previous, request, task):
    try:
        recorded = datetime.fromisoformat(previous['recorded_utc'].replace('Z', '+00:00'))
        requested = datetime.fromisoformat(request['requested_utc'].replace('Z', '+00:00'))
        return (recorded.tzinfo is not None and requested.tzinfo is not None and recorded >= requested
                and previous.get('run_id') == request.get('run_id') == RUN_ID
                and previous.get('task') == request.get('task') == scientific(task))
    except (ValueError, TypeError, KeyError, AttributeError):
        return False


def failure_report(run,error,*,stage='execution'):
    path=state_path(run,'LEO_RUNTIME_TRIAL_REPORT.json')
    previous=read_json(path) if path.exists() else {}
    if previous.get('cleanup_verified') is True:return previous
    attempt=Path(run)/'attempts'/TASK_ID/ATTEMPT
    request_path=state_path(run,'TRIAL_REQUEST.json')
    request=read_json(request_path) if request_path.exists() else {}
    task=exact_task(run)
    same_request=_same_requested_trial(previous,request,task)
    error_text=type(error).__name__+': '+str(error)
    primary=(previous.get('primary_error') or previous.get('error')) if same_request else None
    primary=primary or error_text
    value=dict(previous) if same_request else {}
    value.update(schema='LEO_RUNTIME_TRIAL_REPORT_V1',run_id=RUN_ID,task=scientific(task),
        status='NEEDS_REVIEW',execution_revision=REVISION,error=primary,primary_error=primary,
        attempt=attempt.relative_to(run).as_posix() if attempt.exists() else None,
        attempt_created=attempt.exists(),physical_completion_assumed=False,unobserved_work='UNKNOWN',
        total_wall_seconds=measured_elapsed(request) if request else None,
        elapsed_scope='Same-boot monotonic only; reboot/missing origin is UNKNOWN',
        total_seconds_limit=TOTAL_SECONDS,automatic_retry=False,no_attempt04=True,recorded_utc=now(),
        native_operation_evidence=operation_evidence(attempt))
    value.setdefault('primary_error_recorded_utc', previous.get('recorded_utc') if same_request else value['recorded_utc'])
    if stage=='cleanup':
        value['cleanup_error']=error_text
    if error_text!=primary:
        secondary=list(value.get('secondary_errors',[]))
        if not any(row.get('error')==error_text and row.get('stage')==stage for row in secondary):
            secondary.append(dict(stage=stage,error=error_text,recorded_utc=value['recorded_utc']))
        value['secondary_errors']=secondary[-8:]
    if same_request and (previous.get('status')=='TRIAL_COMMITTED' or previous.get('boundary_commit_preserved') is True):
        value['boundary_commit_preserved']=True
    if not (same_request and error_text==primary and previous.get('cleanup_error')):
        value['latest_failure_stage']=stage
    _write_report(run,value)
    return value


def complete_cleanup(run,inspection):
    path=state_path(run,'LEO_RUNTIME_TRIAL_REPORT.json')
    report=read_json(path)
    report['cleanup_verified']=True
    report['cleanup_evidence']='Named backend/native PID/start records were dead or reused; no live/unknown child'
    report['cleanup_observations']=inspection['records']
    if report.get('status')=='TRIAL_COMMITTED':
        evidence=report.get('native_operation_evidence',{})
        if (not evidence.get('full_80_advance_and_save_timing')
                or not evidence.get('cpu_and_memory_observations_complete')):
            report.update(status='NEEDS_REVIEW',boundary_commit_preserved=True,
                resource_feasibility='OPERATION_TIMING_OR_RESOURCE_EVIDENCE_INCOMPLETE',
                error='Complete scientific boundary retained; missing passive resource/timing evidence requires review')
    request=state_path(run,'TRIAL_REQUEST.json')
    try:
        elapsed=measured_elapsed(read_json(request))
        within=type(elapsed) in (int,float) and math.isfinite(elapsed) and 0<=elapsed<=TOTAL_SECONDS
    except (OSError,ValueError,TypeError,KeyError,AttributeError,OverflowError) as exc:
        elapsed=None;within=False
        report['total_time_evidence_error']=type(exc).__name__+': '+str(exc)
    report['total_wall_seconds_including_cleanup']=elapsed
    report['within_total_deadline']=within
    if not within:
        report['boundary_commit_preserved']=report.get('boundary_commit_preserved') is True or report.get('status')=='TRIAL_COMMITTED'
        report['status']='NEEDS_REVIEW'
        report['error']='Total wall including cleanup is missing, unknown or exceeds the fixed deadline; preserve boundary, no automatic resume'
    _write_report(run,report)


def recover_saved(run,store):
    task=exact_task(run)
    if TASK_ID in store.committed:


        directory=store.recovery_boundary(task)
        if directory is None or store.recover_boundary_result(task,directory) is None:
            raise RuntimeError('Committed trial target lacks a complete recoverable checkpoint')
        return committed_report(run,store,metadata_only=True)
    if store.recover_result(task):return committed_report(run,store,metadata_only=True)
    directory=store.recovery_boundary(task)
    if directory is None:return None
    payload=store.recover_boundary_result(task,directory)
    if payload is None or payload.get('native_episode_started_in_this_attempt') is not False:
        raise RuntimeError('FIX2_METADATA_RECOVERY_MUST_NOT_START_NATIVE')
    store.commit(task,directory,payload)
    receipt=committed_report(run,store,metadata_only=True)
    store.snapshot(task,state='NEEDS_REVIEW' if receipt['status']=='BOUNDARY_RECOVERED_NEEDS_RUNTIME_REVIEW' else 'STOPPED',
        message='Complete saved LEO episode recovered; see explicit runtime qualification in trial report')
    return receipt


def execute_trial(run,store,worker,binding,stopping):
    task=exact_task(run)
    recovered=recover_saved(run,store)
    if recovered:return recovered
    require_grant(run,task,starting=True)
    if stopping() or (Path(run)/'STOP_REQUEST.json').exists():raise RuntimeError('Trial stopped before native start; no automatic retry')
    task=dict(task,device_binding=binding)
    directory=store.begin(task)
    try:
        deadline_remaining()
        payload=worker.execute(task,directory)
        deadline_remaining()
        store.commit(task,directory,payload)
        report=committed_report(run,store,metadata_only=False)
        store.snapshot(task,state='STOPPED',message='FIX2 one original episode committed; explicit normal resume required')
        return report
    except BaseException as exc:
        store.failure(task,directory,exc)
        store.snapshot(task,state='NEEDS_REVIEW',message='FIX2 trial ended; no fourth attempt or automatic campaign continuation')
        failure_report(run,exc)
        raise


def start(root=ROOT,*,confirm_server_run=False,monitor=False):
    if not confirm_server_run:raise RuntimeError('Trial requires --confirm-server-run')
    if sys.platform!='linux':raise RuntimeError('Linux trial NOT_RUN; local native execution prohibited')
    from .engineering import require_fix2_verified,require_train_parity
    from .launch_guard import LaunchGuard
    from .process_safety import assert_idle,inspect_workers
    from .ordered import validate_attach
    from .store import Store
    from . import cli
    root=Path(root).resolve();run=root/'runs'/RUN_ID
    started=time.monotonic();deadline=started+TOTAL_SECONDS

    previous=os.environ.get(DEADLINE_ENV);previous_trial=os.environ.get(TRIAL_ENV)
    os.environ[DEADLINE_ENV]=str(deadline);os.environ[TRIAL_ENV]=RUN_ID
    old_alarm=signal.getsignal(signal.SIGALRM)
    may_report_failure=False
    def expired(*_):raise TimeoutError('NEEDS_REVIEW: total FIX2 preflight/start deadline')
    from .leo_fix2 import CLEANUP_RESERVE
    signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,TOTAL_SECONDS-CLEANUP_RESERVE)
    try:
        with LaunchGuard(root):
            require_fix2_verified(root);require_train_parity(root)
            processes=inspect_workers(root,run)
            if processes.get('active_owner'):
                validate_attach(processes,run,read_json(run/'run.json'))
                request=read_json(state_path(run,'TRIAL_REQUEST.json'))
                if (processes['active_owner'].get('trial_one_episode') is not True
                        or request.get('run_id')!=RUN_ID or not state_path(run,'ATTEMPT_03_GRANT.json').exists()):
                    raise RuntimeError('Active owner is not this controlled FIX2 trial')
                mode='ATTACHED'
            else:
                assert_idle(root,run,archive_stale=True)
                may_report_failure=True

                report=state_path(run,'LEO_RUNTIME_TRIAL_REPORT.json')
                if report.exists() and read_json(report).get('status') in ('TRIAL_COMMITTED','COMPLETE_SAVED_BOUNDARY_RECOVERED'):
                    from .leo_fix2 import require_resume_allowed
                    require_resume_allowed(run,root=root)
                    return dict(mode='ALREADY_COMPLETE',report=str(report))
                review(root)
                store=Store(run,list(read_jsonl(run/'tasks.jsonl')))
                recovered=recover_saved(run,store)
                if recovered:return recovered
                task=exact_task(run);grant=require_grant(run,task)
                verification=require_fix2_verified(root)
                if grant['manifest_digest']!=verification['manifest_digest']:raise RuntimeError('FIX2_GRANT_SOURCE_CHANGED')
                request_path=state_path(run,'TRIAL_REQUEST.json')
                if request_path.exists() or (run/'attempts'/TASK_ID/ATTEMPT).exists():
                    raise RuntimeError('FIX2_TRIAL_ALREADY_REQUESTED: review existing result/boundary; no renewed deadline or attempt04')
                from .resources import check
                readiness=check()
                if readiness.get('leo',{}).get('ready') is not True:
                    raise RuntimeError('LEO resources incomplete; no trial request or attempt allocated')
                cli.smoke_requirements([task])
                from .gpu import bind
                bind()
                deadline_remaining()
                origin_boot=boot_id()
                if not origin_boot:raise RuntimeError('FIX2_BOOT_ID_UNAVAILABLE; cannot bind absolute one-trial deadline')
                request=dict(schema='LEO_FIX2_TRIAL_REQUEST_V1',run_id=RUN_ID,task=scientific(task),attempt=ATTEMPT,
                    execution_revision=REVISION,total_seconds=TOTAL_SECONDS,started_monotonic=started,
                    deadline_monotonic=deadline,boot_id=origin_boot,requested_utc=now(),manifest_digest=verification['manifest_digest'],
                    authorization='--trial-one-episode --confirm-server-run',no_automatic_resume=True)
                atomic_json(request_path,request)
                stop=run/'STOP_REQUEST.json'
                if stop.exists():os.replace(stop,state_path(run,'PRE_TRIAL_STOP_REQUEST.json'))
                store.snapshot(task,state='WAITING',message='One bounded original LEO episode only')
                cli.spawn(run,False,quiet=True,trial=True,extra_env={DEADLINE_ENV:str(deadline),TRIAL_ENV:RUN_ID})
                mode='STARTED'
    except BaseException as exc:

        if may_report_failure:failure_report(run,exc)
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old_alarm)
        if previous is None:os.environ.pop(DEADLINE_ENV,None)
        else:os.environ[DEADLINE_ENV]=previous
        if previous_trial is None:os.environ.pop(TRIAL_ENV,None)
        else:os.environ[TRIAL_ENV]=previous_trial
    if monitor:cli.watch(run/'progress.json',interval=5)
    else:print(mode+': '+RUN_ID+'; one episode only; normal resume is manual')
    return dict(mode=mode,run_id=RUN_ID)
