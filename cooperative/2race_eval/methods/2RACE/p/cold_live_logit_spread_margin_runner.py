import hashlib
import inspect
import os
import sys
from pathlib import Path
import context as C
import runner
from cold_live_logit_spread_margin import PROPOSAL, install
from dispatch_guard import install_checked
from research_continuity import after_evaluation

runner.R01 = PROPOSAL
runner.install = install_checked(install, 'cold_live_logit_spread_margin', 'install.<locals>.execute', C.ROOT/'cold_live_logit_spread_margin.py')


def preflight():
    folder=C.ROOT/'candidates'/PROPOSAL
    freeze=C.read(folder/'FREEZE.json');receipt=C.read(folder/'SOURCE_RECEIPT.json')
    if freeze['candidate']!=PROPOSAL or freeze['parent']!='R29_COLD_GLOBAL_NEAREST_MARGIN' or freeze['MAIN']!=594:
        raise ValueError('FROZEN_DIRECT_R29_COLD_LIVE_SPREAD_ORIGINAL594_IDENTITY')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    for name,digest in freeze['source_sha256'].items():
        if sha(C.ROOT/name)!=digest or sha(folder/'code'/name)!=digest:raise ValueError('FROZEN_ROOT_SOURCE_DRIFT:'+name)
    for item in receipt['external_sources']:
        if sha(item['path'])!=item['sha256'] or sha(folder/item['archive'])!=item['sha256']:
            raise ValueError('FROZEN_NATIVE_DEPENDENCY_DRIFT:'+item['module'])
    for item in receipt['kernel']:
        if sha(item['path'])!=item['sha256']:raise ValueError('FROZEN_ORIGINAL_PGD_KERNEL_DRIFT')
    from cold_nearest_target_margin import targeted_margin
    margin=receipt['actual_margin_callable']
    if (targeted_margin.__module__!=margin['module'] or targeted_margin.__qualname__!=margin['qualname']
            or str(Path(inspect.getsourcefile(targeted_margin)).resolve())!=margin['path'] or sha(margin['path'])!=margin['sha256']
            or hashlib.sha256(inspect.getsource(targeted_margin).encode('utf-8')).hexdigest()!=margin['function_source_sha256']):
        raise ValueError('ACTUAL_FROZEN_TARGETED_MARGIN_CALLABLE_DRIFT')
    from cold_live_logit_spread_margin import live_spread_margin
    live=receipt['actual_live_objective_callable']
    if (live_spread_margin.__module__!=live['module'] or live_spread_margin.__qualname__!=live['qualname']
            or str(Path(inspect.getsourcefile(live_spread_margin)).resolve())!=live['path']
            or sha(live['path'])!=live['sha256']
            or hashlib.sha256(inspect.getsource(live_spread_margin).encode('utf-8')).hexdigest()!=live['function_source_sha256']):
        raise ValueError('ACTUAL_FROZEN_LIVE_OBJECTIVE_CALLABLE_DRIFT')
    for path,key in ((C.OLD/'SAMPLE_PLAN_LOCK.json','original_sample_lock_sha256'),
            (C.ROOT/'SOURCE_RANDOM_PLAN.json','source_random_plan_sha256'),
            (C.ROOT/'BASELINE_SOURCES.json','baseline_sources_sha256'),
            (C.ROOT/'SOURCE_CONTROLS.json','source_controls_sha256'),
            (C.ROOT/'SOURCE_INDEX.json','source_index_sha256')):
        if sha(path)!=receipt[key]:raise ValueError('FROZEN_PLAN_EVIDENCE_DRIFT:'+path.name)
    if C.inherited.read_manifest(folder/'MAIN_TASKS.jsonl')!=C.tasks(PROPOSAL):
        raise ValueError('ORIGINAL_MAIN_MANIFEST_DRIFT')


if __name__ == '__main__':
    if 'controls' in sys.argv[1:]: raise ValueError('REUSE_SOURCE_CONTROLS')
    if 'readback' in sys.argv[1:]:
        if len(C.results(C.tasks(PROPOSAL))) != 594: raise ValueError('SAVED_COMPLETE594_REQUIRED_REPORT_ONLY')
        preflight()
        runner.summarized(PROPOSAL)
        from cold_live_logit_spread_margin_reflection import main as reflect
        reflect()
        state=C.read(C.ROOT/'STATE.json')
        repaired=C.read(C.ROOT/'analysis'/PROPOSAL/'COMPLETION_CLOSEOUT.json')
        if (state.get('candidate')==PROPOSAL and not (C.ROOT/'STOP.json').exists()
                and (state.get('session_status')=='PAUSED_TECHNICAL_ERROR'
                     or state.get('session_status')=='ACTIVE' and state.get('research_stage')=='REPAIRING')):
            C.update(session_status='ACTIVE',research_stage='DELIVER' if repaired['goal_reached'] else 'REFLECTING',
                completed=594,goal_reached=repaired['goal_reached'],next_action=repaired['next_action'],
                analysis_receipt=str(C.ROOT/'analysis'/PROPOSAL/'COMPLETION_CLOSEOUT.json'),current=None,error=None)
        from refresh_context_current import main as refresh
        refresh()
        raise SystemExit(0)
    experimental = any(arg in ('main','resume') for arg in sys.argv[1:])
    path = None
    if experimental:
        if '--candidate' not in sys.argv or sys.argv[sys.argv.index('--candidate')+1] != PROPOSAL:
            raise ValueError('EXPLICIT_COLD_LIVE_LOGIT_SPREAD_MARGIN_IDENTITY_REQUIRED')
        folder = C.ROOT/'candidates'/PROPOSAL
        if not (folder/'FREEZE.json').exists(): raise ValueError('FREEZE_REQUIRED')
        preflight()
        executions = folder/'executions'
        executions.mkdir(parents=True,exist_ok=True)
        number=0
        while (executions/f'execution_{number:03d}.json').exists():number+=1
        path = executions/f'execution_{number:03d}.json'
        raw = (C.ROOT/'MODEL_LOAD_COSTS.jsonl').read_bytes()
        start = dict(status='STARTED', pid=os.getpid(), argv=sys.argv,
            interpreter=sys.executable, cwd=str(C.ROOT), started_utc=C.utc(),
            model_load_before=len(raw.splitlines()), model_load_prefix_sha256=hashlib.sha256(raw).hexdigest(),
            finite_original_queue=True, stdin_required=False, monitor_process=False)
        C.atomic(path, start); C.update(experimental_worker_running=True)
    try:
        runner.main()
        if experimental:
            C.atomic(path, dict(start, status='MAIN_RETURNED',
                model_load_after=len((C.ROOT/'MODEL_LOAD_COSTS.jsonl').read_bytes().splitlines()), returned_utc=C.utc()))
            summary = C.ROOT/'summaries'/f'{PROPOSAL}.json'
            if summary.exists() and C.read(C.ROOT/'STATE.json').get('session_status') == 'ACTIVE':
                evaluation = C.read(summary)
                if evaluation.get('complete'):
                    C.update(**after_evaluation(evaluation))
                    from cold_live_logit_spread_margin_reflection import main as reflect
                    reflect()
                    from refresh_context_current import main as refresh
                    refresh()
            C.atomic(path, dict(C.read(path),
                status='COMPLETE' if len(C.results(C.tasks(PROPOSAL))) == 594 else 'RETURNED_INCOMPLETE',
                finished_utc=C.utc(), exit_code=0))
    except BaseException as error:
        if experimental:
            report_only = len(C.results(C.tasks(PROPOSAL))) == 594
            C.atomic(path, dict(start, status='FAILED',
                model_load_after=len((C.ROOT/'MODEL_LOAD_COSTS.jsonl').read_bytes().splitlines()),
                finished_utc=C.utc(), error=repr(error), exit_code=1,
                failure_scope='SAVED_DATA_REPORT_ONLY' if report_only else 'RECOVER_REGISTERED_MISSING_TASKS'))
            C.update(research_stage='REPAIRING', goal_reached=False, error=repr(error),
                next_action='RUN_SAVED_DATA_COLD_LIVE_LOGIT_SPREAD_MARGIN_REPORT_ONLY_NO_MAIN_REPLAY' if report_only
                else 'DIAGNOSE_COLD_LIVE_LOGIT_SPREAD_MARGIN_FAILURE_RECOVER_ONLY_REGISTERED_MISSING_TASKS')
        raise
    finally:
        if experimental: C.update(experimental_worker_running=False)
