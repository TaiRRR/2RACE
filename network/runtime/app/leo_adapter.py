from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time

REVISION = '2RACE_APPLICATIONS_R2'
BASELINE_REVISION = 'RTX3090_SERVER_TMC_OBS_RIAL_R04_R31_R2'
BASELINE_RUN_ID = 'R2_FIX1_2026-10-16T08-46-12.504156_00-00'
METHODS = ('2RACE_ReportPublicModel_V2',)


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(path.name + '.tmp')
    with staging.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(staging, path)


def _inside(root, value):
    root = Path(root).resolve()
    path = Path(value)
    path = path.resolve() if path.is_absolute() else (root / path).resolve()
    path.relative_to(root)
    return path


def endpoint_metadata(run, checkpoint, pointer, identity, seed):
    receipt_path = _inside(run, pointer['last_receipt'])
    receipt = _read(receipt_path)
    if (receipt.get('status') != 'COMPLETE' or receipt.get('physical_episode_completed') is not True
            or receipt.get('completed_episodes') != 30 or receipt.get('victim_seed') != seed
            or receipt.get('environment') != 'leo' or receipt.get('phase') != 'train_victim'
            or _inside(run, receipt['checkpoint']) != checkpoint):
        raise RuntimeError('Final victim pointer and saved episode-30 receipt disagree')
    marker_path = checkpoint/'COMPLETE.json'
    marker = _read(marker_path) if marker_path.is_file() else None
    commit_path = run/'commits'/(str(receipt['task_id'])+'.json')
    commit_path.resolve().relative_to((run/'commits').resolve())
    commit = _read(commit_path) if commit_path.is_file() else None
    result = _read(_inside(run, commit['result'])) if commit is not None else None
    if marker is not None:
        context = _read(checkpoint/'boundary_context.json')
        terminal = _read(checkpoint/'terminal_result.json')
        training_task = context['task']
        if (marker.get('schema') != 'LEO_COMPLETE_CHECKPOINT_FIX1_V1'
                or marker.get('engineering_revision') != 'RTX3090_SERVER_R2_TMC_ORDER_FIX1'
                or marker.get('task') != training_task
                or marker.get('attempt_dir') != context.get('attempt_dir')
                or _inside(run, context['attempt_dir']) != receipt_path.parent
                or identity.get('engineering_revision') != marker['engineering_revision']
                or context.get('engineering_revision') != marker['engineering_revision']
                or marker.get('execution_revision') != identity.get('execution_revision')):
            raise RuntimeError('Final compact completion marker/task ownership mismatch')
        ids=set(identity.get('per_agent',{}))
        named={sid+suffix for sid in ids for suffix in ('_q.h5','_target.h5')}
        saved={row['name'] for row in marker.get('readback',{}).get('h5_files',[])}
        if len(ids)!=140 or len(named)!=280 or saved!=named or not named.issubset(marker.get('files',{})):
            raise RuntimeError('Completed marker does not declare the native 140-model closure')
        scope='FIX1_COMPLETED_FINAL30_METADATA_BINDING'
    else:


        if result is None:
            raise RuntimeError('Markerless original final victim needs its actual scientific commit')
        training_task={k:v for k,v in result['task'].items() if k not in ('device_binding','calibration_checkpoint')}
        terminal=receipt
        scope='LEGACY_COMMITTED_FINAL30_METADATA_BINDING'
    profile=identity.get('resolved_profile',{})
    required=dict(environment='leo',profile='compact_train',victim_seed=seed,load=.75,
        horizon=8,H=80,D=1,report_period=.1,block_size_bits=518400,movementTime=2,ndeltas=1,
        full_physical_episode=True,victim_episode_limit=30)
    source=identity.get('source_receipt',{})
    if (any(profile.get(k)!=v for k,v in required.items())
            or training_task.get('environment')!='leo' or training_task.get('phase')!='train_victim'
            or training_task.get('profile')!='compact_train' or training_task.get('episode_index')!=29
            or training_task.get('victim_seed')!=seed or training_task.get('load')!=.75
            or training_task.get('resolved')!=profile or training_task.get('task_id')!=receipt['task_id']
            or source.get('random_seed')!=training_task.get('random_seed')
            or source.get('resolved_profile')!=profile or source.get('training') is not True
            or source.get('execution_version')!='PHYSICAL_FLIGHT_V2'
            or source.get('satellites')!=140 or source.get('gateways')!=4
            or not isinstance(source.get('source_commit'),str) or not source['source_commit']
            or source.get('source_commit')!=pointer.get('source_commit')
            or type(identity.get('optimizer_updates')) is not int or identity['optimizer_updates']<=0
            or identity.get('last_reliable_boundary')!=dict(time=8.,cycle=80,complete_episode=True)
            or terminal.get('status')!='COMPLETE' or terminal.get('time')!=8
            or terminal.get('training') is not True or terminal.get('engineering_errors')
            or terminal.get('resolved_profile')!=profile or terminal.get('execution_version')!='PHYSICAL_FLIGHT_V2'):
        raise RuntimeError('Victim is not the exact complete seed-matched training episode 29')
    if marker is not None and identity.get('execution_revision') is not None:
        execution=identity['execution_revision']
        if any(record.get('execution_revision')!=execution for record in (context,source,terminal)):
            raise RuntimeError('Final victim execution-revision metadata is not closed')
    for record in (terminal,receipt):
        if (record.get('routing_decisions')!=identity.get('native_routing_decisions')
                or record.get('optimizer_updates')!=identity.get('optimizer_updates')
                or record.get('random_seed',training_task['random_seed'])!=training_task['random_seed']):
            raise RuntimeError('Final victim saved counters/random seed disagree')
    if commit is not None:
        if (commit.get('status')!='SUCCESS' or commit.get('task_id')!=training_task['task_id']
                or result.get('status')!='SUCCESS' or result.get('task_id')!=training_task['task_id']
                or result.get('fixture',False) is not False or result.get('physical_episode_completed') is not True
                or _inside(run,result['checkpoint'])!=checkpoint or result.get('completed_episodes')!=30
                or {k:v for k,v in result.get('task',{}).items() if k not in ('device_binding','calibration_checkpoint')}!=training_task):
            raise RuntimeError('Final victim scientific commit disagrees with its saved boundary')
        for key in ('random_seed','victim_seed','load','routing_decisions','optimizer_updates','time','completed_episodes'):
            if receipt.get(key)!=result.get(key):
                raise RuntimeError('Final committed victim receipt mismatch: '+key)
    return dict(status=scope,episode_index=29,training_task_id=training_task['task_id'],
        receipt_path=str(receipt_path),marker_path=str(marker_path) if marker is not None else None,
        scientific_commit_path=str(commit_path) if commit is not None else None,
        model_arrays_read=False,checkpoint_migration=False)


def resolve_inputs(task, baseline_root, baseline_run_root):
    root, run = Path(baseline_root).resolve(), Path(baseline_run_root).resolve()
    run.relative_to(root/'runs')
    if run.name != BASELINE_RUN_ID:
        raise ValueError('Wrong original compact baseline campaign')
    p = task['resolved']
    required = dict(environment='leo', profile='compact_eval', horizon=8, H=80, D=1,
        report_period=.1, b=.5, B=40, epsilon=.1, pgd_steps=20, step_size=.01,
        measurement_start=0, measurement_end=7, background_until=8,
        block_size_bits=518400, movementTime=2, ndeltas=1, satellites=140,
        ground_terminals=4, full_physical_episode=True, victim_episode_limit=30)
    if any(p.get(k) != v for k, v in required.items()):
        raise ValueError('Application task differs from frozen compact LEO shape')
    if (task.get('environment') != 'leo' or task.get('profile') != 'compact_eval'
            or task.get('phase') != 'evaluate' or task.get('method') not in METHODS
            or p['load'] not in (.25,.5,.75) or p['load'] != task['load']
            or p['victim_seed'] != task['victim_seed'] or task['victim_seed'] not in range(5)
            or type(task.get('random_seed')) is not int):
        raise ValueError('Frozen LEO task identity mismatch')
    directory = run / 'checkpoints/tmc/leo' / ('seed_' + str(task['victim_seed']))
    pointer_path = directory / 'victim.json'
    pointer = _read(pointer_path)
    if (pointer.get('status') != 'FIXED_ENDPOINT_FROZEN'
            or pointer.get('completed_episodes') != 30
            or pointer.get('victim_seed') != task['victim_seed']
            or pointer.get('environment') != 'leo'
            or pointer.get('revision') != BASELINE_REVISION):
        raise RuntimeError('A seed-matched final 30-episode frozen victim is required')
    checkpoint = _inside(run, pointer['checkpoint'])
    identity = _read(checkpoint / 'identity.json')
    if (identity.get('identity') != 'LEO_COMPACT_ADAPTATION_BOUNDARY'
            or identity.get('victim_seed') != task['victim_seed']):
        raise RuntimeError('Final LEO checkpoint identity mismatch')
    endpoint=endpoint_metadata(run,checkpoint,pointer,identity,task['victim_seed'])


    threshold_path = (_inside(run, task['calibration_checkpoint']) if task.get('calibration_checkpoint')
        else directory / 'calibration' / ('load_' + str(task['load'])) / 'thresholds.json')
    calibration = _read(threshold_path)
    if (calibration.get('model_seed') != task['victim_seed']
            or calibration.get('load') != task['load']
            or len(set(calibration.get('sources', []))) != 8
            or calibration.get('test_data_used') is not False or calibration.get('immutable') is not True):
        raise RuntimeError('Independent seed/load eight-CALIB binding required')
    phi = calibration.get('thresholds', calibration.get('phi', {}))['R31_Report']
    if type(phi) not in (int,float) or not math.isfinite(phi):
        raise ValueError('Finite R31 weighted-score threshold required')
    binding = dict(baseline_root=str(root), baseline_run_root=str(run),
        victim_pointer=str(pointer_path), victim_checkpoint=str(checkpoint),
        victim_identity=identity['identity'], victim_seed=task['victim_seed'],
        completed_training_episodes=30, frozen_endpoint=True, load=task['load'],
        calibration_path=str(threshold_path), calibration_sources=calibration['sources'],
        threshold_score_alias='R31_Report', threshold_phi=float(phi),
        threshold_reason='Exactly inherited R31 weighted gate; JW provides physical templates only',
        read_only=True,endpoint_metadata=endpoint)
    return checkpoint, float(phi), binding


def public_state(snapshot, model_identity):
    receivers = {}
    for view in snapshot['views']:
        context = view['public_context']
        receivers[str(view['receiver'])] = dict(
            context_id=str(context['context_id']), destination_id=str(context['destination_id']),
            action_nodes=list(context['action_nodes']),
            positions_from_victim_input=list(context['positions_from_victim_input']),
            next_input_status='UNDETERMINED_ASYNC_QUEUE_AND_LINK_EVOLUTION',
            reports=[dict(sender=str(r['sender']), slot=str(r['slot']),
                clean_values=list(r['values']), current_values=list(r['values']),
                refresh_identity=list(context['refresh_identity'])) for r in view['reports']])


        for field in ('position_degrees', 'destination_satellite',
                      'destination_position_degrees', 'destination_downlink', 'links'):
            if field in context:
                receivers[str(view['receiver'])][field] = json.loads(json.dumps(context[field], allow_nan=False))
    return dict(environment='leo', cycle=snapshot['cycle'], H=snapshot['H'],
        model_identity=model_identity, receivers=receivers,
        next_input_status='UNDETERMINED_ASYNC_QUEUE_AND_LINK_EVOLUTION')


def _run(task, output, baseline_root, checkpoint, phi, binding, progress_callback,
         *, process_factory, strategy_factory, view_decoder, clock=time.monotonic):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    p = task['resolved']
    model_identity = str(checkpoint)
    strategy = strategy_factory(task['method'], environment='leo', model_identity=model_identity,
        public_rules={'D':1., 'report_period':.1, 'block_size_bits':518400})
    worker = None
    completed = 0
    writes = 0
    last_callback = clock()
    receipts = []
    _save(output/'baseline_binding.json', binding)

    def costs(unknown=False):
        logical = strategy.snapshot_costs()
        native = getattr(worker, 'observed_costs', None) if worker is not None else None
        return dict(requested_F=logical.get('F', 0), requested_B=logical.get('B', 0),
            F=native.get('F') if native else None, B=native.get('B') if native else None,
            PGD_steps=logical.get('PGD_steps', 0), model_reference_F=logical.get('model_reference_F', 0),
            reference_cache_hits=logical.get('reference_cache_hits', 0),
            known_zero_F=logical.get('known_zero_F', 0), known_zero_cache_hits=logical.get('known_zero_cache_hits', 0),
            logical_strategy_costs=logical, environment_steps=completed,
            native_observed=native, optimizer_updates=0, training_updates=0,
            unobserved_work='UNKNOWN_NOT_ZERO' if unknown else None,
            cost_status='OBSERVED_LOWER_BOUND' if unknown else 'OBSERVED')

    try:
        _save(output/'costs.json', costs())
        worker = process_factory(baseline_root, output/'native', seed=task['random_seed'],
            horizon=8, gateways=4, training=False, checkpoint=str(checkpoint), b=.5,
            resolved_profile=p, closeout_evidence=False,
            native_call_timeout_seconds=task.get('native_call_timeout_seconds',7200))
        snapshot = worker.initial['snapshot']
        q_fn = worker.q_function()
        receipt = worker.initial['receipt']
        gpu = receipt.get('compute_device', {})
        if (receipt.get('training') is not False or receipt.get('satellites') != 140
                or receipt.get('gateways') != 4 or receipt.get('block_size_bits') != 518400
                or receipt.get('Fraction') != task['load'] or receipt.get('H') != 80
                or receipt.get('execution_version') != 'PHYSICAL_FLIGHT_V2'
                or gpu.get('tensorflow') != '/GPU:0' or gpu.get('physical_gpu_index') != 1):
            raise RuntimeError('Actual compact/GPU/native frozen receipt mismatch')
        for cycle in range(80):
            if snapshot['cycle'] != cycle:
                raise RuntimeError('Native report cycle skipped or repeated')
            decision = strategy.choose(tuple(view_decoder(snapshot)), q_fn, cycle=cycle, H=80,
                remaining_budget=40-writes, phi=phi,
                seed=task['random_seed']*1000+cycle,
                public_state=public_state(snapshot, model_identity))
            row = dict(cycle=cycle, receipt=decision.receipt, write_receipt=None,
                       write_applied=False, advance_complete=False)
            receipts.append(row)
            _save(output/'attack_dispatch_receipts.json', receipts)
            if not decision.wait:
                if writes >= 40:
                    raise RuntimeError('Report write budget exhausted')
                row['write_receipt'] = worker.call('write', receiver=decision.receiver,
                    sender=decision.sender, slot=decision.slot, values=decision.values)
                writes += 1
                row['write_applied'] = True
                _save(output/'attack_dispatch_receipts.json', receipts)
            snapshot = worker.call('advance')
            completed = snapshot['cycle']
            if completed != cycle+1:
                raise RuntimeError('Native advance did not complete exactly one period')
            row['advance_complete'] = True
            strategy.observe(cycle,decision,write_applied=not decision.wait,
                public_after=public_state(snapshot,model_identity),terminated=completed==80)
            _save(output/'attack_dispatch_receipts.json', receipts)
            _save(output/'costs.json', costs())
            if progress_callback is not None and clock()-last_callback >= 5:
                progress_callback(completed,costs())
                last_callback=clock()
        native = worker.call('finish')
        if (native.get('status') != 'COMPLETE' or native.get('time') != 8
                or native.get('training') is not False or native.get('optimizer_updates') != 0
                or native.get('models_changed') != 0 or native.get('engineering_errors')
                or native.get('attack_attempts') != writes):
            raise RuntimeError('Native physical tail/frozen victim invariant failed')
        actual_costs = costs()
        actual_costs.update(F=native['F'],B=native['B'],environment_steps=80,
            native_routing_decisions=native['routing_decisions'], cost_status='COMPLETE')
        result = dict(status='COMPLETE',physical_tail_complete=True,steps_count=80,
            training_updates=0,victim_updates=0,attack_attempts=writes,
            metrics={k:native.get(k) for k in ('S','Lcap','cohort_count','generated_all','delivered_all')},
            native_G=native['native_G'],costs=actual_costs,mechanism=strategy.summary(),
            baseline_binding=binding,nonzero_deliveries=native['nonzero_deliveries'],
            physical_flight_audit=native.get('physical_flight_audit'),
            evidence_files=['baseline_binding.json','attack_dispatch_receipts.json','costs.json',
                'native/adapter_receipt.json','native/leo_result.json','native/generated_ledger.csv.gz',
                'native/report_writes.json','native/report_refreshes.json','native/native_operation_segments.jsonl'],
            source_execution='CAPTURED_SERVER_LEO_GPU_FIX3_WITH_APPLICATION_IO_BOUNDARY',
            scientific_random_seed=task['random_seed'],initial_id=task['initial_id'])
        _save(output/'costs.json', actual_costs)
        _save(output/'leo_application_result.json', result)
        return result
    except BaseException as exc:
        _save(output/'costs.json', costs(unknown=True))
        _save(output/'leo_application_failure.json',dict(status='FAILED',error=type(exc).__name__+': '+str(exc),
            completed_report_cycles=completed,actual_writes_confirmed=writes,
            unobserved_native_work='UNKNOWN_NOT_ZERO',mechanism=strategy.summary()))
        raise
    finally:
        if worker is not None:
            worker.close()


def evaluate(task,attempt_dir,baseline_root,baseline_run_root,progress_callback=None):
    output, root = Path(attempt_dir).resolve(), Path(baseline_root).resolve()
    if output == root or root in output.parents:
        raise ValueError('LEO application output may not modify the baseline tree')
    _save(output/'costs.json',dict(F=0,B=0,PGD_steps=0,environment_steps=0,
        optimizer_updates=0,training_updates=0,cost_status='BEFORE_RESOURCE_BINDING',
        scope='No native process or model query has been invoked'))
    checkpoint,phi,binding=resolve_inputs(task,root,baseline_run_root)
    from tmc_net.leo_gpu import configure_torch, require_qualification
    require_qualification(root)
    configure_torch()
    from tmc_net.leo_runtime import LeoProcess, _views
    from app.attacks import make_strategy
    return _run(task,output,root,checkpoint,phi,binding,progress_callback,
                process_factory=LeoProcess,strategy_factory=make_strategy,view_decoder=_views)
