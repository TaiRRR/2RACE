from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys

ENGINEERING_REVISION = 'RTX3090_SERVER_R2_TMC_ORDER_FIX1'
SCHEMA = 'LEO_COMPLETE_CHECKPOINT_FIX1_V1'
MARKER = 'COMPLETE.json'
LEGACY_MARKER = 'LEGACY_READBACK_COMPLETE_FIX1.json'
ROOT = Path(__file__).resolve().parents[2]


class BoundaryInvalid(RuntimeError):
    pass


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    from launcher.common import atomic_json
    atomic_json(Path(path), value)


def sync_directory(path):
    if os.name == 'posix':
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def sync_files(path):
    for member in Path(path).iterdir():
        if member.is_symlink() or not member.is_file():
            raise BoundaryInvalid('Unexpected checkpoint member: ' + member.name)


        with member.open('rb+' if os.name == 'nt' else 'rb') as stream:
            os.fsync(stream.fileno())
    sync_directory(path)


def inside(root, path):
    root = Path(root).resolve()
    candidate = Path(path)
    candidate = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    candidate.relative_to(root)
    return candidate


def scientific_task(task):
    return {key: value for key, value in task.items() if key not in ('device_binding', 'calibration_checkpoint')}


def validate_attempt(task, root, attempt):
    from launcher.leo_fix2 import validate_attempt_name
    try:validate_attempt_name(root,task,attempt)
    except RuntimeError as exc:raise BoundaryInvalid(str(exc)) from exc
    record=read(attempt/'attempt.json')
    if any(record.get(key)!=task[key] for key in ('task_id','random_seed','initial_id')):
        raise BoundaryInvalid('Attempt identity differs from checkpoint task')
    if (root/'run.json').is_file():
        campaign=read(root/'run.json')
        if bool(record.get('fixture',False))!=bool(campaign.get('fixture',False)):
            raise BoundaryInvalid('Attempt fixture/production scope differs from campaign')
    frozen=None
    with (root/'tasks.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            item=json.loads(line)
            if item.get('task_id')==task['task_id']:frozen=item;break
    if frozen is None or scientific_task(frozen)!=scientific_task(task):
        raise BoundaryInvalid('Checkpoint task differs from frozen run manifest')


def validate_progress(progress, task, root, attempt, final):
    profile=_profile(task);index=task['episode_index']
    from tmc_net.leo_compact import profile_revision
    from suites.tmc_compact.profiles import victim_schedule
    if (progress.get('environment')!='leo' or progress.get('revision')!=profile_revision(profile)
            or progress.get('victim_seed')!=task['victim_seed'] or progress.get('next_episode') not in (index,index+1)
            or progress.get('training_profile')!={k:v for k,v in profile.items() if k!='load'}
            or progress.get('load_schedule')!=victim_schedule(profile)):
        raise BoundaryInvalid('Progress identity/profile/schedule mismatch; preserve prior boundary')
    pending=progress.get('pending_episode')
    if progress['next_episode']==index+1:
        if (pending is not None or inside(root,progress['checkpoint'])!=final
                or inside(root,progress['last_receipt'])!=attempt/'victim_training_receipt.json'):
            raise BoundaryInvalid('Published progress conflicts with recovered checkpoint/receipt')
    elif (not pending or pending.get('index')!=index or pending.get('task_id')!=task['task_id']
            or pending.get('random_seed')!=task['random_seed'] or pending.get('load')!=task['load']
            or inside(root,pending['attempt_dir'])!=attempt
            or (pending.get('task') is not None and scientific_task(pending['task'])!=scientific_task(task))):
        raise BoundaryInvalid('Pending reservation differs from completed checkpoint owner')


def _profile(task):
    from suites.tmc_compact.profiles import resolve, full_profile
    from tmc_net.leo_compact import validate_profile
    expected = resolve('leo', task.get('profile'), task['load'], task['victim_seed'],
                       b=task.get('b') if full_profile(task.get('profile')) else None)
    limit=expected['victim_episode_limit'];index=task['episode_index']
    if (task.get('environment') != 'leo' or task.get('phase') != 'train_victim'
            or task.get('profile') not in ('compact_train','full_train') or task.get('resolved', expected) != expected
            or type(index) is not int or index < 0 or (limit is not None and index >= limit)
            or task['load'] != (.25, .5, .75)[task['episode_index'] % 3]):
        raise BoundaryInvalid('Checkpoint task/profile identity mismatch')
    return validate_profile(expected)


def _metadata(path, task, *, context_override=None, terminal_override=None):
    profile = _profile(task)
    from tmc_net.leo_compact import boundary_identity
    identity = read(path / 'identity.json')
    context = read(path / 'boundary_context.json') if context_override is None else context_override
    terminal = read(path / 'terminal_result.json') if terminal_override is None else terminal_override
    source = identity.get('source_receipt', {})
    commit = read(ROOT / 'provenance/UPSTREAM_LOCK.json')['repos']['satellite_routing']['commit']
    if (context.get('task') != scientific_task(task)
            or identity.get('identity') != boundary_identity(profile)
            or identity.get('victim_seed') != task['victim_seed']
            or identity.get('resolved_profile') != profile
            or source.get('source_commit') != commit
            or source.get('random_seed') != task['random_seed']
            or source.get('resolved_profile') != profile
            or source.get('execution_version') != 'PHYSICAL_FLIGHT_V2'
            or source.get('training') is not True
            or source.get('satellites') != 140 or source.get('gateways') != 4
            or identity.get('last_reliable_boundary') != dict(time=profile['horizon'], cycle=profile['H'], complete_episode=True)
            or terminal.get('status') != 'COMPLETE' or terminal.get('time') != profile['horizon']
            or terminal.get('training') is not True or terminal.get('engineering_errors')
            or terminal.get('resolved_profile') != profile
            or terminal.get('execution_version') != 'PHYSICAL_FLIGHT_V2'
            or terminal.get('routing_decisions') != identity.get('native_routing_decisions')
            or terminal.get('optimizer_updates') != identity.get('optimizer_updates')):
        raise BoundaryInvalid('Checkpoint source/task/seed/profile/terminal mismatch')
    if profile.get('scale_revision'):
        count=identity.get('training_routing_decisions');limit=profile['victim_training_routing_decisions']
        if (type(count) is not int or not 0 < count <= limit
                or count > identity['native_routing_decisions']
                or identity.get('training_budget_limit') != limit
                or terminal.get('training_routing_decisions') != count
                or terminal.get('training_budget_limit') != limit
                or identity.get('training_budget_completed') is not (count == limit)
                or terminal.get('training_budget_completed') is not (count == limit)
                or type(task.get('next_victim_random_seed')) is not int
                or identity.get('next_episode_seed') != task['next_victim_random_seed']):
            raise BoundaryInvalid('Exact full routing-admission budget metadata mismatch')
    if context_override is None and identity.get('engineering_revision')!=ENGINEERING_REVISION:
        raise BoundaryInvalid('New checkpoint lacks FIX1 engineering identity')
    if context_override is None and identity.get('execution_revision') is not None:
        if (identity['execution_revision'] not in ('RTX3090_SERVER_LEO_RUNTIME_FIX2', 'RTX3090_SERVER_LEO_GPU_FIX3_R1')
                or context.get('execution_revision')!=identity['execution_revision']
                or terminal.get('execution_revision')!=identity['execution_revision']
                or source.get('execution_revision')!=identity['execution_revision']):
            raise BoundaryInvalid('LEO checkpoint execution revision closure mismatch')
    for key, total in (('episode_routing_decisions', 'routing_decisions'), ('episode_optimizer_updates', 'optimizer_updates')):
        if not isinstance(terminal.get(key), int) or not 0 <= terminal[key] <= terminal[total]:
            raise BoundaryInvalid('Invalid actual endpoint cost: ' + key)
    return identity, context, terminal


class DataOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {('numpy', 'ndarray'), ('numpy', 'dtype'),
                   ('numpy.core.multiarray', '_reconstruct'), ('numpy.core.multiarray', 'scalar'),
                   ('numpy._core.multiarray', '_reconstruct'), ('numpy._core.multiarray', 'scalar'),
                   ('numpy.core.numeric', '_frombuffer'), ('numpy._core.numeric', '_frombuffer')}
        if (module, name) not in allowed:
            raise BoundaryInvalid('Non-data pickle global refused: ' + module + '.' + name)
        return super().find_class(module, name)


def inspect_data(path):
    import h5py
    import numpy as np
    path = Path(path)
    identity = read(path / 'identity.json')
    with (path / 'training_state.pkl').open('rb') as stream:
        state = DataOnlyUnpickler(stream).load()
        if stream.read(1):
            raise BoundaryInvalid('Trailing training state bytes')
    profile = identity['resolved_profile']
    from tmc_net.leo_compact import boundary_format, validate_profile
    if profile.get('scale_revision'):
        profile=validate_profile(profile)
        endpoint = dict(time=profile['horizon'], cycle=profile['H'], complete_episode=True)
    else:
        endpoint = dict(time=8., cycle=80, complete_episode=True)
    expected_next_seed=identity.get('next_episode_seed') if profile.get('scale_revision') else identity['source_receipt']['random_seed']+1
    if (state.get('format') != boundary_format(profile)
            or state.get('resolved_profile') != profile or state.get('last_reliable_boundary') != endpoint
            or state.get('decisions') != identity['native_routing_decisions']
            or state.get('updates') != identity['optimizer_updates']
            or type(expected_next_seed) is not int or state.get('next_episode_seed') != expected_next_seed):
        raise BoundaryInvalid('Training-state identity/counters/terminal mismatch')
    if profile.get('scale_revision'):
        for key in ('training_routing_decisions','training_budget_limit','training_budget_completed'):
            if state.get(key) != identity.get(key):
                raise BoundaryInvalid('Serialized full routing budget differs from identity: '+key)
    if state.get('engineering_revision')!=identity.get('engineering_revision'):
        raise BoundaryInvalid('State/identity engineering revision mismatch')
    if state.get('execution_revision')!=identity.get('execution_revision'):
        raise BoundaryInvalid('State/identity execution revision mismatch')
    ids = set(identity.get('per_agent', {}))


    update_counts = state.get('per_agent_updates')
    if (len(ids) != 140 or set(state.get('replays', {})) != ids
            or not isinstance(update_counts, dict) or not set(update_counts).issubset(ids)
            or any(not isinstance(value, int) or isinstance(value, bool) or value < 0
                   for value in update_counts.values())):
        raise BoundaryInvalid('Expected exactly 140 independent agent states')
    expected = {sid + suffix for sid in ids for suffix in ('_q.h5', '_target.h5')}
    if {p.name for p in path.glob('*.h5')} != expected:
        raise BoundaryInvalid('Expected complete exact 280 H5 closure')
    random.Random().setstate(state['python_rng'])
    np.random.RandomState().set_state(state['numpy_rng'])
    rng = state['tf_generator']
    if not isinstance(rng['algorithm'], (int, np.integer)) or np.asarray(rng['state']).dtype.kind not in 'iu':
        raise BoundaryInvalid('Invalid serialized TF generator data')
    if not state.get('arrival_rngs') or not all(key in state['exploration'] for key in ('MAX_EPSILON','MIN_EPSILON','LAMBDA','decayRate')):
        raise BoundaryInvalid('Missing arrival/exploration RNG state')
    for saved_rng in state['arrival_rngs'].values():
        if saved_rng.get('bit_generator') != 'PCG64':
            raise BoundaryInvalid('Unrecognized native arrival generator')
        probe=np.random.PCG64();probe.state=saved_rng
    def numeric(value):
        array = np.asarray(value)
        if array.dtype.kind not in 'bifu' or not np.all(np.isfinite(array)):
            raise BoundaryInvalid('Nonfinite/non-numeric checkpoint data')
        return array
    files = []
    for sid in sorted(ids):
        agent = state['replays'][sid]
        meta = identity['per_agent'][sid]
        if (len(agent['buffer']) != meta['replay_count'] or len(agent['buffer']) > profile['replay_capacity']
                or agent['step'] != meta['routing_step'] or agent['target_counter'] != meta['target_counter']
                or update_counts.get(sid, 0) != meta['updates']):
            raise BoundaryInvalid('Replay/agent counter mismatch: ' + sid)
        for transition in agent['buffer']:
            if len(transition) != 5 or numeric(transition[0]).size != 28 or numeric(transition[3]).size != 28:
                raise BoundaryInvalid('Malformed replay transition')
            if int(transition[1]) not in range(4):
                raise BoundaryInvalid('Replay action outside native action space')
            numeric(transition[2])
        numeric(agent['epsilon'])
        for role in ('q', 'target'):
            filename = sid + '_' + role + '.h5'
            datasets = []
            with h5py.File(path / filename, 'r') as model:
                def check_links(group):
                    for key in group.keys():
                        if not isinstance(group.get(key,getlink=True),h5py.HardLink):
                            raise BoundaryInvalid('External/soft HDF5 link is not a closed checkpoint')
                        child=group[key]
                        if isinstance(child,h5py.Group):check_links(child)
                check_links(model)
                config = json.loads(model.attrs['model_config'])
                training = json.loads(model.attrs['training_config'])
                if config.get('class_name') != 'Sequential' or not training.get('optimizer_config'):
                    raise BoundaryInvalid('Missing Keras model/optimizer configuration: ' + filename)


                from tmc_net.leo_h5_weights import inspect_native_weights
                try:
                    inspect_native_weights(model, filename=filename)
                except ValueError as exc:
                    raise BoundaryInvalid(str(exc)) from exc
                from tmc_net.leo_h5_optimizer import inspect_native_optimizer, OptimizerInvalid
                try:
                    inspect_native_optimizer(model, filename=filename, role=role,
                        optimizer_arrays=agent.get('optimizer_arrays'),
                        optimizer_iterations=meta.get('optimizer_iterations'))
                except OptimizerInvalid as exc:
                    error = BoundaryInvalid(str(exc))
                    error.code, error.filename, error.role = exc.code, exc.filename, exc.role
                    error.optimizer_error = exc.as_dict()
                    raise error from exc
                def visit(name, obj):
                    if isinstance(obj, h5py.Dataset):
                        values = numeric(obj[()])
                        datasets.append(dict(name=name, shape=list(values.shape), dtype=str(values.dtype)))
                model.visititems(visit)
            files.append(dict(name=filename, bytes=(path/filename).stat().st_size, datasets=datasets))
    if sum(update_counts.values()) != state['updates']:
        raise BoundaryInvalid('Per-agent update sum mismatch')
    inventory=dict(h5_files=files, data_readback='all datasets; optimizer arrays exact; replay and RNG data checked',
                engineering_revision=state.get('engineering_revision'),
                engineering_revision_present='engineering_revision' in state,
                state_bytes=(path/'training_state.pkl').stat().st_size,
                identity_bytes=(path/'identity.json').stat().st_size,
                model_instances=0, environment_starts=0, optimizer_steps=0)
    if state.get('execution_revision'):inventory['execution_revision']=state['execution_revision']
    return inventory


def _inspection_python():
    return ROOT / '.venvs/leo' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def readback(path):
    from launcher.leo_fix2 import deadline_remaining
    remaining=deadline_remaining()
    if importlib.util.find_spec('h5py') is not None:
        return inspect_data(path)
    python = _inspection_python()
    if not python.is_file():
        raise BoundaryInvalid('Pure H5 inspector interpreter missing: ' + str(python))
    env = dict(os.environ, PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='-1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               TMC_CHECKPOINT_INSPECTOR_PARENT=str(os.getpid()))
    process = subprocess.run([str(python), str(Path(__file__).resolve()), '--inspect', str(Path(path).resolve())],
                             capture_output=True, text=True, timeout=min(180,remaining) if remaining is not None else 180, env=env)
    if process.returncode:
        raise BoundaryInvalid('Pure checkpoint readback failed: ' + process.stderr[-8000:])
    return json.loads(process.stdout)


def seal_checkpoint(path, task, attempt_relative, terminal):
    path = Path(path)

    if Path(attempt_relative).name in ('attempt_03', 'attempt_04'):
        run_root=os.environ.get('TMC_RUN_ROOT')
        if not run_root:raise BoundaryInvalid('FIX2 save lacks original campaign identity')
        validate_attempt(task,Path(run_root).resolve(),inside(run_root,attempt_relative))
    if (path/MARKER).exists():
        raise BoundaryInvalid('Completion marker already exists; never overwrite')
    execution=read(path/'identity.json').get('execution_revision')
    context=dict(task=scientific_task(task),attempt_dir=attempt_relative,engineering_revision=ENGINEERING_REVISION)
    if execution:context['execution_revision']=execution
    write(path/'boundary_context.json',context)
    write(path/'terminal_result.json', terminal)
    _metadata(path, task)
    sync_files(path)
    inventory = readback(path)
    members = {p.name: p.stat().st_size for p in path.iterdir() if p.is_file()}
    marker=dict(schema=SCHEMA, engineering_revision=ENGINEERING_REVISION,
          task=scientific_task(task), attempt_dir=attempt_relative, files=members, readback=inventory,
          linux_hardware_power_loss_test='NOT_RUN')
    if execution:marker['execution_revision']=execution
    write(path/MARKER,marker)
    sync_directory(path)
    return inventory


def validate_checkpoint(path, task, attempt_relative=None):
    path = Path(path)
    try:
        marker = read(path/MARKER)
        if (marker.get('schema') != SCHEMA or marker.get('task') != scientific_task(task)
                or marker.get('engineering_revision') != ENGINEERING_REVISION):
            raise BoundaryInvalid('Completion marker identity mismatch')
        identity, context, terminal = _metadata(path, task)
        if marker.get('execution_revision')!=identity.get('execution_revision'):
            raise BoundaryInvalid('Completion marker execution revision mismatch')
        if marker.get('attempt_dir') != context.get('attempt_dir') or (attempt_relative is not None and context['attempt_dir'] != attempt_relative):
            raise BoundaryInvalid('Checkpoint attempt ownership mismatch')
        if Path(context['attempt_dir']).name in ('attempt_03', 'attempt_04'):


            checkpoint_root=path.resolve().parents[4]
            validate_attempt(task,checkpoint_root,inside(checkpoint_root,context['attempt_dir']))
        members = {p.name:p.stat().st_size for p in path.iterdir() if p.name != MARKER and p.is_file()}
        if members != marker['files'] or any(p.is_symlink() or not p.is_file() for p in path.iterdir()):
            raise BoundaryInvalid('Checkpoint completion inventory mismatch')
        inventory = readback(path)
        if inventory != marker['readback']:
            raise BoundaryInvalid('Checkpoint actual data readback differs from completed boundary')
        return dict(identity=identity, context=context, terminal=terminal, marker=marker)
    except BoundaryInvalid:
        raise
    except Exception as exc:
        raise BoundaryInvalid('Invalid complete checkpoint: ' + str(exc)) from exc


def validate_committed_predecessor(checkpoint, run_root, progress, *, seed, episode_index, fixture=False):
    root=Path(run_root).resolve();checkpoint=inside(root,checkpoint)
    if (checkpoint/MARKER).is_file():
        task=read(checkpoint/'boundary_context.json')['task']
        validated=validate_checkpoint(checkpoint,task)
        if task['victim_seed']!=seed or task['episode_index']!=episode_index:
            raise BoundaryInvalid('Reliable predecessor episode/seed mismatch')
        return dict(status='FIX1_COMPLETE_BOUNDARY',task=task,identity=validated['identity'])
    receipt_path=inside(root,progress['last_receipt'])
    receipt=read(receipt_path);tid=receipt['task_id']
    if Path(tid).name!=tid:raise BoundaryInvalid('Invalid predecessor task ID')
    commit=read(root/'commits'/(tid+'.json'))
    result=read(inside(root,commit['result']));task=result.get('task',{})
    if (commit.get('status')!='SUCCESS' or commit.get('task_id')!=tid
            or result.get('status')!='SUCCESS' or result.get('task_id')!=tid
            or result.get('fixture',False) is not bool(fixture)
            or result.get('physical_episode_completed') is not True
            or task.get('task_id')!=tid or task.get('victim_seed')!=seed
            or task.get('episode_index')!=episode_index
            or receipt.get('status')!='COMPLETE' or receipt.get('physical_episode_completed') is not True
            or receipt.get('completed_episodes')!=episode_index+1
            or inside(root,receipt['checkpoint'])!=checkpoint
            or inside(root,result['checkpoint'])!=checkpoint):
        raise BoundaryInvalid('Legacy checkpoint lacks exact valid outer commit/receipt binding')
    frozen=None
    with (root/'tasks.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            item=json.loads(line)
            if item.get('task_id')==tid:
                frozen=item;break
    if frozen is None or scientific_task(frozen)!=scientific_task(task):
        raise BoundaryInvalid('Legacy committed identity differs from frozen run manifest')
    for key in ('random_seed','victim_seed','load','routing_decisions','optimizer_updates','time','completed_episodes'):
        if receipt.get(key)!=result.get(key):
            raise BoundaryInvalid('Legacy committed result and native receipt differ: '+key)
    identity,_,_=_metadata(checkpoint,task,
        context_override=dict(task=scientific_task(task)),terminal_override=receipt)
    inventory=readback(checkpoint)
    return dict(status='LEGACY_COMMITTED_R2_DATA_READBACK',task=task,identity=identity,
        original_commit=commit,readback=inventory,completion_marker_created=False,
        scope='Already valid scientific commit only; does not qualify uncommitted markerless saves')


def publish_directory(staging, final):
    staging, final = Path(staging), Path(final)
    if final.exists():
        raise BoundaryInvalid('Refusing to replace an existing final checkpoint')
    sync_directory(staging)
    staging.rename(final)
    sync_directory(final.parent)


def discover_completed_boundary(task, run_root, attempt_dir):
    if task.get('environment') != 'leo' or task.get('phase') != 'train_victim':
        return None
    _profile(task)
    root = Path(run_root).resolve()
    attempt = inside(root, attempt_dir)
    directory = root/'checkpoints/tmc/leo'/('seed_'+str(task['victim_seed']))
    final = directory/('victim_episode_%03d' % (task['episode_index']+1))
    staging = final.with_name(final.name+'.pending')
    if final.exists() and staging.exists():
        raise BoundaryInvalid('Both final and staging checkpoint exist; preserve both for review')
    checkpoint = final if final.exists() else staging
    receipt_path = attempt/'victim_training_receipt.json'
    if not checkpoint.exists():
        if receipt_path.exists():
            raise BoundaryInvalid('Training receipt refers to missing checkpoint')
        return None
    validate_attempt(task,root,attempt)

    if (checkpoint/MARKER).is_file():
        marker = read(checkpoint/MARKER)
        if marker.get('attempt_dir') != attempt.relative_to(root).as_posix():
            if marker.get('task') == scientific_task(task):
                return None
            raise BoundaryInvalid('Existing checkpoint belongs to a different task')
    else:


        if not (checkpoint/'identity.json').is_file():
            raise BoundaryInvalid('Incomplete checkpoint has no identity; explicit rollback review required')
        identity=read(checkpoint/'identity.json')
        if ('engineering_revision' in identity
                or any((checkpoint/name).exists() for name in ('boundary_context.json','terminal_result.json'))):
            raise BoundaryInvalid('Incomplete FIX1 checkpoint cannot use legacy migration')
        progress=read(directory/'victim_progress.json')
        if (('engineering_revision' in progress or 'task' in (progress.get('pending_episode') or {}))
                and not (attempt/LEGACY_MARKER).exists()):
            raise BoundaryInvalid('New engineering reservation cannot use original R2 migration')
        validate_progress(progress,task,root,attempt,final)
        terminal=read(attempt/'leo_result.json')
        identity,_,terminal=_metadata(checkpoint,task,
            context_override=dict(task=scientific_task(task)),terminal_override=terminal)
        inventory=readback(checkpoint)
        if inventory.get('engineering_revision_present'):
            raise BoundaryInvalid('New training state cannot use original R2 migration')
        saved=dict(identity=identity,terminal=terminal,legacy=dict(schema='LEO_ORIGINAL_R2_READBACK_QUALIFICATION_V1',
            engineering_revision=ENGINEERING_REVISION,task=scientific_task(task),
            attempt_dir=attempt.relative_to(root).as_posix(),checkpoint_target=final.relative_to(root).as_posix(),
            files={p.name:p.stat().st_size for p in checkpoint.iterdir() if p.is_file()},readback=inventory,
            source_completion_evidence=(attempt/'leo_result.json').relative_to(root).as_posix(),
            original_native_save_marker_existed=False,new_native_save_marker_created=False,
            qualification='Actual original R2 data fully read back now; metadata-only migration, no new episode',
            linux_hardware_power_loss_test='NOT_RUN'))
        if (attempt/LEGACY_MARKER).exists() and read(attempt/LEGACY_MARKER)!=saved['legacy']:
            raise BoundaryInvalid('Existing legacy qualification differs from current full readback')
    if (checkpoint/MARKER).exists():
        saved = validate_checkpoint(checkpoint, task, attempt.relative_to(root).as_posix())
    terminal = saved['terminal']
    profile=_profile(task)
    from tmc_net.leo_compact import profile_revision
    payload = dict(terminal, checkpoint=final.relative_to(root).as_posix(), completed_episodes=task['episode_index']+1,
        victim_seed=task['victim_seed'],random_seed=task['random_seed'],load=task['load'],
        revision=profile_revision(profile),environment='leo',phase='train_victim',converged=False,
        evidence_kind='REAL_ENVIRONMENT',identity='AUTHOR_INITIALIZED_ORIGINAL_FULL_ADAPTATION' if profile.get('scale_revision') else 'AUTHOR_INITIALIZED_COMPACT_ADAPTATION',task_id=task['task_id'],
        actual_physical_episode_complete=True,physical_episode_completed=True,
        checkpoints=[final.relative_to(root).as_posix()],engineering_revision=ENGINEERING_REVISION)
    if saved['identity'].get('execution_revision'):
        payload['execution_revision']=saved['identity']['execution_revision']
    payload['costs'] = dict(F=terminal.get('F',0),B=terminal.get('B',0),PGD_steps=0,environment_steps=profile['H'],
        native_routing_decisions=terminal['episode_routing_decisions'],optimizer_updates=terminal['episode_optimizer_updates'])
    if (attempt/'native_resource_receipt.json').exists():
        payload['resource_receipt']=read(attempt/'native_resource_receipt.json')
    if receipt_path.exists():
        prior = read(receipt_path)
        for key in ('task_id','checkpoint','completed_episodes','victim_seed','random_seed','load','status','time','routing_decisions','optimizer_updates','costs'):
            if prior.get(key) != payload[key]:
                raise BoundaryInvalid('Training receipt/checkpoint mismatch: '+key)
        if saved.get('legacy'):
            for key in ('revision','environment','phase','physical_episode_completed','identity'):
                if prior.get(key)!=payload[key]:raise BoundaryInvalid('Original R2 receipt identity mismatch: '+key)
            for key in terminal:
                if key not in ('status','identity') and prior.get(key)!=terminal[key]:
                    raise BoundaryInvalid('Original R2 receipt/actual terminal mismatch: '+key)
    if saved.get('legacy'):
        payload['_legacy_qualification_data']=saved['legacy']
        payload['legacy_qualification_marker']=(attempt/LEGACY_MARKER).relative_to(root).as_posix()
    payload.update(recovered_from_backend_receipt=True, recovered_without_new_physical_episode=True,
        native_episode_started_in_this_attempt=False, new_physical_episodes=0, recovery_optimizer_steps=0,
        recovery_inspection='data only; no Keras/model/TF/SimPy construction',
        recovery_checkpoint=checkpoint.relative_to(root).as_posix(),
        recovery_attempt=attempt.relative_to(root).as_posix())
    return payload


def finalize_completed_boundary(task, run_root, attempt_dir):
    payload = discover_completed_boundary(task,run_root,attempt_dir)
    if payload is None:
        return None
    root=Path(run_root).resolve(); attempt=inside(root,attempt_dir)
    checkpoint=inside(root,payload['recovery_checkpoint']); final=inside(root,payload['checkpoint'])
    directory=final.parent; progress_path=directory/'victim_progress.json'
    progress=read(progress_path) if progress_path.exists() else {}
    index=task['episode_index']; profile=_profile(task)
    from suites.tmc_compact.profiles import victim_schedule, victim_endpoint
    if progress:validate_progress(progress,task,root,attempt,final)
    if payload.get('_legacy_qualification_data'):
        qualification=payload.pop('_legacy_qualification_data')
        sync_files(checkpoint)
        marker=attempt/LEGACY_MARKER
        if not marker.exists():write(marker,qualification)
    if checkpoint != final:
        publish_directory(checkpoint,final)
    payload['recovery_checkpoint']=payload['checkpoint']
    receipt=attempt/'victim_training_receipt.json'

    if not receipt.exists():write(receipt,payload)
    if not (attempt/'cost.json').exists():write(attempt/'cost.json',payload['costs'])
    boundary=dict(progress,environment='leo',victim_seed=task['victim_seed'],revision=payload['revision'],
        engineering_revision=ENGINEERING_REVISION,next_episode=index+1,pending_episode=None,
        checkpoint=payload['checkpoint'],status='COMPLETE_EPISODE_BOUNDARY',last_receipt=receipt.relative_to(root).as_posix(),
        consumed_decisions=payload['routing_decisions'],consumed_updates=payload['optimizer_updates'],last_reliable_boundary=index,
        load_schedule=victim_schedule(profile),training_profile={k:v for k,v in profile.items() if k!='load'})
    if profile.get('scale_revision'):
        boundary.update(training_routing_decisions=payload['training_routing_decisions'],
                        training_budget_completed=payload['training_budget_completed'],
                        next_victim_random_seed=task['next_victim_random_seed'])
    if victim_endpoint(profile,index+1,payload.get('training_routing_decisions',0)):
        if payload['optimizer_updates']<=0:raise BoundaryInvalid('No updates at fixed endpoint; cannot freeze')
        identity=read(final/'identity.json')
        write(directory/'victim.json',dict(boundary,status='FIXED_ENDPOINT_FROZEN',completed_episodes=index+1,
            selection='exact routing training budget; complete physical endpoint' if profile.get('scale_revision') else 'fixed episode 30',validation_selection=False,
            initialization='pinned author 2GT weights; independent adaptation seed',source_commit=identity['source_receipt']['source_commit']))
    write(progress_path,boundary)
    write(attempt/'boundary_recovery.json',payload)
    return payload


if __name__ == '__main__':
    if sys.platform=='linux' and os.environ.get('TMC_CHECKPOINT_INSPECTOR_PARENT'):
        import ctypes,signal
        expected=int(os.environ['TMC_CHECKPOINT_INSPECTOR_PARENT'])
        if ctypes.CDLL(None).prctl(1,signal.SIGKILL,0,0,0)!=0 or os.getppid()!=expected:
            raise BoundaryInvalid('Inspector parent changed; no orphan data process may continue')
    parser=argparse.ArgumentParser(description='Data-only LEO HDF5/pickle inspector; no model imports')
    parser.add_argument('--inspect',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(inspect_data(args.inspect),allow_nan=False))
