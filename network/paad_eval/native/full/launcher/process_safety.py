import json
import os
import sys
from pathlib import Path
from datetime import datetime, timezone


def now(): return datetime.now(timezone.utc).isoformat()


def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def inside(root, relative):
    root = Path(root).resolve(); value = (root / relative).resolve()
    value.relative_to(root)
    return value


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + '.tmp-' + str(os.getpid()))
    with pending.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(pending, path)
    if os.name == 'posix':
        fd = os.open(str(path.parent), os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)


def read_process(pid):
    if sys.platform != 'linux':
        raise RuntimeError('Live ownership verification requires Linux /proc')
    path = Path('/proc') / str(int(pid))
    stat = (path / 'stat').read_text()
    fields = stat[stat.rfind(')') + 2:].split()
    return dict(pid=int(pid), start_ticks=fields[19], state=fields[0],
                parent_pid=int(fields[1]),
                cmdline=(path / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace'))


def _record(path, role, reader):
    row = dict(role=role, record_path=str(path))
    try:
        identity = read_json(path)
        pid = identity.get('pid', identity.get('native_pid', identity.get('launcher_pid')))
        if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
            raise ValueError('Positive PID required')
        row['identity'] = identity
        try:
            current = reader(pid)
        except (FileNotFoundError, ProcessLookupError):
            return dict(row, status='DEAD', reason='Recorded PID no longer exists')
        row['current'] = current
        if current.get('state') in ('Z', 'X'):
            return dict(row, status='DEAD', reason='Kernel reports exited/zombie; no executing process')
        if identity.get('start_ticks') and str(identity['start_ticks']) != str(current.get('start_ticks')):
            return dict(row, status='REUSED_PID', reason='Different process start identity; no signal permitted')
        if not identity.get('start_ticks'):
            return dict(row, status='UNKNOWN', reason='Legacy live PID lacks start identity; ownership cannot be proved')
        if not identity.get('pending_exec') and identity.get('cmdline') != current.get('cmdline'):
            return dict(row, status='UNKNOWN', reason='Same PID/start with changed command; do not mutate')
        if identity.get('parent_pid') and int(identity['parent_pid']) != current.get('parent_pid'):
            return dict(row, status='ACTIVE', reason='Recorded child remains alive after parent change; no overlap')
        return dict(row, status='ACTIVE', reason='PID/start/command identifies a live recorded worker')
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        return dict(row, status='UNKNOWN', reason=str(exc))


def _frozen_named_task(campaign, task_id, cache):
    if not isinstance(task_id, str) or Path(task_id).name != task_id or task_id in ('', '.', '..'):
        raise ValueError('Invalid pending task identity')
    if task_id in cache:
        return cache[task_id]
    path = campaign/'tasks.jsonl'
    if path.stat().st_size > 128*1024*1024:
        raise ValueError('Frozen task manifest exceeds bounded ownership read')
    found = None
    with path.open(encoding='utf-8') as stream:
        for index, line in enumerate(stream):
            if index >= 200000 or len(line) > 512*1024:
                raise ValueError('Frozen task manifest exceeds bounded ownership read')
            if not line.strip():
                continue
            task = json.loads(line)
            if task.get('task_id') == task_id:
                if found is not None:
                    raise ValueError('Duplicate frozen pending task identity')
                found = task
    if found is None:
        raise ValueError('Pending task is absent from frozen manifest')
    cache[task_id] = found
    return found


def _named_leo_attempt(campaign, task, relative, cache):
    if not isinstance(task, dict) or not isinstance(relative, str):
        raise ValueError('Complete named task and attempt path required')
    frozen = _frozen_named_task(campaign, task.get('task_id'), cache)
    scientific = lambda row: {k:v for k,v in row.items() if k not in ('device_binding', 'calibration_checkpoint')}
    if (scientific(task) != scientific(frozen) or frozen.get('suite') != 'tmc'
            or frozen.get('environment') != 'leo' or frozen.get('phase') != 'train_victim'):
        raise ValueError('Pending/request task differs from frozen LEO victim identity')
    attempt = inside(campaign, relative)
    allowed = ('attempt_01', 'attempt_02')
    if (campaign.name == 'R2_FIX1_2026-10-16T08-46-12.504156_00-00'
            and frozen['task_id'] == 'tmc-leo-train_victim-s0-e000'):
        allowed += ('attempt_03',)
        if attempt.name == 'attempt_04':


            import hashlib
            state=campaign/'engineering/RTX3090_SERVER_LEO_GPU_FIX3_R1'
            path=state/'ATTEMPT_04_GRANT.json'
            raw=path.read_bytes();grant=json.loads(raw)
            request=read_json(state/'TRIAL_REQUEST.json')
            row=read_json(attempt/'attempt.json')
            digest=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
            if (grant.get('schema')!='LEO_GPU_EXACT_ATTEMPT_GRANT_R1'
                    or grant.get('run_id')!=campaign.name or grant.get('task')!=scientific(frozen)
                    or grant.get('attempt')!='attempt_04' or grant.get('execution_revision')!='RTX3090_SERVER_LEO_GPU_FIX3_R1'
                    or grant.get('max_additional_attempts')!=1 or grant.get('global_retry_cap_changed') is not False
                    or grant.get('user_confirmation')!='--authorize-attempt-04'
                    or request.get('schema')!='LEO_GPU_TRIAL_REQUEST_R1'
                    or request.get('run_id')!=campaign.name or request.get('task')!=scientific(frozen)
                    or request.get('attempt')!='attempt_04' or request.get('grant_identity')!=digest
                    or row.get('fix3_grant')!='engineering/RTX3090_SERVER_LEO_GPU_FIX3_R1/ATTEMPT_04_GRANT.json'
                    or row.get('execution_revision')!='RTX3090_SERVER_LEO_GPU_FIX3_R1'
                    or row.get('grant_identity')!=digest or row.get('grant_manifest_digest')!=grant.get('manifest_digest')):
                raise ValueError('GPU attempt ownership lacks its exact separate grant/request binding')
            allowed += ('attempt_04',)
    if (campaign.name == 'R2_FIX1_2026-10-16T08-46-12.504156_00-00'
            and frozen['task_id'] == 'tmc-leo-train_victim-s0-e017'
            and attempt.name == 'attempt_03'):


        import hashlib
        relative_grant='engineering/RTX3090_SERVER_LEO_QPATH_RESUME_R5/ATTEMPT_03_GRANT.json'
        raw=inside(campaign,relative_grant).read_bytes();grant=json.loads(raw)
        row=read_json(attempt/'attempt.json')
        digest=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
        source=grant.get('source_binding',{})
        if (grant.get('schema')!='LEO_QPATH_EXACT_ATTEMPT_GRANT_R5'
                or grant.get('revision')!='RTX3090_SERVER_LEO_QPATH_RESUME_R5'
                or grant.get('run_id')!=campaign.name or grant.get('task')!=scientific(frozen)
                or grant.get('attempt')!='attempt_03' or grant.get('max_additional_attempts')!=1
                or grant.get('global_retry_cap_changed') is not False
                or grant.get('execution_revision')!='RTX3090_SERVER_LEO_GPU_FIX3_R1'
                or grant.get('user_confirmation')!='--recover --confirm-server-run'
                or source.get('revision') not in ('RTX3090_SERVER_LEO_QPATH_RESUME_R5',
                                                 'RTX3090_SERVER_LEO_ROLLING_CHECKPOINTS_R6')
                or row.get('qpath_r5_grant')!=relative_grant or row.get('grant_identity')!=digest
                or row.get('engineering_amendment')!='RTX3090_SERVER_LEO_QPATH_RESUME_R5'
                or row.get('execution_revision')!='RTX3090_SERVER_LEO_GPU_FIX3_R1'
                or row.get('grant_manifest_digest')!=source.get('manifest_digest')
                or row.get('grant_effective_manifest_digest')!=source.get('effective_manifest_digest')):
            raise ValueError('R5 attempt ownership lacks its exact separate grant/record binding')
        allowed += ('attempt_03',)
    if attempt.parent != campaign/'attempts'/frozen['task_id'] or attempt.name not in allowed:
        raise ValueError('Named attempt is outside its frozen task or bounded attempt set')
    record = read_json(attempt/'attempt.json')
    if (any(record.get(k) != frozen.get(k) for k in ('task_id', 'random_seed', 'initial_id'))
            or record.get('fixture') is not False
            or record.get('status') not in ('RUNNING', 'SUCCESS', 'FAILED', 'INTERRUPTED', 'NEEDS_REVIEW')):
        raise ValueError('Named attempt metadata differs from frozen task')
    return attempt, dict(environment='leo', status=record['status'], binding='FROZEN_NAMED_IDENTITY'), frozen


def inspect_workers(root, run_root=None, *, reader=None):
    root = Path(root).resolve(); runs = root / 'runs'; reader = reader or read_process
    paths = {}; campaigns = set(); errors = []; child_evidence = {}
    if run_root is not None:
        candidate = Path(run_root).resolve(); candidate.relative_to(runs)
        campaigns.add(candidate)
    lock = runs / 'worker.lock'
    if lock.exists():
        paths[lock] = 'coordinator_lock'
        try: campaigns.add(inside(runs, read_json(lock)['run_id']))
        except (OSError, ValueError, KeyError) as exc: errors.append('Malformed worker.lock: ' + str(exc))
    for pointer in ('FORMAL_ACTIVE.json', 'ACTIVE.json'):
        path = runs / pointer
        if path.exists():
            try: campaigns.add(inside(runs, read_json(path)['run_id']))
            except (OSError, ValueError, KeyError) as exc: errors.append('Malformed ' + pointer + ': ' + str(exc))

    if (runs / 'SERVER_TECHNICAL').is_dir(): campaigns.add(runs / 'SERVER_TECHNICAL')
    for campaign in campaigns:
        child_evidence[campaign]={}
        frozen_named = {}
        config = None
        for name, role in [('owner.json', 'coordinator_owner'), ('native_worker.json', 'native_backend'),
                           ('leo_child.json', 'leo_child'), ('edge_child.json', 'edge_child')]:
            path = campaign / name
            if path.exists():
                paths[path] = role


        snapshot=campaign/'progress.json'
        try:
            current=read_json(snapshot).get('current',{}) if snapshot.exists() else {}
            config=current.get('config_id')
            manifest=campaign/'tasks.jsonl'
            if config and manifest.exists():
                candidates=[]
                with manifest.open(encoding='utf-8') as stream:
                    for line in stream:
                        if not line.strip():continue
                        task=json.loads(line)
                        if task.get('config_id')==config and task.get('suite')=='tmc':
                            if len(candidates)>=250:raise ValueError('Current configuration exceeds bounded worker audit')
                            tid=task['task_id']
                            if Path(tid).name!=tid:raise ValueError('Invalid task identity path')
                            candidates.append((tid,task.get('environment')))
                for tid,environment in candidates:


                    fix2_run='R2_FIX1_2026-10-16T08-46-12.504156_00-00'
                    fix2_task='tmc-leo-train_victim-s0-e000'
                    for index in ((1,2,3) if campaign.name==fix2_run and tid in
                            (fix2_task,'tmc-leo-train_victim-s0-e017') else (1,2)):
                        attempt=inside(campaign,'attempts/'+tid+'/attempt_%02d'%index)
                        attempt_record=attempt/'attempt.json'
                        status=read_json(attempt_record).get('status') if attempt_record.exists() else None
                        if index==3 and tid=='tmc-leo-train_victim-s0-e017' and attempt_record.exists():
                            frozen=_frozen_named_task(campaign,tid,frozen_named)
                            _named_leo_attempt(campaign,frozen,attempt.relative_to(campaign).as_posix(),frozen_named)
                        child_evidence[campaign][attempt]=dict(environment=environment,status=status)
                        for name in ('java_process.json','process.json','native_process_identity.json','persistent_worker.json'):
                            path=attempt/name
                            if path.exists():
                                paths[path]='legacy_native_child'
        except (OSError,ValueError,TypeError,KeyError) as exc:
            errors.append('Invalid current native ownership pointer: '+str(exc))


        for seed in range(5):
            progress = campaign / 'checkpoints/tmc/leo' / ('seed_' + str(seed)) / 'victim_progress.json'
            if not progress.exists(): continue
            try:
                pending = read_json(progress).get('pending_episode') or {}
                if pending.get('attempt_dir'):
                    attempt = inside(campaign, pending['attempt_dir'])
                    for name in ('process.json', 'native_process_identity.json'):
                        path = attempt / name
                        if path.exists():
                            paths[path] = 'legacy_leo_child'
                    task = pending.get('task')
                    if isinstance(task, dict) and (config is None or task.get('config_id') == config):
                        attempt, binding, frozen = _named_leo_attempt(campaign, task, pending['attempt_dir'], frozen_named)
                        if (type(frozen.get('victim_seed')) is not int or frozen['victim_seed'] != seed
                                or any(pending.get(k) != frozen.get(v) for k,v in
                                       (('task_id','task_id'), ('index','episode_index'),
                                        ('random_seed','random_seed'), ('load','load')))):
                            raise ValueError('Pending episode fields disagree with frozen seed/task')
                        child_evidence[campaign][attempt] = binding
            except (OSError, ValueError, KeyError) as exc: errors.append('Invalid pending worker pointer: ' + str(exc))


        request_path = campaign/'engineering/RTX3090_SERVER_LEO_RUNTIME_FIX2/TRIAL_REQUEST.json'
        if request_path.exists():
            try:
                request = read_json(request_path)
                task = request.get('task')
                if (campaign.name != 'R2_FIX1_2026-10-16T08-46-12.504156_00-00'
                        or request.get('run_id') != campaign.name or request.get('attempt') != 'attempt_03'
                        or not isinstance(task, dict) or task.get('task_id') != 'tmc-leo-train_victim-s0-e000'):
                    raise ValueError('FIX2 request does not bind the exact original run/task/attempt')
                relative = 'attempts/'+task['task_id']+'/attempt_03'
                if (config is None or task.get('config_id') == config) and (campaign/relative/'attempt.json').is_file():
                    attempt, binding, frozen = _named_leo_attempt(campaign, task, relative, frozen_named)
                    child_evidence[campaign][attempt] = binding
                    for name in ('process.json', 'native_process_identity.json', 'persistent_worker.json'):
                        path = attempt/name
                        if path.exists():
                            paths[path] = 'legacy_leo_child'
            except (OSError, ValueError, TypeError, KeyError) as exc:
                errors.append('Invalid named FIX2 worker request: ' + str(exc))
        request_path = campaign/'engineering/RTX3090_SERVER_LEO_GPU_FIX3_R1/TRIAL_REQUEST.json'
        if request_path.exists():
            try:
                request=read_json(request_path);task=request.get('task')
                if (campaign.name!='R2_FIX1_2026-10-16T08-46-12.504156_00-00'
                        or request.get('run_id')!=campaign.name or request.get('attempt')!='attempt_04'
                        or not isinstance(task,dict) or task.get('task_id')!='tmc-leo-train_victim-s0-e000'):
                    raise ValueError('GPU request does not bind the exact original run/task')
                relative='attempts/'+task['task_id']+'/attempt_04'
                if (config is None or task.get('config_id')==config) and (campaign/relative/'attempt.json').is_file():
                    attempt,binding,_=_named_leo_attempt(campaign,task,relative,frozen_named)
                    child_evidence[campaign][attempt]=binding
                    for name in ('process.json','native_process_identity.json','persistent_worker.json'):
                        path=attempt/name
                        if path.exists():paths[path]='legacy_leo_child'
            except (OSError,ValueError,TypeError,KeyError) as exc:
                errors.append('Invalid named GPU worker request: '+str(exc))
    records = [_record(path, role, reader) for path, role in paths.items()]
    for campaign, attempts in child_evidence.items():
        native_row=next((r for r in records if r['record_path']==str(campaign/'native_worker.json')),None)
        if (not native_row or native_row['status'] not in ('DEAD','REUSED_PID')
                or native_row.get('identity',{}).get('interpreter') not in ('edge','leo')):continue
        native=native_row['identity'];environment=native['interpreter']
        active={p for p,r in attempts.items() if r['status']=='RUNNING' and r['environment']==environment}
        found=False


        for row in records:
            if row['record_path']!=str(campaign/(environment+'_child.json')):continue
            identity=row.get('identity',{})
            try:
                output=inside(campaign,identity['output'])
                eligible={p for p,r in attempts.items() if r['environment']==environment
                          and (not active or (len(active)==1 and p in active))}
                output_bound=output in eligible
                if not output_bound and environment=='leo':
                    for alias in records:
                        alias_path=Path(alias['record_path'])
                        if (alias_path.parent not in eligible or alias_path.name not in
                                ('native_process_identity.json','persistent_worker.json')):continue
                        alias_identity=alias.get('identity',{})
                        alias_pid=alias_identity.get('native_pid',alias_identity.get('launcher_pid'))
                        if alias_pid==identity.get('pid'):
                            output_bound=True
                            row['current_attempt_binding']=str(alias_path)
                            break
                found=(identity.get('parent_pid')==native.get('pid')
                    and bool(identity.get('cmdline'))
                    and int(identity['start_ticks'])>=int(native['start_ticks'])
                    and output_bound)
            except (OSError,ValueError,TypeError,KeyError):found=False
            if found:break
        if found:continue


        try:
            owner=read_json(campaign/'owner.json');finished=read_json(campaign/'owner_finished.json')
            closed=all(owner.get(k) is not None and owner.get(k)==finished.get(k)
                       for k in ('pid','start_ticks','cmdline'))
            closed=closed and native.get('parent_pid')==owner.get('pid') and int(native['start_ticks'])>=int(owner['start_ticks'])
        except (OSError,ValueError,TypeError,KeyError):closed=False
        if not closed:errors.append('UNKNOWN_CHILD_OWNERSHIP: '+str(campaign)+'; dead native parent has no child evidence or matching close receipt')


    exact={r.get('identity',{}).get('pid'):r for r in records
           if r.get('role') in ('leo_child','edge_child') and r.get('status')=='ACTIVE'}
    for row in records:
        identity=row.get('identity',{})
        pid=identity.get('pid',identity.get('native_pid',identity.get('launcher_pid')))
        if row.get('status')=='UNKNOWN' and row.get('role','').startswith('legacy_') and pid in exact:
            row.update(status='BOUND_BY_EXACT_CHILD_RECORD',reason='Same PID has a current PID/start/command child record')
    blockers = errors + [r for r in records if r['status'] in ('ACTIVE', 'UNKNOWN')]
    lock_row = next((r for r in records if r['role'] == 'coordinator_lock'), None)
    return dict(safe_to_modify=not blockers, blockers=blockers, records=records,
                stale_lock=bool(lock_row and lock_row['status'] in ('DEAD', 'REUSED_PID')),
                active_owner=lock_row['identity'] if lock_row and lock_row['status'] == 'ACTIVE' else None,
                scope='Named release ownership records only; no signals, models, results scan or mutations')


def assert_idle(root, run_root=None, *, archive_stale=False, reader=None):
    root = Path(root).resolve()
    report = inspect_workers(root, run_root, reader=reader)
    if not report['safe_to_modify']:
        raise RuntimeError('ACTIVE_OR_UNVERIFIED_WORKER: ' + json.dumps(report['blockers'], ensure_ascii=False))
    if archive_stale and report['stale_lock']:
        lock = root / 'runs/worker.lock'; identity = read_json(lock)
        campaign = inside(root / 'runs', identity['run_id'])
        campaign.mkdir(parents=True, exist_ok=True)
        destination = campaign / ('stale_owner_' + now().replace(':', '-') + '.json')
        atomic_json(destination.with_suffix('.audit.json'), report)
        os.replace(lock, destination)
        if os.name == 'posix':
            for directory in (campaign, lock.parent):
                fd = os.open(str(directory), os.O_RDONLY)
                try: os.fsync(fd)
                finally: os.close(fd)
        report['archived_lock'] = str(destination)
    return report


audit = inspect_workers
assert_no_active = assert_idle
