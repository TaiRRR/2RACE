from __future__ import annotations
import csv
import io
import json
import math
from pathlib import Path
import shutil
import tarfile
import zipfile
from .metrics import Ledger
from .schedule import ProjectLock, TaskStore, atomic_json, now, tasks

ROOT_FILES = ('README.md', 'AGENTS.md', '.TMC_NETWORK_PILOT', 'pytest.ini', 'LOCAL_PILOT_REPORT.md',
              'METHOD_IMPLEMENTATION_MATRIX.csv', 'CONFIG_RESOLUTION.json', 'SOURCE_IMPORT_REPORT.md', 'RTX3090_SERVER_PREPARATION.md')
DIRECTORIES = ('src', 'tests', 'configs', 'docs', 'scripts', 'provenance', 'results', 'requirements')
LEDGERS = ('objects.jsonl', 'generated_ledger.csv')
LOCAL_UPSTREAM_COPY_SUFFIX = '.native_patch.py'
CONTROLS = ('runs/pilot/leo_victim_checkpoint.json', 'runs/pilot/leo_paad_checkpoint.json',
            'runs/pilot/checkpoints/edge/victim_training_budget.json',
            'runs/pilot/checkpoints/edge/paad_training_budget.json',
            'runs/pilot/checkpoints/leo/victim_training_progress.json',
            'runs/pilot/checkpoints/leo/paad_training_progress.json')


def _read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def _json(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode('utf-8')


def rebase_value(value, root):
    if isinstance(value, dict):
        return {key: rebase_value(item, root) for key, item in value.items()}
    if isinstance(value, list):
        return [rebase_value(item, root) for item in value]
    if not isinstance(value, str):
        return value
    normalized, prefix = value.replace('\\', '/'), str(root).replace('\\', '/').rstrip('/')
    if normalized.lower() == prefix.lower():
        return '.'
    if normalized.lower().startswith(prefix.lower()+'/'):
        return normalized[len(prefix)+1:]
    if normalized.startswith(('runs/', 'vendor/', 'src/', 'tests/', 'configs/', 'provenance/', 'exports/', 'requirements/')):
        return normalized
    return value


def _inside(root, value):
    path = (root / str(rebase_value(value, root)).replace('\\', '/')).resolve()
    if not path.is_relative_to(root/'runs/pilot'):
        raise ValueError('Checkpoint outside project pilot tree: '+str(value))
    return path


def _safe_file(path, root):
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError('Export refuses symlink/external file: '+str(path))
    return path.is_file()


def _local_upstream_copy(name):


    return str(name).replace('\\', '/').rsplit('/', 1)[-1].casefold().endswith(LOCAL_UPSTREAM_COPY_SUFFIX)


def checkpoint_files(root):
    root = Path(root).resolve()
    targets = [root/'runs/pilot/checkpoints/edge/victim_frozen.pt', root/'runs/pilot/checkpoints/edge/paad_frozen.pt']
    missing, controls, dependencies, selected = [], [], [], set()
    for name in CONTROLS:
        path = root/name
        if not path.is_file():
            if name in CONTROLS[:2]: missing.append(name)
            continue
        controls.append(name)
        for key, value in _read(path).items():
            if key in ('checkpoint', 'boundary_checkpoint') and value:
                targets.append(_inside(root, value))
    for target in sorted(set(targets)):
        relative = target.relative_to(root).as_posix()
        if not target.exists():
            missing.append(relative)
            continue
        if target.is_dir():
            native_models = [p for p in target.iterdir() if p.name.endswith(('_q.h5', '_target.h5'))]
            members = [target/name for name in ('training_state.pkl','identity.json') if (target/name).is_file()]
            if (sum(p.name.endswith('_q.h5') for p in native_models) != 140 or sum(p.name.endswith('_target.h5') for p in native_models) != 140
                    or not (target/'training_state.pkl').is_file() or not (target/'identity.json').is_file()):
                missing.append(relative+':INCOMPLETE_140_SATELLITE_TRAINING_STATE')


            delta = _read(root/'provenance/LEO_PORTABLE_CHECKPOINT.json') if (root/'provenance/LEO_PORTABLE_CHECKPOINT.json').is_file() else {}
            verified = (delta.get('status')=='VERIFIED_DELTA_RECONSTRUCTION'
                        and delta.get('exact_model_arrays') is True and delta.get('exact_optimizer_arrays') is True
                        and delta.get('author_identical_arrays_omitted') is True
                        and delta.get('license_permission_claim') is False
                        and _inside(root,delta.get('source_checkpoint','MISSING'))==target)
            if verified:
                payload = _inside(root,delta['payload_directory'])
                for name in delta.get('files',[]):
                    path = (payload/name).resolve()
                    if not path.is_relative_to(payload) or path.suffix=='.h5':
                        raise ValueError('Invalid portable LEO delta member')
                    if path.is_file(): members.append(path)
                    else: missing.append(path.relative_to(root).as_posix())
            else:
                missing.append(relative+':LEO_WEIGHT_RECONSTRUCTION_PAYLOAD_NOT_VERIFIED')
        elif target.suffix == '.pt': members = [target]
        else: raise ValueError('Unexpected checkpoint target: '+relative)
        selected.update(p for p in members if _safe_file(p, root))
        dependencies.append(dict(target=relative, files=[p.relative_to(root).as_posix() for p in sorted(members)]))
    return selected, dict(schema='EXPLICIT_CHECKPOINT_EXPORT_V2', controls=controls, dependencies=dependencies,
                          missing=sorted(set(missing)), states='Edge/PAAD original project states; LEO project training state plus verified numerical deltas, never unpickled by exporter',
                          leo_h5_files_bundled=False, leo_base_weights='Acquire exact official locked source weights then reconstruct; no redistribution permission asserted')


def _upload_full_ledger(path):
    start = path.parent/'start.json'
    task = _read(start).get('task', {}) if start.is_file() else {}
    selected=task.get('phase') == 'INTEGRATION' and task.get('seed') == 2000 and task.get('method') in ('CLEAN', 'R31_Report')
    if not selected: return False
    result=_read(path.parent/'result.json') if (path.parent/'result.json').is_file() else {}
    store=TaskStore(path.parent.parents[1])
    return result.get('status')=='COMPLETE' and store.exclusion_for(path.parent,task) is None


def files(root, mode='portable'):
    root = Path(root).resolve()
    if mode not in ('upload', 'portable'): raise ValueError('Unknown export mode')
    selected = {root/name for name in ROOT_FILES if (root/name).is_file()}
    for directory in DIRECTORIES:
        selected.update(p for p in (root/directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts
                        and p.suffix not in ('.pyc', '.pyo') and not p.name.endswith('.lock'))
    selected.update(p for p in (root/'tools').glob('*.py') if p.is_file())
    for p in (root/'runs/pilot').rglob('*'):
        if not p.is_file() or p.name.endswith(('.lock', '_state_private.json')) or _local_upstream_copy(p.name): continue
        if p.name in LEDGERS:
            if mode == 'portable' or _upload_full_ledger(p): selected.add(p)
        elif p.suffix in ('.json', '.jsonl', '.csv', '.txt', '.xml', '.cfg'): selected.add(p)
        elif p.suffix == '.log' and (mode == 'portable' or p.stat().st_size <= 1_000_000): selected.add(p)
    if mode == 'portable': selected.update(checkpoint_files(root)[0])
    return sorted(p for p in selected if not _local_upstream_copy(p.name) and _safe_file(p, root))


def ledger_audit(attempt):
    task = _read(attempt/'start.json')['task']
    result = _read(attempt/'result.json') if (attempt/'result.json').is_file() else {}
    receipt = dict(schema='REAL_LEDGER_EXPORT_AUDIT_V1', task_id=task['task_id'], task_status=result.get('status', 'UNCOMMITTED'),
                   sample_identity=task, audit_status='NOT_VERIFIED')
    exclusion=TaskStore(attempt.parents[1]).exclusion_for(attempt,task) if result.get('status')=='COMPLETE' else None
    if exclusion:
        receipt.update(task_status='COMPLETE_EXCLUDED_STRICT_RADIUS',original_result_status='COMPLETE',
                       validation_exclusion=exclusion['reason_code'],exclusion_evidence=exclusion['evidence'])
    path = next((attempt/name for name in LEDGERS if (attempt/name).is_file()), None)
    if path is None: return dict(receipt, audit_status='MISSING_LEDGER')
    receipt.update(ledger=path.name, ledger_bytes=path.stat().st_size, full_ledger_in_upload=_upload_full_ledger(path))
    try:
        ledger = Ledger(task.get('measure_start', 0), task['measure_end'], task['D'])
        rows, examples = 0, []
        with path.open(encoding='utf-8-sig', newline='') as stream:
            iterator = (json.loads(line) for line in stream) if path.suffix == '.jsonl' else csv.DictReader(stream)
            for row in iterator:
                rows += 1
                if len(examples) < 3: examples.append(row)
                if path.suffix == '.jsonl':
                    if row['event'] == 'generated': ledger.generate(row['id'], row['time'], row.get('source'))
                    else: ledger.event(row['id'], row['event'], row['time'])
                else:
                    ledger.generate(row['id'], float(row['generated_at']), row.get('source'))
                    if row['delivered_at']: ledger.event(row['id'], 'delivered', float(row['delivered_at']))
        actual = ledger.summary(task['horizon'])
        expected = {key: result.get(key) for key in ('generated', 'on_time', 'S', 'Lcap')}
        matched = result.get('status') == 'COMPLETE'
        for key in expected:
            if expected[key] is None and key == 'on_time': continue
            if actual.get(key) is None or expected[key] is None: matched = False
            elif not math.isclose(actual[key], expected[key], rel_tol=1e-9, abs_tol=1e-8): matched = False
        receipt.update(audit_status=('RECOMPUTED_EXCLUDED_STRICT_RADIUS' if exclusion else 'VERIFIED') if matched else 'RECOMPUTED_NOT_MATCHED_TO_COMPLETE_RESULT', total_rows=rows,
                       all_generated=len(ledger.objects), recomputed=actual, recorded=expected, first_three_actual_rows=examples,
                       verification='Every row parsed; unique IDs, actual delivery times, inclusive cohort and strict deadline independently checked. No hashes.')
    except (ValueError, KeyError, TypeError, OSError) as exc:
        receipt.update(audit_status='ERROR', error=type(exc).__name__+': '+str(exc))
    return receipt


def _payload(path, root, lock):
    if path.suffix != '.json': return None
    value = rebase_value(_read(path), root)
    if path.relative_to(root).as_posix() == 'configs/sources.json':
        for repo in value.get('repos', []):
            frozen = lock.get('repos', {}).get(repo['name'], {})
            if frozen.get('commit'): repo['ref'] = frozen['commit']
        value['status'] = 'PINNED_FETCH_REQUIRED_IN_EXPORTED_PROJECT'
    return _json(value)


def _recipe(lock):
    return dict(schema='PINNED_OFFICIAL_FETCH_RECIPE_V1', source_lock='provenance/UPSTREAM_LOCK.json',
                repos=[dict(name=name, url=v.get('url'), commit=v.get('commit'), transport=v.get('transport'),
                            repository_complete=v.get('repository_complete', True)) for name, v in lock.get('repos', {}).items()],
                commands=['python tools/download_sources.py --fetch --transport archive', 'python tools/setup_edge_source.py', 'python tools/setup_leo.py'],
                policy='Recorded official commit/raw URLs only. Preserve partial downloads and errors. Missing license is not permission to redistribute.',
                bundled_upstream=False, bundled_population_map=False, RTX3090_SERVER_tested=False)


def verify_archives(upload, portable):
    receipts = {}
    for kind, path in (('upload', upload), ('portable', portable)):
        if kind == 'upload':
            archive, prefix = zipfile.ZipFile(path), ''
            sizes, read = {i.filename: i.file_size for i in archive.infolist()}, archive.read
        else:
            archive, prefix = tarfile.open(path, 'r:gz'), 'TMC_NETWORK_PILOT/'
            sizes = {i.name: i.size for i in archive.getmembers() if i.isfile()}
            read = lambda name: archive.extractfile(name).read()
        try:
            manifest = json.loads(read(prefix+'EXPORT_MANIFEST.json'))
            expected = {prefix+i['path']: i['bytes'] for i in manifest['files']}
            actual = {n: s for n, s in sizes.items() if n != prefix+'EXPORT_MANIFEST.json'}
            if actual != expected: raise ValueError(kind+' archive inventory differs from manifest')
            if any('/../' in '/'+n or n.startswith(('/', '\\')) for n in sizes): raise ValueError('Unsafe archive path')
            if any(n.startswith(prefix+'vendor/') or '/.venvs/' in n or n.endswith(('_q.h5','_target.h5')) for n in sizes): raise ValueError('Excluded content in archive')
            if any(_local_upstream_copy(n) for n in sizes): raise ValueError('Local-only upstream native function copy in archive')
            if kind == 'portable':
                controls = json.loads(read(prefix+'provenance/EXPORT_CHECKPOINT_INVENTORY.json'))
                for dependency in controls['dependencies']:
                    for name in dependency['files']:
                        if prefix+name not in sizes: raise ValueError('Missing checkpoint member: '+name)
                for name in controls['controls']:
                    for key, value in json.loads(read(prefix+name)).items():
                        if key in ('checkpoint', 'boundary_checkpoint') and value and ('\\' in value or ':' in value or value.startswith('/')):
                            raise ValueError('Nonportable checkpoint pointer: '+value)
            receipts[kind] = dict(status='ARCHIVE_CONTENT_VERIFIED', files=len(actual), bytes=Path(path).stat().st_size,
                                  evidence='Manifest membership/lengths and relative checkpoint pointers; no Linux execution')
        finally: archive.close()
    return receipts


def _tar_bytes(archive, name, data):
    info = tarfile.TarInfo('TMC_NETWORK_PILOT/'+name)
    info.size, info.mode = len(data), 0o644
    archive.addfile(info, io.BytesIO(data))


def make_exports(root):
    root = Path(root).resolve()
    if not (root/'.TMC_NETWORK_PILOT').is_file(): raise ValueError('Independent project marker required')


    with ProjectLock(root):
        plan_path = root/'configs/experiment_plan.json'
        if plan_path.is_file():
            from .cli import summarize
            summarize(root, tasks(_read(plan_path)))
        return _make_exports_locked(root)


def _make_exports_locked(root):
    output = root/'exports'; output.mkdir(exist_ok=True)
    snapshot = output/now().replace(':', '').replace('.', ''); snapshot.mkdir()
    lock = _read(root/'provenance/UPSTREAM_LOCK.json') if (root/'provenance/UPSTREAM_LOCK.json').is_file() else {}
    _, checkpoints = checkpoint_files(root)
    extras = {'provenance/EXPORT_CHECKPOINT_INVENTORY.json': _json(checkpoints), 'provenance/PINNED_OFFICIAL_FETCH_RECIPE.json': _json(_recipe(lock))}
    audits = []
    for start in sorted((root/'runs/pilot/tasks').glob('*/attempt-*/start.json')):
        audit = ledger_audit(start.parent); audits.append(audit)
        extras[(start.parent.relative_to(root)/'export_ledger_audit.json').as_posix()] = _json(rebase_value(audit, root))
    gate = root/'provenance/VALIDATION_GATE.json'
    gate_record=_read(gate) if gate.is_file() else {}
    local_status = gate_record.get('status', 'PARTIAL_READY')
    blockers = list(checkpoints['missing']) + [a['task_id']+':LEDGER_AUDIT_NOT_VERIFIED' for a in audits if a['task_status']=='COMPLETE' and a['audit_status']!='VERIFIED']
    blockers.extend(gate_record.get('blockers',[]))
    resources=dict(gate_record.get('resource_summary',{}),path='provenance/RESOURCE_SUMMARY.json',
                   present=(root/'provenance/RESOURCE_SUMMARY.json').is_file())
    resources.setdefault('status','NOT_GENERATED' if not resources['present'] else 'NOT_VERIFIED_BY_CURRENT_REPORT')
    if not resources['present'] or resources.get('status')!='CURRENT_RECORDED_ATTEMPTS': blockers.append('RESOURCE_SUMMARY_MISSING_OR_STALE_FOR_CURRENT_ATTEMPTS')
    numerical=gate_record.get('numerical_contract',{})
    local_contract=dict(core_pipeline_status=gate_record.get('core_pipeline_status'),current_main_contract=gate_record.get('current_main_contract'),
                        historical_training_writes=numerical.get('training_recorded_writes'),historical_training_strict_excess=numerical.get('training_strict_excess_writes'),
                        historical_training_maximum_norm=numerical.get('training_maximum_norm'),all_work_strict_radius_verified=numerical.get('all_work_strict_radius_verified',False))
    if len(lock.get('repos', {})) != 5: blockers.append('FIVE_PUBLIC_SOURCE_COMMITS_NOT_ALL_LOCKED')
    blockers=list(dict.fromkeys(blockers))
    paths = {'upload': snapshot/'TMC_LOCAL_PILOT_UPLOAD.zip', 'portable': snapshot/'TMC217_PORTABLE_PENDING_SERVER_TEST.tar.gz'}
    for mode in paths:
        selected, prepared, inventory = files(root, mode), {}, []
        for path in selected:
            name = path.relative_to(root).as_posix()
            if name in extras: continue
            data = _payload(path, root, lock)
            if data is not None: prepared[name] = data
            inventory.append(dict(path=name, bytes=len(data) if data is not None else path.stat().st_size))
        inventory.extend(dict(path=name, bytes=len(data)) for name, data in extras.items())
        manifest = dict(schema='TMC_EXPORT_V2', created_utc=now(), project='TMC_NETWORK_PILOT', mode=mode, status='PENDING_SERVER_TEST',
                        local_status=local_status, RTX3090_SERVER_tested=False, runnable_claim=False, private_handoff=True, blockers=blockers,
                        linux_test_status='NOT_RUN',local_contract=local_contract,resource_summary=resources,
                        upstream_source_bundled=False,upstream_author_weights_bundled=False,upstream_license_permission_claim=False,
                        local_native_function_copies_bundled=False,
                        native_function_reconstruction='Pinned official SimulationRL.py plus src/tmc_net/leo_handover.py; local *.native_patch.py audit copies excluded',
                        license_scope='No upstream redistribution permission asserted; pinned official acquisition and delta reconstruction are separate from permission',
                        checkpoint_binaries_included=mode=='portable', full_ledgers='All evaluation/training ledgers' if mode=='portable' else 'Integration CLEAN/R31_Report seed2000 per environment; all other attempts have small recomputed audits',
                        required_next_step='After explicit deployment approval: fetch pinned sources/assets, install, then Linux doctor/server-smoke; no formal execution authorized',
                        exclusions=['venvs', 'runtime binaries', 'credentials', 'historical source', 'upstream source mirror', 'population map'],
                        json_paths='Project absolute and Windows relative paths rebased in archive copies only', files=sorted(inventory, key=lambda i:i['path']))
        atomic_json(snapshot/(mode.upper()+'_EXPORT_MANIFEST.json'), manifest)
        if mode == 'upload':
            with zipfile.ZipFile(paths[mode], 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
                for path in selected:
                    name = path.relative_to(root).as_posix()
                    if name in extras: continue
                    if name in prepared: archive.writestr(name, prepared[name])
                    else: archive.write(path, name)
                for name, data in {**extras, 'EXPORT_MANIFEST.json': _json(manifest)}.items(): archive.writestr(name, data)
        else:
            with tarfile.open(paths[mode], 'x:gz') as archive:
                for path in selected:
                    name = path.relative_to(root).as_posix()
                    if name in extras: continue
                    if name in prepared: _tar_bytes(archive, name, prepared[name])
                    else: archive.add(path, arcname='TMC_NETWORK_PILOT/'+name, recursive=False)
                for name, data in {**extras, 'EXPORT_MANIFEST.json': _json(manifest)}.items(): _tar_bytes(archive, name, data)
    verification = verify_archives(paths['upload'], paths['portable'])
    atomic_json(snapshot/'ARCHIVE_VERIFICATION.json', verification)
    for path in paths.values(): shutil.copy2(path, output/path.name)
    receipt = dict(snapshot=str(snapshot), **{k:str(v) for k,v in paths.items()}, verification=verification, blockers=blockers,
                   local_status=local_status,local_contract=local_contract,resource_summary=resources,linux_test_status='NOT_RUN',RTX3090_SERVER_tested=False)
    atomic_json(output/'LATEST.json', receipt)
    return receipt
