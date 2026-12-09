from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
from html import escape
import itertools
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import statistics
import uuid
import zipfile

REVISION = 'RTX3090_SERVER_ORIGINAL_FULLSCALE_R7'
MAX_JSON = 32 * 1024 * 1024
MAX_JSONL_ROW = 1024 * 1024
GROUP = ('environment', 'load', 'b', 'method')
SEED_GROUP = GROUP + ('victim_seed',)
METRICS = ('S', 'Lcap', 'G', 'generated', 'attack_attempts', 'F', 'B', 'wall_seconds')
SUCCESS = 'SUCCESS'
EXPECTED_EPISODES = 50
EXPECTED_SEEDS = set(range(5))


def _now():
    return datetime.now(timezone.utc).isoformat()


def _inside(base, value):
    if not isinstance(value, str) or not value or any(c in value for c in ('\\', '\0', ':')):
        raise ValueError('Invalid relative evidence path')
    parts = PurePosixPath(value).parts
    if value.startswith('/') or value != '/'.join(parts) or any(p in ('.', '..') for p in parts):
        raise ValueError('Evidence path escapes its run')
    path = Path(base)
    for part in parts:
        path /= part
        if path.is_symlink():
            raise ValueError('Symlink evidence is not accepted')
    path.resolve().relative_to(Path(base).resolve())
    return path


def _read(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_JSON:
        raise ValueError('Bounded regular JSON evidence required: ' + str(path))
    return json.loads(path.read_text(encoding='utf-8-sig'),
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite JSON constant')))


def _jsonl(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError('Regular JSONL required: ' + str(path))
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if len(line) > MAX_JSONL_ROW:
                raise ValueError('Oversized JSONL row')
            if line.strip():
                yield json.loads(line)


def _atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    with temporary.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _science(task):
    return {k: v for k, v in task.items() if k not in ('device_binding', 'calibration_checkpoint')}


def _full_task(task):
    return (task.get('suite') == 'tmc' and str(task.get('profile', '')).startswith('full_')
            and task.get('protocol_revision') == REVISION)


def _key(task, seed=False):
    b = task.get('b', task.get('resolved', {}).get('b'))
    if task.get('method') == 'CLEAN':
        b = 0
    if not isinstance(b, (int, float)) or isinstance(b, bool) or not math.isfinite(b):
        raise ValueError('Full task lacks explicit finite attack budget b')
    fields = (task.get('environment'), task.get('load'), b, task.get('method'))
    if seed:
        fields += (task.get('victim_seed'),)
    return fields


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _render(value):
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return value


def _csv(path, rows, fields):
    with Path(path).open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            safe = {}
            for field in fields:
                value = _render(row.get(field))
                if isinstance(value, str) and value.startswith(('=', '+', '-', '@', '\t', '\r')):
                    value = "'" + value
                safe[field] = value
            writer.writerow(safe)


def _xml_text(value):
    value = str(value)
    value = ''.join(c for c in value if c in '\t\n\r' or 0x20 <= ord(c) <= 0xD7FF
                    or 0xE000 <= ord(c) <= 0xFFFD or 0x10000 <= ord(c) <= 0x10FFFF)
    if len(value) > 32700:
        value = value[:32620] + ' [XLSX cell truncated; complete value remains in CSV]'
    return escape(value)


def _column(index):
    value = ''
    while index:
        index, rem = divmod(index - 1, 26)
        value = chr(65 + rem) + value
    return value


def _xlsx(path, sheets):
    ns = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
    rel = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
    with zipfile.ZipFile(path, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as book:
        overrides = ''.join('<Override PartName="/xl/worksheets/sheet%d.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' % i
                            for i in range(1, len(sheets) + 1))
        book.writestr('[Content_Types].xml', '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                      '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                      '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                      '<Default Extension="xml" ContentType="application/xml"/>'
                      '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
                      + overrides + '</Types>')
        book.writestr('_rels/.rels', '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                      '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                      '<Relationship Id="rId1" Type="' + rel + '/officeDocument" Target="xl/workbook.xml"/>'
                      '</Relationships>')
        sheet_nodes = ''.join('<sheet name="%s" sheetId="%d" r:id="rId%d"/>' % (escape(name, quote=True), i, i)
                              for i, (name, _, _) in enumerate(sheets, 1))
        book.writestr('xl/workbook.xml', '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                      '<workbook xmlns="' + ns + '" xmlns:r="' + rel + '"><sheets>' + sheet_nodes + '</sheets></workbook>')
        book.writestr('xl/_rels/workbook.xml.rels', '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                      '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                      + ''.join('<Relationship Id="rId%d" Type="%s/worksheet" Target="worksheets/sheet%d.xml"/>' % (i, rel, i)
                                for i in range(1, len(sheets) + 1)) + '</Relationships>')
        for index, (name, fields, rows) in enumerate(sheets, 1):
            if len(rows) + 1 > 1048576 or len(fields) > 16384:
                raise ValueError('XLSX sheet exceeds standard Excel dimensions; CSV files retained')
            with book.open('xl/worksheets/sheet%d.xml' % index, 'w', force_zip64=True) as stream:
                stream.write(('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><worksheet xmlns="' + ns
                              + '"><sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
                              '</sheetView></sheetViews><sheetData>').encode('utf-8'))
                values_iter = itertools.chain([fields], ([row.get(k) for k in fields] for row in rows))
                for row_index, values in enumerate(values_iter, 1):
                    cells = []
                    for col_index, raw in enumerate(values, 1):
                        value = _render(raw)
                        address = _column(col_index) + str(row_index)
                        if value is None:
                            cells.append('<c r="%s"/>' % address)
                        elif isinstance(value, bool):
                            cells.append('<c r="%s" t="b"><v>%d</v></c>' % (address, int(value)))
                        elif _finite(value):
                            cells.append('<c r="%s" t="n"><v>%s</v></c>' % (address, value))
                        else:
                            cells.append('<c r="%s" t="inlineStr"><is><t xml:space="preserve">%s</t></is></c>' % (address, _xml_text(value)))
                    stream.write(('<row r="%d">%s</row>' % (row_index, ''.join(cells))).encode('utf-8'))
                stream.write(('</sheetData><autoFilter ref="A1:%s%d"/></worksheet>' % (_column(len(fields)), len(rows) + 1)).encode('utf-8'))


def _planned(run):
    expected = {}
    static = {}
    chains = []
    digest = hashlib.sha256()
    for node in _jsonl(run / 'plan.jsonl'):
        digest.update(json.dumps(node, sort_keys=True, ensure_ascii=True, allow_nan=False,
                                 separators=(',', ':')).encode('utf-8') + b'\n')
        if node.get('kind') == 'BUDGET_CHAIN':
            chains.append(node)
            continue
        if node.get('kind') != 'TASK' or not isinstance(node.get('task'), dict):
            raise ValueError('Malformed fullscale plan node')
        task = node['task']
        tid = task.get('task_id')
        if not _full_task(task) or tid in static:
            raise ValueError('Plan contains compact/nonfull/duplicate task')
        static[tid] = task
        if task.get('phase') == 'evaluate':
            expected[tid] = task
    registered = {}
    for task in _jsonl(run / 'tasks.jsonl'):
        tid = task.get('task_id')
        if not _full_task(task) or tid in registered:
            raise ValueError('Registered manifest contains compact/nonfull/duplicate task')
        if tid in static and _science(task) != _science(static[tid]):
            raise ValueError('Registered scientific task differs from immutable plan')
        registered[tid] = task
    if not set(static).issubset(registered):
        raise ValueError('Static fullscale plan tasks are missing from registered manifest')
    return expected, static, registered, chains, digest.hexdigest()


def _result(run, task, commit):
    tid = task['task_id']
    if commit.get('task_id') != tid or commit.get('status') != SUCCESS:
        raise ValueError('Durable commit is not successful for its frozen task')
    relative = commit.get('result')
    path = _inside(run, relative)
    parts = PurePosixPath(relative).parts
    if (len(parts) != 4 or parts[:2] != ('attempts', tid)
            or re.fullmatch(r'attempt_[0-9]{2,}', parts[2]) is None or parts[-1] != 'result.json'):
        raise ValueError('Committed result path does not belong to the frozen task')
    result = _read(path)
    if (result.get('task_id') != tid or result.get('status') != SUCCESS
            or result.get('fixture', False) is not False or result.get('physical_episode_completed') is not True
            or _science(result.get('task', {})) != _science(task)):
        raise ValueError('Committed physical completion/scientific identity is invalid')
    return result


def _episode(task, result):
    row = dict(zip(SEED_GROUP, _key(task, seed=True)))
    row.update(task_id=task['task_id'], episode_index=task['episode_index'],
               initial_id=task['initial_id'], random_seed=task['random_seed'],
               status='SUCCESS_COMMITTED', profile=task['profile'],
               protocol_revision=task['protocol_revision'])
    metrics = result.get('metrics', result)
    if not isinstance(metrics, dict):
        raise ValueError('Evaluation metrics are not a mapping')
    for name in METRICS:
        value = metrics.get(name, result.get(name))
        if name == 'G':
            value = result.get('native_G', value)
        if name == 'wall_seconds':
            value = result.get('elapsed_seconds', value)
        if name in ('S', 'Lcap') and not _finite(value):
            raise ValueError('Committed evaluation lacks finite ' + name)
        row[name] = value if _finite(value) else None
    row['costs_json'] = result.get('costs', {})
    return row


def _summaries(expected, episodes):
    planned = defaultdict(list)
    observed = defaultdict(list)
    for task in expected.values():
        planned[_key(task, seed=True)].append(task)
    for row in episodes:
        observed[tuple(row[field] for field in SEED_GROUP)].append(row)
    per_seed = []
    grouped = defaultdict(list)
    for key, tasks in sorted(planned.items()):
        rows = observed.get(key, [])
        indexes = {task['episode_index'] for task in tasks}
        initial = {(task['initial_id'], task['random_seed']) for task in tasks}
        planned_ok = (len(tasks) == EXPECTED_EPISODES and indexes == set(range(EXPECTED_EPISODES))
                      and len(initial) == EXPECTED_EPISODES)
        valid_ids = {row['task_id'] for row in rows}
        complete = planned_ok and valid_ids == {task['task_id'] for task in tasks}
        status = ('COMPLETE_50_INITIAL_STATES' if complete else 'INVALID_PLANNED_REPETITIONS' if not planned_ok
                  else 'NOT_RUN' if not rows else 'INCOMPLETE_NOT_FORMAL_ESTIMATE')
        row = dict(zip(SEED_GROUP, key))
        row.update(expected_episodes=len(tasks), valid_episodes=len(rows), missing_episodes=len(tasks) - len(rows),
                   distinct_initial_states=len({(x['initial_id'], x['random_seed']) for x in rows}),
                   status=status, complete_50=complete)
        for name in ('S', 'Lcap'):

            row[name + '_observed_mean'] = statistics.mean(x[name] for x in rows) if rows else None
            row[name + '_mean'] = row[name + '_observed_mean'] if complete else None
            row[name + '_sample_sd'] = statistics.stdev(x[name] for x in rows) if complete else None
        per_seed.append(row)
        grouped[key[:4]].append(row)
    summary = []
    for key, values in sorted(grouped.items()):
        complete = {row['victim_seed'] for row in values} == EXPECTED_SEEDS and all(row['complete_50'] for row in values)
        row = dict(zip(GROUP, key))
        row.update(expected_seeds=5, completed_seeds=sum(x['complete_50'] for x in values),
                   valid_episodes=sum(x['valid_episodes'] for x in values), expected_episodes=250,
                   status='COMPLETE_5_SEED_MEANS' if complete else 'INCOMPLETE_NOT_FORMAL_ESTIMATE',
                   sd_definition='sample standard deviation of the five 50-state seed means')
        for metric in ('S', 'Lcap'):
            values_m = [x[metric + '_mean'] for x in values] if complete else []
            mean = statistics.mean(values_m) if complete else None
            sd = statistics.stdev(values_m) if complete else None
            row[metric + '_mean'] = mean
            row[metric + '_sample_sd'] = sd
            row[metric + '_mean_plus_minus_sd'] = ('%.6f (±%.6f)' % (mean, sd)) if complete else None
        summary.append(row)
    return per_seed, summary


def _attempts(run, registered, commits):
    rows = []
    costs = []
    for path in sorted((run / 'attempts').glob('*/*/attempt.json')):
        try:
            value = _read(path)
            tid = value.get('task_id')
            if tid not in registered or path.parent.parent.name != tid:
                raise ValueError('Attempt is outside the registered fullscale manifest')
            task = registered[tid]
            result_path = (commits.get(tid) or {}).get('result')
            used = result_path == str((path.parent / 'result.json').relative_to(run))
            row = dict(task_id=tid, attempt=path.parent.name, phase=task['phase'],
                       **dict(zip(SEED_GROUP, _key(task, seed=True))),
                       status=value.get('status', 'UNKNOWN'), contributes_to_committed_result=used,
                       wall_seconds=value.get('wall_seconds'),
                       wall_seconds_status='MEASURED' if _finite(value.get('wall_seconds')) else value.get('interrupted_wall_seconds_status', 'NOT_MEASURED'),
                       error=value.get('error'), previous_status=value.get('previous_status'),
                       failure_history_json=value.get('failure_history', []), metadata_recoveries_json=value.get('metadata_recoveries', []),
                       attempt_record=str(path.relative_to(run)))
            rows.append(row)
            for name in ('cost.json', 'costs.json', 'failure_cost.json', 'consumed_progress.json'):
                cost_path = path.parent / name
                if cost_path.exists():
                    cost = _read(cost_path)
                    costs.append(dict(task_id=tid, attempt=path.parent.name, status=row['status'],
                                      contributes_to_committed_result=used, cost_record=str(cost_path.relative_to(run)),
                                      cost_json=cost, policy='All measured failed/interrupted/successful attempt costs retained'))
        except Exception as exc:
            rows.append(dict(task_id=path.parent.parent.name, attempt=path.parent.name,
                             status='INVALID_ATTEMPT_RECORD', error=str(exc), attempt_record=str(path.relative_to(run))))
    return rows, costs


def _pending(run):
    path = run / 'PENDING_FINAL_OURS.json'
    if not path.exists():
        return [dict(method='FINAL_OURS', phase='evaluate', count=2500, status='PENDING_FINAL_OURS_BINDING'),
                dict(method='FINAL_OURS', phase='technical', count=2, status='PENDING_FINAL_OURS_BINDING')], dict(
                    status='PENDING_FINAL_OURS_BINDING', evaluation_tasks=2500, technical_tasks=2,
                    record_status='Pending registration file absent; original protocol requirement shown explicitly')
    document = _read(path)
    tasks = []
    def walk(value):
        if isinstance(value, dict):
            if value.get('task_id') and value.get('method') == 'FINAL_OURS' and value.get('phase'):
                tasks.append(value)
            else:
                for item in value.values():
                    if isinstance(item, (dict, list)):
                        walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
    walk(document)
    unique = {task['task_id']: task for task in tasks}
    rows = []
    state = document.get('status', 'PENDING_FINAL_OURS_BINDING') if isinstance(document, dict) else 'PENDING_FINAL_OURS_BINDING'
    for task in unique.values():
        row = dict(zip(SEED_GROUP, _key(task, seed=True)))
        row.update(task_id=task['task_id'], phase=task['phase'], episode_index=task.get('episode_index'),
                   initial_id=task.get('initial_id'), count=1, status=state)
        rows.append(row)
    if not rows:
        rows = [dict(method='FINAL_OURS', phase='evaluate', count=2500, status=state),
                dict(method='FINAL_OURS', phase='technical', count=2, status=state)]
    counts = Counter()
    for row in rows:
        counts[row['phase']] += row['count']
    return rows, dict(status=state, evaluation_tasks=counts['evaluate'], technical_tasks=counts['technical'],
                      source=str(path.relative_to(run)), explicitly_enumerated_tasks=len(unique))


def _legacy(legacy_root, legacy_run_id):
    if legacy_root is None or legacy_run_id is None:
        return [dict(status='LEGACY_LOCATION_NOT_PROVIDED', counted_in_fullscale=False)]
    root = Path(legacy_root).resolve()
    run = _inside(root, 'runs/' + str(legacy_run_id))
    if not run.is_dir():
        return [dict(status='LEGACY_RUN_NOT_FOUND', source_run=str(run), counted_in_fullscale=False)]
    rows = [dict(status='READ_ONLY_REFERENCE', source_run=str(run),
                 scope='Existing OBS/RIAL and compact results preserved separately', counted_in_fullscale=False)]
    for name in ('run.json', 'progress.json'):
        path = run / name
        if path.is_file() and not path.is_symlink():
            data = _read(path)
            rows.append(dict(status='READ_ONLY_REFERENCE', source_run=str(run), path=str(path),
                             bytes=path.stat().st_size, recorded_state=data.get('state', data.get('status')),
                             recorded_committed_unique=data.get('committed_unique'), counted_in_fullscale=False))
    for directory in sorted((run / 'exports').glob('*')):
        if not directory.is_dir() or directory.is_symlink():
            continue
        for path in sorted(directory.iterdir()):
            if path.is_file() and not path.is_symlink() and path.suffix.lower() in ('.csv', '.xlsx', '.json'):
                rows.append(dict(status='READ_ONLY_REFERENCE', source_run=str(run), path=str(path),
                                 bytes=path.stat().st_size, counted_in_fullscale=False))
    return rows


def export_fullscale(root, run, legacy_root=None, legacy_run_id=None):
    root = Path(root).resolve()
    run = Path(run)
    if not run.is_absolute():
        run = root / 'runs' / run
    run = run.resolve()
    if run.parent != root / 'runs' or not run.is_dir():
        raise ValueError('Fullscale export must belong to the new release/runs directory')
    campaign = _read(run / 'run.json')
    if campaign.get('fixture', False) is not False or campaign.get('protocol_revision') != REVISION:
        raise ValueError('Fullscale export requires a formally registered original-protocol run')
    expected, static, registered, chains, plan_digest = _planned(run)
    if campaign.get('plan_digest') != plan_digest:
        raise ValueError('Immutable plan digest differs from the registered fullscale campaign')
    episodes = []
    valid_commits = {}
    invalid = []
    for path in sorted((run / 'commits').glob('*.json')):
        try:
            commit = _read(path)
            tid = commit.get('task_id')
            if tid not in registered or path.name != tid + '.json':
                raise ValueError('Commit is outside the registered fullscale manifest')
            task = registered[tid]
            result = _result(run, task, commit)
            if task.get('phase') == 'evaluate':
                if tid not in expected:
                    raise ValueError('Evaluation commit is absent from immutable fullscale plan')
                episodes.append(_episode(task, result))
            valid_commits[tid] = commit
        except Exception as exc:
            invalid.append(dict(task_id=path.stem, status='INVALID_COMMITTED_RESULT', error=str(exc), record=str(path.relative_to(run))))
    seed_rows, summary_rows = _summaries(expected, episodes)
    attempts, costs = _attempts(run, registered, valid_commits)
    task_status = []
    attempts_by_task = defaultdict(list)
    for row in attempts:
        attempts_by_task[row['task_id']].append(row)
    invalid_ids = {row['task_id'] for row in invalid}
    for tid, task in registered.items():
        records = attempts_by_task.get(tid, [])
        status = ('SUCCESS_COMMITTED' if tid in valid_commits else 'INVALID_COMMITTED_RESULT' if tid in invalid_ids
                  else records[-1]['status'] if records else 'NOT_RUN')
        task_status.append(dict(task_id=tid, phase=task['phase'], **dict(zip(SEED_GROUP, _key(task, seed=True))),
                                episode_index=task['episode_index'], status=status,
                                attempt_count=len(records), initial_id=task['initial_id']))
    pending_rows, pending = _pending(run)
    legacy_rows = _legacy(legacy_root, legacy_run_id)
    clean = {(row['environment'], row['load']): row for row in summary_rows if row['method'] == 'CLEAN'}
    comparisons = sorted({(row['environment'], row['load'], row['b']) for row in summary_rows if row['method'] != 'CLEAN'})
    references = []
    for env, load, b in comparisons:
        value = clean.get((env, load), {})
        references.append(dict(environment=env, load=load, comparison_b=b, clean_method='CLEAN', clean_b=0,
                               clean_status=value.get('status', 'NOT_RUN'), clean_valid_episodes=value.get('valid_episodes', 0),
                               physical_clean_episodes_added=0,
                               reference_rule='Use the same env/load/seed/initial realization CLEAN result for every attack budget'))
    chain_rows = []
    for node in chains:
        seed = node.get('victim_seed')
        path = _inside(run, 'checkpoints/tmc/leo/seed_%s/victim.json' % seed)
        data = _read(path) if path.exists() else {}
        complete = data.get('training_budget_completed') is True and data.get('training_routing_decisions') == node.get('target')
        chain_rows.append(dict(chain_id=node.get('chain_id'), victim_seed=seed,
                               status='COMPLETE_ROUTING_BUDGET' if complete else 'BUDGET_CHAIN_NOT_COMPLETE',
                               target=node.get('target'), training_routing_decisions=data.get('training_routing_decisions'),
                               completed_physical_episodes=data.get('completed_episodes')))
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out = run / 'exports' / ('FULL_ORIGINAL_' + timestamp + '_' + uuid.uuid4().hex[:6])
    out.mkdir(parents=True)
    episode_fields = list(SEED_GROUP) + ['task_id', 'episode_index', 'initial_id', 'random_seed', 'status', 'profile', 'protocol_revision'] + list(METRICS) + ['costs_json']
    seed_fields = list(SEED_GROUP) + ['expected_episodes', 'valid_episodes', 'missing_episodes', 'distinct_initial_states', 'status', 'complete_50']
    seed_fields += [name + suffix for name in ('S', 'Lcap') for suffix in ('_observed_mean', '_mean', '_sample_sd')]
    summary_fields = list(GROUP) + ['expected_seeds', 'completed_seeds', 'valid_episodes', 'expected_episodes', 'status', 'sd_definition']
    summary_fields += [name + suffix for name in ('S', 'Lcap') for suffix in ('_mean', '_sample_sd', '_mean_plus_minus_sd')]
    tables = [('TMC_EPISODES', episode_fields, episodes), ('TMC_BY_SEED', seed_fields, seed_rows),
              ('TMC_SUMMARY', summary_fields, summary_rows)]
    additional = [('CLEAN_REFERENCES', references), ('TASK_STATUS', task_status), ('ATTEMPTS', attempts),
                  ('ATTEMPT_COSTS', costs), ('INVALID_RESULTS', invalid), ('PENDING_FINAL_OURS', pending_rows),
                  ('BUDGET_CHAINS', chain_rows), ('LEGACY_RESULT_INDEX', legacy_rows)]
    for name, rows in additional:
        fields = sorted({k for row in rows for k in row}) or ['status']
        tables.append((name, fields, rows))
    for name, fields, rows in tables:
        _csv(out / (name + '.csv'), rows, fields)
    xlsx_path = out / 'FULL_ORIGINAL_RESULTS.xlsx'
    _xlsx(xlsx_path, tables)
    known_eval_complete = bool(summary_rows) and all(row['status'] == 'COMPLETE_5_SEED_MEANS' for row in summary_rows)
    known_tasks_complete = set(registered) == set(valid_commits) and all(row['status'] == 'COMPLETE_ROUTING_BUDGET' for row in chain_rows)
    pending_total = pending['evaluation_tasks'] + pending['technical_tasks']
    summary = dict(schema='TMC_FULL_ORIGINAL_EXPORT_R7_V1', protocol_revision=REVISION,
                   plan_digest=plan_digest,
                   source_root=str(root), source_run=str(run), created_utc=_now(), output_directory=str(out),
                   planned_static_tasks=len(static), registered_physical_tasks=len(registered),
                   committed_valid_physical_tasks=len(valid_commits), invalid_committed_results=len(invalid),
                   planned_evaluation_tasks=len(expected), valid_evaluation_tasks=len(episodes),
                   evaluation_group_key=list(SEED_GROUP), expected_initial_states_per_seed=50,
                   formal_statistic='Mean and sample SD of five seed means; each seed has fifty unique initial states',
                   known_evaluation_matrix_complete=known_eval_complete, known_registered_work_complete=known_tasks_complete,
                   full_original_protocol_complete=known_tasks_complete and known_eval_complete and pending_total == 0,
                   pending_final_ours=pending, task_status_counts=dict(Counter(row['status'] for row in task_status)),
                   attempts_including_failures=len(attempts), attempt_cost_records=len(costs),
                   failed_or_interrupted_attempts=sum(row.get('status') not in ('SUCCESS', 'RUNNING') for row in attempts),
                   compact_rows_counted_in_fullscale=0, legacy_files_modified=False, checkpoint_payloads_read=0,
                   xlsx=dict(status='WRITTEN_STANDARD_OOXML', path=str(xlsx_path), engine='Python standard library ZIP/XML'),
                   files=[str(out / (name + '.csv')) for name, _, _ in tables] + [str(xlsx_path)])
    _atomic_json(out / 'EXPORT_SUMMARY.json', summary)
    summary['summary_path'] = str(out / 'EXPORT_SUMMARY.json')
    return summary
