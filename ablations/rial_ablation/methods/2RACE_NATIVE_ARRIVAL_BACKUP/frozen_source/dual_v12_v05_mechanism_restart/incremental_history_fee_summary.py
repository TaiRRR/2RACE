import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

LEDGERS = ('MODEL_LOAD_COSTS.jsonl', 'CHECK_COSTS.jsonl')


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def ledger_suffix(blob, binding):
    n = binding['bytes']
    if len(blob) < n or digest(blob[:n]) != binding['sha256']:
        raise ValueError('HISTORICAL_LEDGER_PREFIX_CHANGED')
    if n and blob[n-1:n] != b'\n':
        raise ValueError('BASELINE_MUST_END_AT_COMPLETE_RECORD')
    suffix = blob[n:]
    if suffix and not suffix.endswith(b'\n'):
        raise ValueError('INCOMPLETE_LEDGER_APPEND')
    return [json.loads(line) for line in suffix.splitlines()]


def combine(base, attempts, appended):
    result = copy.deepcopy(base)
    totals = Counter(result['new_costs'])
    statuses = Counter(result['attempt_status'])
    elapsed = result['episode_inclusive_seconds']
    unknown = list(result['unflushed_unknown_attempts'])
    seen = set()
    for path, row in attempts:
        if path in seen:
            raise ValueError('DUPLICATE_ATTEMPT_PATH')
        seen.add(path)
        totals.update(row.get('costs', {}))
        statuses[row['status']] += 1
        if 'elapsed_seconds' in row:
            elapsed += row['elapsed_seconds']
        elif row['status'] != 'RUNNING':
            unknown.append(path)
    for row in appended:
        totals.update(row.get('costs', {}))
    result.update(new_costs=dict(totals), attempt_status=dict(statuses),
                  episode_inclusive_seconds=elapsed,
                  unflushed_unknown_attempts=unknown)
    return result


def capture_baseline(C, destination, predecessor):
    destination = Path(destination)
    if destination.exists():
        raise ValueError('PRESERVE_EXISTING_FEE_BASELINE')
    with C.lock(C.ROOT/'WORKER_DISPATCH.lock'), C.lock(C.ROOT/'WORKER.lock'):
        state = C.read(C.ROOT/'STATE.json')
        closeout = C.read(C.ROOT/'analysis'/predecessor/'COMPLETION_CLOSEOUT.json')
        if (state['candidate'] != predecessor or state.get('experimental_worker_running')
                or closeout['valid_commits'] != 594):
            raise ValueError('CLOSED_IDLE_PREDECESSOR_REQUIRED')
        costfile = C.ROOT/'COSTS.json'
        blobs = {name: (C.ROOT/name).read_bytes() for name in LEDGERS}
        if any((C.ROOT/name).stat().st_mtime_ns > costfile.stat().st_mtime_ns for name in LEDGERS):
            raise ValueError('GLOBAL_AGGREGATE_PREDATES_LEDGER_SUFFIX')
        bindings = {name: dict(bytes=len(blob), sha256=digest(blob)) for name,blob in blobs.items()}
        for name,blob in blobs.items():
            ledger_suffix(blob, bindings[name])
        raw = costfile.read_bytes()
        record = dict(schema='CLOSED_GLOBAL_FEE_BASELINE_V1', predecessor=predecessor,
            aggregate=json.loads(raw), aggregate_source_sha256=digest(raw),
            aggregate_source=str(costfile), ledger_prefixes=bindings,
            registered_candidates=sorted(p.name for p in (C.ROOT/'candidates').iterdir() if p.is_dir()),
            closeout_sha256=digest((C.ROOT/'analysis'/predecessor/'COMPLETION_CLOSEOUT.json').read_bytes()),
            historical_attempts_immutable=True, utc=C.utc())
        C.atomic(destination, record)
    return record


def install_for_future_finite_run(runner, tasks, baseline_path):
    C = runner.C
    if hasattr(C, '_costs_before_incremental_history'):
        raise ValueError('NO_DUPLICATE_FEE_ADAPTER')
    baseline_path = Path(baseline_path)
    blob = baseline_path.read_bytes(); baseline = json.loads(blob)
    names = {t['algorithm_id'] for t in tasks}
    if (len(names) != 1 or baseline['schema'] != 'CLOSED_GLOBAL_FEE_BASELINE_V1'
            or not baseline['historical_attempts_immutable']):
        raise ValueError('EXPLICIT_FROZEN_BASELINE_AND_SINGLE_CANDIDATE')
    candidate = next(iter(names))
    registered = {p.name for p in (C.ROOT/'candidates').iterdir() if p.is_dir()}
    if candidate in baseline['registered_candidates'] or registered - set(baseline['registered_candidates']) != {candidate}:
        raise ValueError('ONLY_ONE_NEW_CANDIDATE_SINCE_BASELINE')
    if len({t['task_id'] for t in tasks}) != len(tasks):
        raise ValueError('UNIQUE_ORIGINAL_TASK_IDENTITIES')
    previous = C.costs

    def costs():
        if baseline_path.read_bytes() != blob:
            raise ValueError('FROZEN_FEE_BASELINE_CHANGED')
        attempts = []
        for task in tasks:
            folder = C.RUN/task['system']/'attempts'/task['task_id']
            for path in folder.glob('*.json'):
                row = C.read(path)
                if row['task'] != task:
                    raise ValueError('FEE_ATTEMPT_TASK_IDENTITY')
                attempts.append((str(path), row))
        appended = []
        for name in LEDGERS:
            appended.extend(ledger_suffix((C.ROOT/name).read_bytes(), baseline['ledger_prefixes'][name]))
        result = combine(baseline['aggregate'], attempts, appended)
        result['incremental_provenance'] = dict(baseline=str(baseline_path), baseline_sha256=digest(blob),
            predecessor=baseline['predecessor'], candidate=candidate, current_attempts=len(attempts),
            appended_records=len(appended), historical_fee_correction_requires_new_baseline=True,
            original_raw_fees_preserved=True, native_G_untouched=True,
            float_timers='Grouped arithmetic may differ in final rounding; nested timers are not added together.')
        return result

    C._costs_before_incremental_history = previous
    C.costs = costs
    return previous
