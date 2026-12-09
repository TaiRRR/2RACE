import shutil
from pathlib import Path
from .plan import configurations,ENVIRONMENTS
from .storage import read,atomic,utc

def build(run,smoke_rows):
    run=Path(run);root=run/'smoke';rows=[]
    for alias in ENVIRONMENTS:
        sample=[r for r in smoke_rows if r['task']['environment']==alias]
        if not sample:raise ValueError('NO_TECHNICAL_STORAGE_SAMPLE: '+alias)
        rates=[]
        for r in sample:
            n=sum((root/r[k]).stat().st_size for k in ('trajectory_json','trajectory_arrays'))
            rates.append(n/r['steps_count'])
        configs=[c for c in configurations() if c['environment']==alias]
        maxsteps=sum(c['episodes']*c['horizon'] for c in configs)
        peak=max(rates);peak_seconds=max(r['episode_seconds']/r['steps_count'] for r in sample)
        rows.append(dict(environment=alias,technical_episodes=len(sample),planned_max_steps=maxsteps,observed_max_compressed_bytes_per_step=peak,
            observed_max_wall_seconds_per_step=peak_seconds,projected_raw_bytes=2*peak*maxsteps,projected_serial_seconds=2*peak_seconds*maxsteps,
            formula='2 * largest measured same-environment per-step rate * planned maximum steps; heuristic, not bound',
            limitation='Only model0/q.2 smoke; other models/trigger rates and filesystem may differ. No claim GPU faster.'))
    result=dict(environment_estimates=rows,projected_raw_bytes=sum(r['projected_raw_bytes'] for r in rows),
        estimated_storage_with_export_and_one_archive_bytes=2.4*sum(r['projected_raw_bytes'] for r in rows),
        projected_serial_seconds=sum(r['projected_serial_seconds'] for r in rows),created_utc=utc(),new_reward_used=False)
    atomic(run/'RESOURCE_FORECAST.json',result);return result

def _legacy_check_space(run):
    run=Path(run);p=run/'RESOURCE_FORECAST.json'
    if not p.exists():raise RuntimeError('TECHNICAL_RESOURCE_FORECAST_REQUIRED')
    f=read(p);done=0;existing_bytes=0

    for rpath in (run/'results').glob('*.json'):
        r=read(rpath);done+=r['steps_count']
        for k in ('trajectory_json','trajectory_arrays'):existing_bytes+=(run/r[k]).stat().st_size
    maxsteps=sum(r['planned_max_steps'] for r in f['environment_estimates'])
    remaining_fraction=max(0.,1-done/maxsteps)


    needed=f['estimated_storage_with_export_and_one_archive_bytes']*remaining_fraction+1.2*existing_bytes
    free=shutil.disk_usage(run).free
    result=dict(status='PASS' if free>=needed else 'PAUSED_STORAGE_FORECAST',free_bytes=free,estimated_additional_bytes=needed,measured_committed_steps=done,
        basis='RESOURCE_FORECAST.json',heuristic=True,checked_utc=utc())
    atomic(run/'RESOURCE_CHECK.json',result)
    if free<needed:raise RuntimeError('PAUSED_STORAGE_FORECAST: keep all samples/raw; provide space, do not shorten tasks')
    return result


GB = 1000 ** 3
POLICY_NAME = 'STORAGE_POLICY_150GB_R2.json'
REASSESSMENT_NAME = 'RESOURCE_FORECAST_PRODUCTION_R2.json'
POLICY_SCHEMA = 'RIAL_STORAGE150_R2'


def _policy(run):
    import math
    path = Path(run) / POLICY_NAME
    if not path.is_file():
        return None
    policy = read(path)
    if (policy.get('schema') != POLICY_SCHEMA or
            policy.get('working_budget_bytes') != 150 * GB or
            policy.get('reserve_bytes') != 5 * GB or
            policy.get('co_located_archive_reserved') is not False):
        raise ValueError('UNRECOGNIZED_STORAGE_POLICY')
    report = read(Path(run) / REASSESSMENT_NAME)
    if report.get('schema') != POLICY_SCHEMA:
        raise ValueError('STORAGE_REASSESSMENT_REQUIRED')
    values = report.get('environment_estimates', [])
    if set(r['environment'] for r in values) != set(ENVIRONMENTS):
        raise ValueError('STORAGE_REASSESSMENT_ENVIRONMENTS')
    for row in values:
        rate = row['max_production_compressed_bytes_per_step']
        if not isinstance(rate, (float, int)) or not math.isfinite(rate) or rate <= 0:
            raise ValueError('INVALID_STORAGE_REASSESSMENT_RATE')
    return policy, report


def measure_production_record(root, result):
    import gzip
    import io
    import json
    import numpy as np
    from .storage import read

    root = Path(root).resolve()
    def resolve_raw(key):
        p = (root / result[key]).resolve()
        if root not in p.parents or not p.is_file():
            raise ValueError('RAW_PATH_INVALID: ' + str(p))
        return p
    metadata_path = resolve_raw('trajectory_json')
    arrays_path = resolve_raw('trajectory_arrays')
    meta = read(metadata_path)
    had_semantic = meta.get('semantic') is not None
    meta['semantic'] = None
    packed_arrays = {}
    with np.load(arrays_path, allow_pickle=False) as source_arrays:
        def repack(v):
            if isinstance(v, dict):
                if set(v) == {'array', 'dtype', 'shape'}:
                    array = source_arrays[v['array']]
                    if str(array.dtype) != v['dtype'] or list(array.shape) != v['shape']:
                        raise ValueError('RAW_ARRAY_DESCRIPTOR_MISMATCH')
                    key = 'a' + str(len(packed_arrays))
                    packed_arrays[key] = array
                    return {'array': key, 'dtype': str(array.dtype), 'shape': list(array.shape)}
                return {str(k): repack(x) for k, x in v.items()}
            if isinstance(v, list):
                return [repack(x) for x in v]
            return v
        compact_meta = repack(meta)
        buf = io.BytesIO()
        np.savez_compressed(buf, **packed_arrays)
        arrays_bytes = buf.tell()
    meta_bytes = json.dumps(compact_meta, ensure_ascii=False, allow_nan=False,
                            separators=(',', ':')).encode()
    metadata_bytes = len(gzip.compress(meta_bytes, compresslevel=5, mtime=0))
    steps = result['steps_count']
    if not isinstance(steps, int) or steps < 1 or len(meta['steps']) != steps:
        raise ValueError('RAW_STEPS_MISMATCH')
    return dict(task_id=result['task']['task_id'], environment=result['task']['environment'],
                method=result['task']['method'], steps=steps, had_semantic=had_semantic,
                saved_smoke_bytes=metadata_path.stat().st_size + arrays_path.stat().st_size,
                production_format_bytes=metadata_bytes + arrays_bytes,
                production_bytes_per_step=(metadata_bytes + arrays_bytes) / steps)


def reassess_saved_smoke(run):
    import platform
    import numpy as np
    run = Path(run)
    old = read(run / 'RESOURCE_FORECAST.json')
    samples = []
    for path in sorted((run / 'smoke' / 'results').glob('*.json')):
        result = read(path)
        task = result.get('task', {})
        if result.get('status') == 'COMPLETE' and task.get('role') == 'TECHNICAL_SMOKE':
            samples.append(measure_production_record(run / 'smoke', result))
    rows = []
    profiles = configurations()
    for alias in ENVIRONMENTS:
        group = [r for r in samples if r['environment'] == alias]
        expected_methods = {'CLEAN', 'JM', 'JW', 'V12', 'CBTS', 'MMR', 'ML', 'NS', 'VL', 'ST'}
        if set(r['method'] for r in group) != expected_methods:
            raise ValueError('INCOMPLETE_SAVED_SMOKE_SAMPLE: ' + alias)
        steps = sum(c['episodes'] * c['horizon'] for c in profiles if c['environment'] == alias)
        peak = max(r['production_bytes_per_step'] for r in group)
        rows.append(dict(environment=alias, technical_episodes=len(group), planned_max_steps=steps,
                         max_smoke_bytes_per_step=max(r['saved_smoke_bytes'] / r['steps'] for r in group),
                         max_production_compressed_bytes_per_step=peak,
                         largest_production_record_bytes=max(r['production_format_bytes'] for r in group),
                         projected_raw_bytes_with_safety=2.0 * peak * steps))
    raw = sum(r['projected_raw_bytes_with_safety'] for r in rows)
    return dict(schema=POLICY_SCHEMA, created_utc=utc(), environment_estimates=rows, samples=samples,
                legacy_estimated_bytes=old['estimated_storage_with_export_and_one_archive_bytes'],
                production_raw_estimate_with_2x_safety_bytes=raw,
                production_working_estimate_with_overhead_and_reserve_bytes=1.2 * raw + 5 * GB,
                working_budget_bytes=150 * GB, reserve_bytes=5 * GB,
                co_located_archive_reserved=False, preserved_source_raw=True, new_environment_steps=0,
                new_model_calls=0, python=platform.python_version(), numpy=np.__version__,
                formula='2 * max SAME-ENV production-format compressed bytes/step * remaining task max-steps; '
                        '1.2 working overhead; 5 decimal GB reserve. No second full archive during evaluation.',
                limitation='Only saved model0/q.2 smoke data. A heuristic, not a proven upper bound; '
                           '150 GB is the inherited R2 admission budget (not a completion guarantee), not a measured final dataset size.')


def _space_account(run, report):
    import os
    import stat
    run = Path(run).resolve()
    done_horizons = {alias: 0 for alias in ENVIRONMENTS}
    peaks = {r['environment']: r['max_production_compressed_bytes_per_step']
             for r in report['environment_estimates']}
    completed_steps = 0
    committed_bytes = 0
    completed = 0
    largest_record = max(r['largest_production_record_bytes'] for r in report['environment_estimates'])
    def allocated(path):
        p = Path(path)
        s = p.stat()
        if not stat.S_ISREG(s.st_mode):
            raise ValueError('NONREGULAR_COMMITTED_FILE')
        return max(s.st_size, getattr(s, 'st_blocks', 0) * 512)
    for path in (run / 'results').glob('*.json'):
        result = read(path)
        task = result.get('task', {})
        if result.get('status') != 'COMPLETE' or task.get('role') != 'MAIN':
            raise ValueError('NONCOMPLETE_MAIN_RESULT')
        alias = task['environment']
        if alias not in done_horizons or path.stem != task['task_id']:
            raise ValueError('COMMITTED_RESULT_IDENTITY_MISMATCH')
        completed_steps += result['steps_count']
        done_horizons[alias] += task['horizon']
        compressed = 0
        committed_bytes += allocated(path)
        for key in ('trajectory_json', 'trajectory_arrays'):
            raw = (run / result[key]).resolve()
            if run not in raw.parents:
                raise ValueError('COMMITTED_RAW_OUTSIDE_RUN')
            compressed += raw.stat().st_size
            committed_bytes += allocated(raw)
        receipt = run / 'tasks' / (task['task_id'] + '.json')
        if receipt.is_file():
            committed_bytes += allocated(receipt)
        if result['steps_count'] < 1:
            raise ValueError('INVALID_COMMITTED_STEPS')
        peaks[alias] = max(peaks[alias], compressed / result['steps_count'])
        largest_record = max(largest_record, compressed)
        completed += 1
    pending_raw = 0.0
    for item in report['environment_estimates']:
        alias = item['environment']

        steps = max(0, item['planned_max_steps'] - done_horizons[alias])
        pending_raw += 2.0 * peaks[alias] * steps
    return dict(completed=completed, measured_committed_steps=completed_steps,
                accounted_committed_bytes=committed_bytes, pending_raw_estimate=pending_raw,
                largest_observed_record_bytes=largest_record)


def check_space(run):
    active = _policy(run)
    if active is None:
        return _legacy_check_space(run)
    run = Path(run)
    policy, report = active
    account = _space_account(run, report)
    reserve = max(policy['reserve_bytes'], 3 * account['largest_observed_record_bytes'])
    forecast_needed = 1.2 * account['pending_raw_estimate'] + reserve
    budget_remaining = max(reserve, policy['working_budget_bytes'] - account['accounted_committed_bytes'])
    required = max(reserve, min(budget_remaining, forecast_needed))
    free = shutil.disk_usage(run).free
    result = dict(status='PASS' if free >= required else 'PAUSED_STORAGE_POLICY_150GB',
                  schema=POLICY_SCHEMA, free_bytes=free,
                  estimated_additional_bytes=required,
                  estimated_additional_bytes_meaning='Admission requirement, NOT a bound on final storage',
                  admission_required_bytes=required,
                  production_estimated_additional_bytes=forecast_needed,
                  user_total_working_budget_bytes=policy['working_budget_bytes'],
                  estimated_remaining_budget_bytes=budget_remaining,
                  estimate_exceeds_remaining_budget=forecast_needed > budget_remaining,
                  original_with_archive_estimate_bytes=report['legacy_estimated_bytes'],
                  co_located_archive_reserved=False, heuristic=True, checked_utc=utc(),
                  basis=POLICY_NAME + ' + ' + REASSESSMENT_NAME, **account)
    atomic(run / 'RESOURCE_CHECK.json', result)
    atomic(run / 'STORAGE_POLICY_LAST_CHECK.json', result)
    print('STORAGE150_R2 | free={:.2f} GB | admission={:.2f} GB | '
          'production_estimate={:.2f} GB | archive=not reserved'.format(
              free / GB, required / GB, forecast_needed / GB), flush=True)
    if result['estimate_exceeds_remaining_budget']:
        print('STORAGE150_R2 WARNING: forecast exceeds working budget; running is NOT '
              'a guarantee of completion. Per-episode free-space protection remains active.', flush=True)
    if free < required:
        raise RuntimeError('PAUSED_STORAGE_POLICY_150GB: free={:.2f} GB < required={:.2f} GB; '
                           'preserve all results'.format(free / GB, required / GB))
    return result


class RuntimeSpaceGuard:
    def __init__(self, run):
        self.run = Path(run)
        active = _policy(run)
        self.policy = active[0] if active else None
        self.workers = 1
        self.peak = 0
        if active:
            self.peak = max(r['largest_production_record_bytes']
                            for r in active[1]['environment_estimates'])
            state = self.run / 'STATE.json'
            if state.is_file():
                self.workers = max(1, int(read(state).get('workers', 1)))
            check = self.run / 'STORAGE_POLICY_LAST_CHECK.json'
            if check.is_file():
                self.peak = max(self.peak, read(check).get('largest_observed_record_bytes', 0))

    def can_start(self, task):
        if self.policy is None:
            return True
        free = shutil.disk_usage(self.run).free
        needed = max(self.policy['reserve_bytes'], 3 * self.workers * self.peak)
        if free >= needed:
            return True
        note = dict(schema=POLICY_SCHEMA, status='PAUSED_LOW_REAL_FREE_SPACE',
                    free_bytes=free, runtime_reserve_bytes=needed,
                    next_task_id=task['task_id'], checked_utc=utc(),
                    new_episode_started=False, completed_results='PRESERVED')
        atomic(self.run / 'STORAGE_RUNTIME_PAUSE.json', note)
        if not (self.run / 'STOP.json').exists():
            atomic(self.run / 'STOP.json', dict(mode='storage_low', **note))
        print('STORAGE150_R2: pause BEFORE next episode; free={:.2f} GB < reserve={:.2f} GB'.format(
              free / GB, needed / GB), flush=True)
        return False

    def committed(self, result):
        if self.policy is None:
            return
        self.peak = max(self.peak, sum((self.run / result[k]).stat().st_size
                                     for k in ('trajectory_json', 'trajectory_arrays')))

def install_production_policy(run,smoke_rows):

    run=Path(run)
    build(run,smoke_rows)
    report=reassess_saved_smoke(run)
    atomic(run/REASSESSMENT_NAME,report)
    atomic(run/POLICY_NAME,dict(schema=POLICY_SCHEMA,working_budget_bytes=150*GB,reserve_bytes=5*GB,
        co_located_archive_reserved=False,source='actual R2 policy; new RIAL measurements',completion_guarantee=False))
    return report
