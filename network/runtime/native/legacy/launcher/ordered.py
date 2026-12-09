import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from .common import ROOT, RELEASE_ID, atomic_json, read_json, read_jsonl, write_jsonl, now, inside
from .engineering import REVISION, require_verified

POLICY = 'OBS_RIAL_COMPLETE_THEN_TMC'
OBS_COUNT = 45000
TMC_COUNT = 4974


def frozen_plan(root=ROOT):
    obs = list(read_jsonl(root / 'manifests/OBS_RIAL_FORMAL250_PLAN.jsonl'))
    tmc = list(read_jsonl(root / 'manifests/TMC_KNOWN_PLAN.jsonl'))
    if len(obs) != OBS_COUNT or len(tmc) != TMC_COUNT:
        raise RuntimeError('Ordered campaign requires exactly 45000 OBS and 4974 known TMC identities')
    if any(t.get('suite') != 'obs_rial' or t.get('phase') != 'evaluate' for t in obs):
        raise RuntimeError('Frozen OBS manifest suite/phase mismatch')
    if any(t.get('suite') != 'tmc' or t.get('method') == 'FINAL_OURS' for t in tmc):
        raise RuntimeError('Frozen known TMC manifest contains an unexpected identity')
    validate_tasks(obs + tmc, obs + tmc)
    return obs, tmc


def validate_tasks(tasks, frozen, *, allow_subset=False):
    expected = {t['task_id']: t for t in frozen}
    actual = {t['task_id']: t for t in tasks}
    if len(expected) != len(frozen) or len(actual) != len(tasks):
        raise RuntimeError('Duplicate ordered campaign identity')
    if not set(actual).issubset(expected) or (not allow_subset and set(actual) != set(expected)):
        raise RuntimeError('Ordered campaign identity set differs from frozen manifests')
    if any(t != expected[tid] for tid, t in actual.items()):
        raise RuntimeError('Frozen scientific task dictionary changed; no resume permitted')


def pending_order(tasks, committed, frozen):
    validate_tasks(tasks, frozen)

    return [t for t in frozen if t['task_id'] not in committed]


def require_obs_barrier(committed, obs_ids):
    missing = set(obs_ids).difference(committed)
    if missing:
        raise RuntimeError('OBS_BARRIER_INCOMPLETE: ' + str(len(missing)) + ' valid OBS commits still required before any TMC phase')


def _epoch(value):
    if isinstance(value, bool): raise ValueError('Invalid history timestamp')
    if isinstance(value, (int, float)):
        import math
        if not math.isfinite(value): raise ValueError('Invalid history timestamp')
        return float(value)
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None: raise ValueError('History timestamp lacks timezone')
    return parsed.timestamp()


def audit_history(run_root, tasks, committed, obs_ids):
    tmc_ids = {t['task_id'] for t in tasks if t['suite'] == 'tmc'}
    starts = []
    try:
        for tid in tmc_ids:
            for directory in (run_root / 'attempts' / tid).glob('attempt_*'):
                row = read_json(directory / 'attempt.json')
                if row.get('task_id') != tid: raise ValueError('Attempt identity mismatch')
                starts.append(_epoch(row.get('started_epoch', row.get('started_utc'))))
        if not starts:
            if tmc_ids.intersection(committed): raise ValueError('TMC commit has no matching start evidence')
            return dict(status='NO_PREVIOUS_TMC_START', tmc_attempts=0,
                        obs_commits_at_adoption=len(set(obs_ids).intersection(committed)))
        require_obs_barrier(committed, obs_ids)
        latest_obs = max(_epoch(committed[tid]['committed_utc']) for tid in obs_ids)
        if min(starts) < latest_obs: raise ValueError('TMC began before all OBS commit markers were durable')
        return dict(status='OBS_FIRST_HISTORY_PROVED', tmc_attempts=len(starts),
                    latest_obs_commit_epoch=latest_obs, earliest_tmc_start_epoch=min(starts))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise RuntimeError('LEGACY_TMC_BEFORE_OBS_OR_UNPROVEN: ' + str(exc) +
                           '. Retain this campaign and use deploy/08_RESUME.sh for explicitly legacy-compatible continuation; '
                           'it cannot be labelled strict OBS-first and no fresh campaign may reset its budgets') from exc


def validate_attach(report, run_root, manifest):
    owner = report.get('active_owner')
    if not owner: return False
    if owner.get('run_id') != run_root.name or owner.get('release_id') != RELEASE_ID:
        raise RuntimeError('A different campaign owns the active worker; attachment refused')
    if manifest.get('ordering_policy') != POLICY or manifest.get('engineering_revision') != REVISION:
        raise RuntimeError('Active campaign is not this verified OBS-first campaign; no attachment or mutation')
    if owner.get('run_root') and Path(owner['run_root']).resolve() != run_root.resolve():
        raise RuntimeError('Active worker run path differs from selected campaign')
    active = [r for r in report.get('records', []) if r.get('status') == 'ACTIVE']
    pids = {r['identity']['pid'] for r in active}
    if any(not isinstance(r, dict) for r in report.get('blockers', [])):
        raise RuntimeError('Unverified ownership record prevents safe attachment')
    for row in report.get('records', []):
        if row.get('status') == 'UNKNOWN': raise RuntimeError('Unverified worker prevents safe attachment')
        if row.get('status') != 'ACTIVE': continue
        identity = row['identity']; role = row['role']
        if role == 'coordinator_lock': continue
        try: Path(row['record_path']).resolve().relative_to(run_root.resolve())
        except ValueError: raise RuntimeError('Another campaign has an active orphan; attachment refused')
        if role == 'coordinator_owner':
            if identity.get('pid') != owner.get('pid'): raise RuntimeError('Coordinator owner mismatch')
        elif (identity.get('parent_pid') not in pids or
              row.get('current', {}).get('parent_pid') != identity.get('parent_pid')):
            raise RuntimeError('Native child has an unverified or changed parent; attachment refused')
    return True


def _selected_run(root, run_id):
    pointer = root / 'runs/FORMAL_ACTIVE.json'
    selected = inside(root / 'runs', read_json(pointer)['run_id']) if pointer.exists() else None
    if selected is None:
        active = root / 'runs/ACTIVE.json'
        if active.exists():
            candidate = inside(root / 'runs', read_json(active)['run_id'])
            if (candidate / 'run.json').is_file() and not read_json(candidate / 'run.json').get('technical_campaign'):
                selected = candidate
    if run_id:
        requested = inside(root / 'runs', run_id)
        if selected is not None and requested != selected:
            raise RuntimeError('Existing formal campaign retained; a new run-id cannot reset completed identities or retry budgets')
        selected = requested
    return selected


def ordered_start(args, *, root=ROOT):
    from . import cli
    from .launch_guard import LaunchGuard
    from .process_safety import inspect_workers, assert_idle
    from .resources import check
    from .store import Store
    from .gpu import bind
    cli.native_authorization(args)
    if getattr(args, 'suite', 'all_ready') != 'all_ready':
        raise RuntimeError('OBS-first resume must retain all_ready; suite narrowing or Ours extension is not permitted')
    with LaunchGuard(root):
        verification = require_verified(root)
        obs, tmc = frozen_plan(root); frozen = obs + tmc
        run_root = _selected_run(root, getattr(args, 'run_id', None))
        existing = run_root is not None and (run_root / 'run.json').is_file()
        manifest = read_json(run_root / 'run.json') if existing else {}
        if manifest.get('ordering_policy') not in (None, POLICY):
            raise RuntimeError('Unknown existing ordering policy; no campaign metadata may be overwritten')
        if manifest.get('ordering_policy') == POLICY and (
                manifest.get('engineering_revision') != REVISION or
                manifest.get('engineering_manifest_digest') != verification['manifest_digest']):
            raise RuntimeError('Existing ordered campaign engineering identity mismatch; no hot replacement or relabelling')
        report = inspect_workers(root, run_root if existing else None)
        if report.get('active_owner'):
            if not existing: raise RuntimeError('An active worker already owns a different run')
            validate_tasks(list(read_jsonl(run_root / 'tasks.jsonl')), frozen)
            validate_attach(report, run_root, manifest)
            mode = 'ATTACHED'
        else:
            assert_idle(root, run_root if existing else None, archive_stale=True)
            if existing:
                from .leo_fix2 import require_resume_allowed
                require_resume_allowed(run_root,root=root)
            readiness = check()
            missing = [key for key in ('obs_rial', 'edge', 'leo') if readiness.get(key, {}).get('ready') is not True]
            if missing: raise RuntimeError('Ordered campaign requires all three resource groups: ' + ', '.join(missing))
            cli.smoke_requirements(frozen)
            bind()
            if existing:
                if manifest.get('technical_campaign') or manifest.get('release_id') != RELEASE_ID:
                    raise RuntimeError('Selected run is not an existing formal campaign for this scientific release')
                tasks = list(read_jsonl(run_root / 'tasks.jsonl'))
                validate_tasks(tasks, frozen, allow_subset=True)
                store = Store(run_root, tasks)
                history = audit_history(run_root, frozen, store.committed, [t['task_id'] for t in obs])
                present = {t['task_id'] for t in tasks}; added = [t for t in frozen if t['task_id'] not in present]
                stamp = now().replace(':', '-')
                archive = run_root / 'manifest_history'; archive.mkdir(exist_ok=True)
                atomic_json(archive / (stamp + '.run_before_ordering.json'), manifest)
                if added:
                    shutil.copyfile(run_root / 'tasks.jsonl', archive / (stamp + '.jsonl'))
                    tasks = tasks + added
                    write_jsonl(run_root / 'tasks.jsonl', tasks)
                    atomic_json(archive / (stamp + '.extension.json'), dict(added_ids=[t['task_id'] for t in added],
                                reason='Only missing preregistered frozen identities; execution pending order is OBS then TMC',
                                existing_task_dictionaries_unchanged=True, existing_results_unchanged=True))
                mode = 'RESUMED'
            else:
                rid = getattr(args, 'run_id', None) or ('R2_FIX1_' + now().replace(':', '-').replace('+', '_'))
                run_root = inside(root / 'runs', rid); run_root.mkdir(parents=True, exist_ok=False)
                tasks = frozen; write_jsonl(run_root / 'tasks.jsonl', tasks)
                history = dict(status='NEW_CAMPAIGN_NO_PREVIOUS_STARTS', tmc_attempts=0)
                manifest = dict(release_id=RELEASE_ID, run_id=rid, authorization='--confirm-server-run',
                                created_utc=now(), final_ours='UNBOUND_300_NOT_EXECUTED', max_retry_per_identity=1)
                mode = 'STARTED'
            manifest.update(suite_selection='all_ready', blocked_suites=[], ordering_policy=POLICY,
                            engineering_revision=REVISION, engineering_manifest_digest=verification['manifest_digest'],
                            ordered_history=history, ordered_required_counts=dict(obs_rial=OBS_COUNT, tmc=TMC_COUNT))
            atomic_json(run_root / 'run.json', manifest)
            stop = run_root / 'STOP_REQUEST.json'
            if stop.exists(): os.replace(stop, run_root / ('resumed_stop_' + now().replace(':', '-') + '.json'))
            store = Store(run_root, tasks)
            complete = len(store.committed) == len(frozen)
            pending = pending_order(tasks, store.committed, frozen)
            store.snapshot(task=pending[0] if pending else None, state='COMPLETE' if complete else 'WAITING')
            for pointer in ('ACTIVE.json', 'FORMAL_ACTIVE.json'):
                atomic_json(root / 'runs' / pointer, dict(run_id=run_root.name))
            if complete: mode = 'COMPLETE'
            else: cli.spawn(run_root, False, quiet=True)

    if not args.monitor: print(mode + ': ' + run_root.name + ' [' + POLICY + ']')
    if args.monitor:
        cli.watch(run_root / 'progress.json', interval=5)
    return dict(mode=mode, run_id=run_root.name, ordering_policy=POLICY)
