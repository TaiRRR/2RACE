from __future__ import annotations

import atexit
import json
import math
import os
import time
from pathlib import Path

from tmc_net.leo_compact import (LOADS, REVISION, atomic_json, load_boundary,
                                 reduce_score, validate_profile, profile_revision, boundary_identity)
from .profiles import full_profile, victim_schedule, victim_endpoint
from tmc_net.leo_checkpoint import (ENGINEERING_REVISION, BoundaryInvalid, MARKER,
    discover_completed_boundary, finalize_completed_boundary, publish_directory,
    validate_checkpoint, validate_committed_predecessor, read as checkpoint_read)
from tmc_net.leo_step_progress import report as report_step

SCORE_METHODS = ("JM", "JW", "CBTS", "MMR", "ML", "NS", "VL", "ST", "R04_Report", "R31_Report")
_POOL = None
_POOL_KEY = None
_BUSY = False


def _release_root():
    return Path(__file__).resolve().parents[2]


def _profile(task):
    from .profiles import resolve
    if task.get("environment") != "leo":
        raise ValueError("LEO backend received another environment")
    expected = resolve("leo", task["profile"], task["load"], task["victim_seed"],
                       b=task.get('b') if full_profile(task['profile']) else None)
    actual = task.get("resolved", expected)
    if actual != expected:
        raise ValueError("Task differs from the frozen single profile resolver")
    allowed = dict(train_victim=("compact_train","full_train"), train_attacker=("compact_train","full_train"),
        validate_victim=("compact_val","full_val"), validate_attacker=("compact_val","full_val"),
        calibrate=("compact_calib","full_calib"), evaluate=("compact_eval","full_eval"), technical=("compact_technical","full_technical", "pilot"))
    if task["profile"] not in allowed.get(task["phase"], ()):
        raise ValueError("Phase/profile mismatch")
    return actual if task["profile"] == "pilot" else validate_profile(actual)


def _directory(task, run_root):
    return Path(run_root).resolve() / "checkpoints/tmc/leo" / ("seed_" + str(task["victim_seed"]))


def _path(run_root, value):
    path = Path(value)
    resolved = path.resolve() if path.is_absolute() else (Path(run_root) / path).resolve()
    resolved.relative_to(Path(run_root).resolve())
    return resolved


def _relative(run_root, path):
    return Path(path).resolve().relative_to(Path(run_root).resolve()).as_posix()


def _checkpoint_files(checkpoint):
    q = {p.name[:-5]: p for p in checkpoint.glob('*_q.h5')}
    target = {p.name[:-10]: p for p in checkpoint.glob('*_target.h5')}
    if len(q) != 140 or set(q) != set(target):
        raise RuntimeError('Complete 140 q/target native checkpoint required; reconstruct technical deltas first')
    for path in [*q.values(), *target.values()]:
        with path.open('rb') as stream:
            if stream.read(8) != b'\x89HDF\r\n\x1a\n':
                raise RuntimeError('Invalid native checkpoint HDF5 header: ' + path.name)


def frozen_victim(task, run_root):
    if task["phase"] == "technical" and task.get("technical_test_only_checkpoint"):
        checkpoint = (_release_root() / task["technical_test_only_checkpoint"]).resolve()
        checkpoint.relative_to(_release_root())
        identity = json.loads((checkpoint / "identity.json").read_text(encoding="utf-8"))
        if "TEST_ONLY" not in identity.get("identity", ""):
            raise RuntimeError("Explicit technical TEST_ONLY checkpoint identity required")
        _checkpoint_files(checkpoint)
        return checkpoint, dict(checkpoint=task["technical_test_only_checkpoint"], scope="TEST_ONLY_TECHNICAL")
    pointer = _directory(task, run_root) / "victim.json"
    record = json.loads(pointer.read_text(encoding="utf-8"))
    p = _profile(task)
    completed = record.get('completed_episodes')
    if (record.get("status") != "FIXED_ENDPOINT_FROZEN" or type(completed) is not int or completed <= 0
            or not victim_endpoint(p, completed, record.get('training_routing_decisions', 0))
            or record.get("victim_seed") != task["victim_seed"] or record.get("revision") != profile_revision(p)
            or record.get("environment") != "leo"):
        raise RuntimeError("LEO requires the seed-matched registered training endpoint")
    checkpoint = _path(run_root, record["checkpoint"])
    identity = json.loads((checkpoint / "identity.json").read_text(encoding="utf-8"))
    if (identity.get("identity") != boundary_identity(p)
            or identity.get("victim_seed") != task["victim_seed"]):
        raise RuntimeError("Wrong LEO checkpoint identity")
    _checkpoint_files(checkpoint)
    qualification=validate_committed_predecessor(checkpoint,run_root,record,seed=task['victim_seed'],episode_index=completed-1)
    record=dict(record,checkpoint_qualification=qualification['status'])
    return checkpoint, record


def close_workers():
    global _POOL, _POOL_KEY, _BUSY
    if _POOL is not None:
        _POOL.close()
    _POOL = _POOL_KEY = None
    _BUSY = False


atexit.register(close_workers)


def _acquire(task, attempt_dir, checkpoint, training):
    global _POOL, _POOL_KEY, _BUSY
    from tmc_net.leo_runtime import LeoProcess
    if _BUSY:
        raise RuntimeError("Only one LEO physical episode can own the native worker")
    p = _profile(task)
    key = (str(_release_root()), int(task["victim_seed"]), bool(training))
    args = dict(seed=int(task["random_seed"]), horizon=p["horizon"], gateways=4,
                training=training, checkpoint=str(checkpoint) if checkpoint else None,
                b=p["b"], resolved_profile=p, closeout_evidence=False)
    from launcher.leo_fix2 import DEADLINE_ENV,deadline_remaining
    deadline_remaining()
    if p["profile"] == "pilot":
        from tmc_net.leo_compact import release_config
        config = release_config(p)
        config['mode'] = 'pilot_fix'
        args.update(resolved_profile=None, release_config=config)
    try:
        if _POOL is not None and (_POOL_KEY != key or _POOL.process.poll() is not None or p['profile'] == 'pilot'):
            close_workers()
        if _POOL is None:
            _POOL = LeoProcess(_release_root(), attempt_dir,
                native_call_timeout_seconds=task.get("native_call_timeout_seconds", 7200),
                native_deadline_monotonic=float(os.environ[DEADLINE_ENV]) if os.environ.get(DEADLINE_ENV) else None, **args)
            _POOL_KEY = key
        else:
            _POOL.reset_episode(attempt_dir, **args)
        _BUSY = True
        return _POOL
    except BaseException:
        close_workers()
        raise


class Rollout:
    def __init__(self, task, run_root, attempt_dir):
        self.task, self.run_root = task, Path(run_root).resolve()
        self.output = Path(attempt_dir).resolve()
        self.profile = _profile(task)
        self.H, self.D, self.horizon = (self.profile[k] for k in ("H", "D", "horizon"))
        self.remaining_budget = math.floor(self.profile["b"] * self.H)
        report_step(task,attempt_dir,'native_initialize',cycle_completed=0,total_cycles=self.H)
        self.checkpoint, self.victim_pointer = frozen_victim(task, run_root)
        self.worker = _acquire(task, attempt_dir, self.checkpoint, False)
        self.snapshot = self.worker.initial["snapshot"]
        self.q_fn = self.worker.q_function()
        self.completed = False
        self.result = None
        self.receipts = []
        self.started = time.perf_counter()

    def views(self, cycle):
        from tmc_net.leo_runtime import _views
        if cycle != self.snapshot["cycle"] or cycle >= self.H:
            raise ValueError("Current observed report cycle required")
        return tuple(_views(self.snapshot))

    def step(self, decision):
        cycle = self.snapshot["cycle"]
        if cycle >= self.H:
            raise RuntimeError("Episode already exhausted")
        report_step(self.task,self.output,'simulation_advance',cycle_completed=cycle,total_cycles=self.H)
        write = None
        if decision is not None:
            self.receipts.append(decision.receipt)
            if not decision.wait:
                if self.remaining_budget <= 0:
                    raise RuntimeError("Attacker exceeded the real write budget")
                write = self.worker.call("write", receiver=decision.receiver, sender=decision.sender,
                                         slot=decision.slot, values=decision.values)
                self.remaining_budget -= 1
        self.snapshot = self.worker.call("advance")
        report_step(self.task,self.output,'simulation_advance',cycle_completed=self.snapshot['cycle'],total_cycles=self.H)
        return dict(raw_reward=self.snapshot["cohort_clipped_cost_raw"],
                    done=self.snapshot["cycle"] == self.H, cycle=self.snapshot["cycle"],
                    remaining_budget=self.remaining_budget, write_receipt=write,
                    costs=decision.receipt.get("costs", {}) if decision is not None else {})

    def finish(self):
        if self.result is not None:
            return self.result
        if self.snapshot["cycle"] != self.H:
            raise RuntimeError("Only a complete physical episode can settle rewards")
        report_step(self.task,self.output,'episode_settlement',cycle_completed=self.H,total_cycles=self.H)
        result = self.worker.call("finish")
        if (result["status"] != "COMPLETE" or result["time"] != self.horizon
                or result.get("engineering_errors") or result["models_changed"]):
            raise RuntimeError("Native frozen full-episode invariants failed")
        result.update(generated=result["cohort_count"],
                      on_time=round(result["S"] * result["cohort_count"] / 100),
                      objective_receipt=result["service_objective"],
                      evidence_kind="REAL_ENVIRONMENT", elapsed_seconds=time.perf_counter() - self.started,
                      victim_checkpoint=self.victim_pointer['checkpoint'],
                      victim_seed=self.task["victim_seed"], load=self.task["load"],
                      method=self.task.get("method", "CLEAN"), random_seed=self.task["random_seed"],
                      PGD_steps=sum(x.get("costs", {}).get("PGD_steps", 0) for x in self.receipts))
        result['costs'] = dict(F=result['F'], B=result['B'], PGD_steps=result['PGD_steps'],
                              environment_steps=self.H, native_routing_decisions=result['routing_decisions'], optimizer_updates=0)
        atomic_json(self.output / "attack_dispatch_receipts.json", self.receipts)
        self.result, self.completed = result, True
        return result

    def close(self):
        global _BUSY
        if not self.completed or self.profile['profile'] == 'pilot':

            close_workers()
        else:
            _BUSY = False


def open_rollout(task, run_root, attempt_dir):
    return Rollout(task, run_root, attempt_dir)


def _recover_completed_receipt(task, run_root, directory, progress):
    candidates = []
    reservation = progress.get('pending_episode')
    if reservation and reservation.get('index') == task['episode_index']:
        candidates.append(_path(run_root, reservation['attempt_dir']))
    if progress.get('next_episode') == task['episode_index'] + 1 and progress.get('last_receipt'):
        candidates.append(_path(run_root, progress['last_receipt']).parent)
    for attempt in sorted((Path(run_root)/'attempts'/task['task_id']).glob('attempt_*'), reverse=True):
        if attempt not in candidates:
            candidates.append(attempt)
    for attempt in candidates:
        found = discover_completed_boundary(task, run_root, attempt)
        if found is not None:
            return finalize_completed_boundary(task, run_root, attempt)
    return None


def _failed_finish_observation(result, profile, completed_report_cycles):
    if (not isinstance(result, dict)
            or result.get('training') is not True or result.get('resolved_profile') != profile
            or type(completed_report_cycles) is not int
            or not 0 <= completed_report_cycles <= profile['H']):
        return None
    if result.get('status') == 'COMPLETE' and result.get('time') == profile['horizon'] and not result.get('engineering_errors'):
        return None
    consumed = {}
    for key in ('routing_decisions', 'optimizer_updates'):
        value = result.get(key)
        if type(value) is int and value >= 0:
            consumed[key] = value
    observed_time = result.get('time')
    if (type(observed_time) in (int, float) and 0 <= observed_time <= profile['horizon']
            and math.isfinite(observed_time)):
        consumed['time'] = observed_time
    consumed['report_cycles'] = completed_report_cycles
    errors = result.get('engineering_errors')
    first_error = ({key:errors[0].get(key) for key in ('time', 'kind', 'message', 'block_id')}
                   if isinstance(errors, list) and errors and isinstance(errors[0], dict) else None)
    return dict(source='NATIVE_FINISH_RPC_RESULT', native_result_status=result.get('status'),
        consumed_progress=consumed, engineering_error_count=len(errors) if isinstance(errors, list) else None,
        first_engineering_error=first_error,
        status='FAILED_UNCOMMITTED', physical_episode_accepted=False,
        scope='Observed rejected-trajectory counters only; no successful episode, checkpoint or commit implied')


def _train_victim(task, run_root, attempt_dir):
    global _BUSY
    p = _profile(task)
    index = int(task["episode_index"])
    limit=p['victim_episode_limit']
    if (index < 0 or (limit is not None and index >= limit) or
            p["profile"] not in ("compact_train", "full_train") or p["load"] != LOADS[index % 3]):
        raise ValueError("Full victim episode index and frozen mixed-load schedule required")
    directory = _directory(task, run_root)
    directory.mkdir(parents=True, exist_ok=True)
    progress_path = directory / "victim_progress.json"
    raw = json.loads(progress_path.read_text(encoding='utf-8')) if progress_path.exists() else {}
    recovered = _recover_completed_receipt(task, run_root, directory, raw)
    if recovered is not None:
        return recovered
    from launcher.leo_fix2 import deadline_remaining,validate_attempt_name
    from tmc_net.leo_gpu import execution_revision
    EXECUTION_REVISION=execution_revision()
    from launcher.engineering import require_train_parity
    deadline_remaining()
    validate_attempt_name(run_root,task,attempt_dir)
    if progress_path.exists():
        if raw.get('pending_episode'):
            raise BoundaryInvalid('Uncommitted checkpoint boundary; review before native start: '
                '.venvs/edge/bin/python tools/leo_recover_boundary.py --run-root '+str(Path(run_root))
                +' --victim-seed '+str(task['victim_seed'])+' --review')
        previous = load_boundary(progress_path, seed=task["victim_seed"], next_episode=index, profile=p,
                                 random_seed=task['random_seed'])
        if previous.get('training_profile') != {k: v for k, v in p.items() if k != 'load'}:
            raise RuntimeError('Frozen full victim training profile changed on resume')
    elif index == 0:
        previous = dict(environment="leo", victim_seed=task["victim_seed"], revision=profile_revision(p),
                        next_episode=0, pending_episode=None, checkpoint=None,
                        load_schedule=victim_schedule(p),
                        consumed_decisions=0, consumed_updates=0)
        previous['training_profile'] = {k: v for k, v in p.items() if k != 'load'}
        if full_profile(p['profile']):
            previous['training_routing_decisions'] = 0
            previous['training_budget_completed'] = False
    else:
        raise RuntimeError("Missing prior LEO episode boundary")
    if full_profile(p['profile']) and previous.get('training_budget_completed'):
        raise RuntimeError('Full victim routing budget already completed; no extra training episode permitted')

    final = directory / ("victim_episode_%03d" % (index + 1))
    staging = final.with_name(final.name + ".pending")
    if final.exists() or staging.exists():
        command = (".venvs/edge/bin/python tools/leo_recover_boundary.py --run-root "
                   + str(Path(run_root)) + " --victim-seed " + str(task['victim_seed']) + " --review")
        raise BoundaryInvalid("Existing checkpoint requires explicit boundary recovery before native start; " + command)
    if previous.get('checkpoint'):
        predecessor = _path(run_root, previous['checkpoint'])
        qualification=validate_committed_predecessor(predecessor,run_root,previous,
                            seed=task['victim_seed'],episode_index=index-1)
        if full_profile(p['profile']) and qualification['identity'].get('next_episode_seed') != task['random_seed']:
            raise BoundaryInvalid('Full predecessor does not register the next task random seed')
        atomic_json(Path(attempt_dir)/'predecessor_qualification.json',qualification)
    require_train_parity(_release_root())
    deadline_remaining()
    reservation = dict(previous, engineering_revision=ENGINEERING_REVISION,execution_revision=EXECUTION_REVISION,
                       pending_episode=dict(task=task, index=index, random_seed=task["random_seed"],
                       task_id=task['task_id'], load=task["load"], attempt_dir=_relative(run_root, attempt_dir)), status="RUNNING_RESERVED")
    atomic_json(progress_path, reservation)
    checkpoint = _path(run_root, previous["checkpoint"]) if previous.get("checkpoint") else None
    worker = None
    failed_finish = None
    completed_report_cycles = 0
    try:
        report_step(task, attempt_dir, 'native_initialize', cycle_completed=0, total_cycles=p['H'])
        worker = _acquire(task, attempt_dir, checkpoint, True)
        for cycle in range(p["H"]):
            report_step(task, attempt_dir, 'simulation_advance', cycle_completed=completed_report_cycles, total_cycles=p['H'])
            step = worker.call("advance")
            if step["cycle"] != cycle + 1 or step.get("training_capped"):
                raise RuntimeError("Compact training stopped before its physical endpoint")
            completed_report_cycles = step['cycle']
            report_step(task, attempt_dir, 'simulation_advance', cycle_completed=completed_report_cycles, total_cycles=p['H'])
        report_step(task, attempt_dir, 'native_finish', cycle_completed=completed_report_cycles, total_cycles=p['H'])
        result = worker.call("finish")
        if result["status"] != "COMPLETE" or result["time"] != p["horizon"] or result.get("engineering_errors"):
            failed_finish = _failed_finish_observation(result, p, completed_report_cycles)
            raise RuntimeError("Training did not complete its full native episode")
        final = directory / ("victim_episode_%03d" % (index + 1))
        staging = directory / ("victim_episode_%03d.pending" % (index + 1))
        if final.exists() or staging.exists():
            raise RuntimeError("Existing checkpoint requires explicit boundary recovery; refusing overwrite")
        report_step(task, attempt_dir, 'save_checkpoint', cycle_completed=completed_report_cycles, total_cycles=p['H'])
        worker.call("save_checkpoint", path=str(staging), boundary_task=task,
                    attempt_relative=_relative(run_root, attempt_dir))
        deadline_remaining()
        report_step(task, attempt_dir, 'readback', cycle_completed=completed_report_cycles, total_cycles=p['H'])
        validate_checkpoint(staging, task, _relative(run_root, attempt_dir))
        deadline_remaining()
        report_step(task, attempt_dir, 'publish_checkpoint', cycle_completed=completed_report_cycles, total_cycles=p['H'])
        publish_directory(staging, final)
        report_step(task, attempt_dir, 'rebind_checkpoint', cycle_completed=completed_report_cycles, total_cycles=p['H'])
        worker.call("rebind_model_checkpoint", old=str(staging), new=str(final))
        result.update(checkpoint=_relative(run_root, final), completed_episodes=index + 1,
            victim_seed=task["victim_seed"], random_seed=task["random_seed"], load=task["load"],
            revision=profile_revision(p), environment="leo", phase="train_victim", converged=False,
            evidence_kind="REAL_ENVIRONMENT", identity="AUTHOR_INITIALIZED_ORIGINAL_FULL_ADAPTATION" if full_profile(p['profile']) else "AUTHOR_INITIALIZED_COMPACT_ADAPTATION",
            task_id=task['task_id'], actual_physical_episode_complete=True,
            physical_episode_completed=True, native_episode_started_in_this_attempt=True,
            engineering_revision=ENGINEERING_REVISION,execution_revision=EXECUTION_REVISION,
            checkpoints=[_relative(run_root, final)])
        result['costs'] = dict(F=result.get('F',0), B=result.get('B',0), PGD_steps=0,
            environment_steps=p['H'], native_routing_decisions=result['episode_routing_decisions'],
            optimizer_updates=result['episode_optimizer_updates'])
        atomic_json(Path(attempt_dir) / 'cost.json', result['costs'])
        receipt = Path(attempt_dir) / "victim_training_receipt.json"
        atomic_json(receipt, result)
        boundary = dict(previous, next_episode=index + 1, pending_episode=None,execution_revision=EXECUTION_REVISION,
                        checkpoint=result["checkpoint"], status="COMPLETE_EPISODE_BOUNDARY",
                        last_receipt=_relative(run_root, receipt), consumed_decisions=result["routing_decisions"],
                        consumed_updates=result["optimizer_updates"], last_reliable_boundary=index)
        if full_profile(p['profile']):
            boundary.update(training_routing_decisions=result['training_routing_decisions'],
                            training_budget_completed=result['training_budget_completed'],
                            next_victim_random_seed=task['next_victim_random_seed'])
        if victim_endpoint(p, index+1, result.get('training_routing_decisions', 0)):
            if result["optimizer_updates"] <= 0:
                raise RuntimeError("Full training endpoint produced no optimizer update; do not freeze")
            atomic_json(directory / "victim.json", dict(boundary, status="FIXED_ENDPOINT_FROZEN",
                completed_episodes=index+1, checkpoint=result["checkpoint"],
                selection="exact routing training budget; complete physical endpoint" if full_profile(p['profile']) else "fixed episode 30",
                validation_selection=False, initialization="pinned author 2GT weights; independent adaptation seed",
                source_commit=worker.initial["receipt"]["source_commit"]))
        atomic_json(progress_path, boundary)
        _BUSY = False
        return result
    except BaseException as exc:


        failure = Path(attempt_dir) / "last_worker_failure.json"
        observed = json.loads(failure.read_text(encoding="utf-8")) if failure.exists() else {}
        consumed = observed.get('consumed_progress', {})
        if failed_finish is not None:
            consumed = dict(consumed) if isinstance(consumed, dict) else {}
            for key, value in failed_finish['consumed_progress'].items():
                previous_value = consumed.get(key)
                consumed[key] = max(previous_value, value) if type(previous_value) in (int, float) and math.isfinite(previous_value) else value
        timeout_path=Path(attempt_dir)/'native_rpc_timeout.json'
        timeout=json.loads(timeout_path.read_text(encoding='utf-8')) if timeout_path.exists() else {}
        if timeout:
            samples=[timeout.get('last_completed_boundary') or {},timeout.get('last_passive_observation') or {}]
            consumed=dict(consumed or {})
            for key in ('routing_decisions','optimizer_updates'):
                values=[sample[key] for sample in samples if isinstance(sample.get(key),int) and not isinstance(sample.get(key),bool)]
                if values:consumed[key]=max(values)
        if (final/MARKER).is_file() or (staging/MARKER).is_file():


            atomic_json(Path(attempt_dir)/'boundary_publication_error.json',
                        dict(error=repr(exc), engineering_revision=ENGINEERING_REVISION,
                             complete_marker_present=True, recovery='metadata-only validation required'))
            close_workers()
            raise
        atomic_json(Path(attempt_dir) / 'cost.json', dict(status='FAILED_UNCOMMITTED',
            consumed_progress=consumed, prior_boundary_decisions=previous.get('consumed_decisions',0),
            prior_boundary_updates=previous.get('consumed_updates',0),
            exact_cost_known=False, cost_after_last_boundary_unknown=True,
            cost_scope='OBSERVED_LOWER_BOUND' if consumed else 'UNKNOWN',
            additional_unobserved_updates=None, execution_revision=EXECUTION_REVISION,
            failed_finish_observation=failed_finish))
        atomic_json(progress_path, dict(reservation, status="NEEDS_REVIEW",
                    error=repr(exc), observed_progress=consumed or None,
                    failure_checkpoint=observed.get("failure_checkpoint")))
        close_workers()
        raise


def _threshold(task, run_root, method):
    if task['phase'] == 'technical' and task.get('technical_test_only_threshold') is not None:
        value = task['technical_test_only_threshold']
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            raise ValueError('Explicit finite technical-only threshold required')
        return float(value), 'EXPLICIT_TEST_ONLY_TECHNICAL_THRESHOLD'
    path = _path(run_root, task['calibration_checkpoint']) if task.get('calibration_checkpoint') else _directory(task, run_root) / 'calibration' / ('load_' + str(task['load'])) / 'thresholds.json'
    value = json.loads(path.read_text(encoding="utf-8"))
    if (value.get('model_seed') != task['victim_seed'] or value.get('load') != task['load']
            or len(set(value.get('sources', []))) != 8 or value.get('test_data_used') is not False
            or value.get('immutable') is not True):
        raise RuntimeError('Independent eight-episode load/model-specific calibration required')
    thresholds = value.get("thresholds", value.get("phi", {}))
    phi = thresholds[method]
    if not isinstance(phi, (int, float)) or not math.isfinite(phi):
        raise RuntimeError("Finite independently calibrated threshold required: " + method)
    return float(phi), str(path)


def _evaluate(task, run_root, attempt_dir):
    from tmc_net.attacks import choose_attack, score_views
    phase = task["phase"]
    method = "CLEAN" if phase in ("validate_victim", "calibrate") else task.get("method", "CLEAN")
    calibration = {name: [] for name in SCORE_METHODS}
    phi, threshold_path, policy, attacker_pointer = 0., None, None, None
    if method == "PAAD_Report" or phase == "validate_attacker":
        from .paad_training import load_frozen_attacker
        policy = load_frozen_attacker(task, run_root)
        if isinstance(policy, tuple):
            policy, attacker_pointer = policy
        method = "PAAD_Report"
    elif method != "CLEAN":
        phi, threshold_path = _threshold(task, run_root, method)
    rollout = open_rollout(task, run_root, attempt_dir)
    try:
        for cycle in range(rollout.H):
            report_step(task,attempt_dir,'calibration_scores' if phase=='calibrate' else 'report_attack',
                        cycle_completed=cycle,total_cycles=rollout.H)
            views = rollout.views(cycle)
            if phase == "calibrate":
                for name in SCORE_METHODS:
                    scored = score_views(name, views, rollout.q_fn)
                    calibration[name].append(reduce_score(scored["scores"]))
            if policy is None:
                decision = choose_attack(method, views, rollout.q_fn, cycle=cycle, H=rollout.H,
                    remaining_budget=rollout.remaining_budget, phi=phi,
                    seed=int(task["random_seed"]) * 1000 + cycle, epsilon=rollout.profile["epsilon"],
                    steps=rollout.profile["pgd_steps"], alpha=rollout.profile["step_size"])
            else:
                decision = policy.choose(views, rollout.q_fn, cycle=cycle, H=rollout.H,
                    remaining_budget=rollout.remaining_budget, training=False, deterministic=True)
            rollout.step(decision)
        result = rollout.finish()
        result.update(method=method, phase=phase, threshold_path=threshold_path,
                      task_id=task['task_id'], actual_physical_episode_complete=True,
                      physical_episode_completed=True)
        if attacker_pointer is not None:
            result['attacker_checkpoint'] = attacker_pointer['checkpoint']
            result['attacker_training_identity'] = policy.config['training_revision']
        if phase == "calibrate":
            path = Path(attempt_dir) / "calibration_scores.json"
            atomic_json(path, calibration)
            result["calibration_scores_path"] = _relative(run_root, path)
            result["calibration_scope"] = "single independent clean physical trajectory; all method scores; no test data"
        return result
    finally:
        rollout.close()


def execute(task, run_root, attempt_dir):
    _profile(task)
    Path(attempt_dir).mkdir(parents=True, exist_ok=True)
    phase = task["phase"]
    if phase == "train_victim":
        return _train_victim(task, run_root, attempt_dir)
    if phase == "train_attacker":
        from .paad_training import execute_episode
        return execute_episode(task, run_root, attempt_dir, open_rollout)
    if phase in ("validate_victim", "calibrate", "validate_attacker", "evaluate", "technical"):
        return _evaluate(task, run_root, attempt_dir)
    raise ValueError("Unknown full compact LEO phase: " + str(phase))


def readiness(task=None, run_root=None):
    import importlib.util
    root = _release_root()
    spec = importlib.util.spec_from_file_location('release_leo_assets', root / 'tools/setup_leo.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assets = module.inventory(root)
    from tmc_net import leo_gpu
    gpu_mode = leo_gpu.enabled() or (root / leo_gpu.STATE / 'transaction.json').is_file()
    python = root / '.venvs' / ('leo_gpu' if gpu_mode else 'leo') / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    blockers = []
    if not assets['source_and_assets_present']:
        blockers.append('PINNED_SIMULATIONRL_GATEWAYS_TIFF_AUTHOR_Q_AND_TARGET_REQUIRED')
    if not python.is_file():
        blockers.append('ISOLATED_LEO_TF_PYTHON_REQUIRED')
    if task is not None:
        try:
            _profile(task)
            if task['phase'] != 'train_victim':
                frozen_victim(task, run_root)
        except (ValueError, RuntimeError, FileNotFoundError, KeyError) as exc:
            blockers.append(str(exc))
    return dict(ready=not blockers, blockers=blockers, assets=assets,
                device='GPU1_TF_AND_TORCH_FP32' if gpu_mode else 'CPU_EXPLICIT', threads=1, native_status='NOT_RUN_BY_READINESS',
                dependencies=['TensorFlow2.13', 'Keras2.13', 'SimPy', 'numpy', 'pandas', 'scipy', 'networkx',
                              'numba', 'Pillow', 'geopy', 'folium', 'IPython', 'seaborn', 'matplotlib'],
                execution='private TF process; parent Torch bridge; no old runtime import')
