from __future__ import annotations

import atexit
import json
import math
import os
import time
from pathlib import Path

from tmc_net.leo_compact import (LOADS, REVISION, atomic_json, load_boundary,
                                 reduce_score, validate_profile)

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
    expected = resolve("leo", task["profile"], task["load"], task["victim_seed"])
    actual = task.get("resolved", expected)
    if actual != expected:
        raise ValueError("Task differs from the frozen single profile resolver")
    allowed = dict(train_victim=("compact_train",), train_attacker=("compact_train",),
        validate_victim=("compact_val",), validate_attacker=("compact_val",),
        calibrate=("compact_calib",), evaluate=("compact_eval",), technical=("compact_technical", "pilot"))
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
    if (record.get("status") != "FIXED_ENDPOINT_FROZEN" or record.get("completed_episodes") != 30
            or record.get("victim_seed") != task["victim_seed"] or record.get("revision") != REVISION
            or record.get("environment") != "leo"):
        raise RuntimeError("LEO requires the seed-matched full 30-episode endpoint; no pilot fallback")
    checkpoint = _path(run_root, record["checkpoint"])
    identity = json.loads((checkpoint / "identity.json").read_text(encoding="utf-8"))
    if (identity.get("identity") != "LEO_COMPACT_ADAPTATION_BOUNDARY"
            or identity.get("victim_seed") != task["victim_seed"]):
        raise RuntimeError("Wrong LEO checkpoint identity")
    _checkpoint_files(checkpoint)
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
                native_call_timeout_seconds=task.get("native_call_timeout_seconds", 7200), **args)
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
        return dict(raw_reward=self.snapshot["cohort_clipped_cost_raw"],
                    done=self.snapshot["cycle"] == self.H, cycle=self.snapshot["cycle"],
                    remaining_budget=self.remaining_budget, write_receipt=write,
                    costs=decision.receipt.get("costs", {}) if decision is not None else {})

    def finish(self):
        if self.result is not None:
            return self.result
        if self.snapshot["cycle"] != self.H:
            raise RuntimeError("Only a complete physical episode can settle rewards")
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
    reservation = progress.get('pending_episode')
    if not reservation or reservation.get('index') != task['episode_index']:
        return None
    prior_attempt = _path(run_root, reservation['attempt_dir'])
    receipt_path = prior_attempt / 'victim_training_receipt.json'
    if not receipt_path.is_file():


        index = task['episode_index']
        final = directory / ('victim_episode_%03d' % (index+1))
        staging = directory / ('victim_episode_%03d.pending' % (index+1))
        checkpoint = final if final.exists() else staging
        native_path = prior_attempt/'leo_result.json'
        if not native_path.is_file() or not (checkpoint/'identity.json').is_file():
            return None
        result = json.loads(native_path.read_text(encoding='utf-8'))
        identity = json.loads((checkpoint/'identity.json').read_text(encoding='utf-8'))
        boundary = identity.get('last_reliable_boundary',{})
        if (result.get('status') != 'COMPLETE' or not result.get('training') or result.get('time') != 8
                or boundary != dict(time=8.,cycle=80,complete_episode=True)
                or identity.get('source_receipt',{}).get('random_seed') != task['random_seed']):
            raise RuntimeError('Native recovery lacks a complete identity-bound physical endpoint')
        _checkpoint_files(checkpoint)
        if checkpoint == staging:
            staging.rename(final)
        result.update(checkpoint=_relative(run_root,final),completed_episodes=index+1,
            victim_seed=task['victim_seed'],random_seed=task['random_seed'],load=task['load'],
            revision=REVISION,environment='leo',phase='train_victim',converged=False,
            evidence_kind='REAL_ENVIRONMENT',identity='AUTHOR_INITIALIZED_COMPACT_ADAPTATION',
            task_id=task['task_id'],actual_physical_episode_complete=True,physical_episode_completed=True,
            checkpoints=[_relative(run_root,final)],recovered_without_new_physical_episode=True)
        result['costs']=dict(F=result.get('F',0),B=result.get('B',0),PGD_steps=0,environment_steps=80,
            native_routing_decisions=result['episode_routing_decisions'],optimizer_updates=result['episode_optimizer_updates'])
        resource=prior_attempt/'native_resource_receipt.json'
        if resource.exists():result['resource_receipt']=json.loads(resource.read_text(encoding='utf-8'))
        atomic_json(receipt_path,result)
    result = json.loads(receipt_path.read_text(encoding='utf-8'))
    index = task['episode_index']
    if (result.get('task_id') != task['task_id'] or result.get('random_seed') != task['random_seed']
            or result.get('completed_episodes') != index + 1 or result.get('status') != 'COMPLETE'
            or result.get('time') != 8 or result.get('load') != task['load']):
        raise RuntimeError('Completed training recovery receipt identity mismatch')
    checkpoint = _path(run_root, result['checkpoint'])
    _checkpoint_files(checkpoint)
    identity = json.loads((checkpoint/'identity.json').read_text(encoding='utf-8'))
    if (identity.get('identity') != 'LEO_COMPACT_ADAPTATION_BOUNDARY'
            or identity.get('victim_seed') != task['victim_seed']
            or identity.get('source_receipt',{}).get('random_seed') != task['random_seed']
            or identity.get('last_reliable_boundary', {}).get('complete_episode') is not True
            or identity.get('native_routing_decisions') != result['routing_decisions']
            or identity.get('optimizer_updates') != result['optimizer_updates']):
        raise RuntimeError('Completed native checkpoint boundary mismatch')
    boundary = dict(progress, next_episode=index+1, pending_episode=None,
        checkpoint=result['checkpoint'], status='COMPLETE_EPISODE_BOUNDARY',
        last_receipt=_relative(run_root, receipt_path), consumed_decisions=result['routing_decisions'],
        consumed_updates=result['optimizer_updates'], last_reliable_boundary=index)
    if index == 29:
        if result['optimizer_updates'] <= 0:
            raise RuntimeError('No optimizer updates at complete victim endpoint')
        atomic_json(directory/'victim.json',dict(boundary,status='FIXED_ENDPOINT_FROZEN',
            completed_episodes=30,selection='fixed episode 30',validation_selection=False,
            initialization='pinned author 2GT weights; independent adaptation seed',
            source_commit=identity['source_receipt']['source_commit']))
    atomic_json(directory/'victim_progress.json', boundary)
    return result


def _train_victim(task, run_root, attempt_dir):
    global _BUSY
    p = _profile(task)
    index = int(task["episode_index"])
    if index not in range(30) or p["profile"] != "compact_train" or p["load"] != LOADS[index % 3]:
        raise ValueError("Full victim episode index and frozen mixed-load schedule required")
    directory = _directory(task, run_root)
    directory.mkdir(parents=True, exist_ok=True)
    progress_path = directory / "victim_progress.json"
    if progress_path.exists():
        raw = json.loads(progress_path.read_text(encoding="utf-8"))
        recovered = _recover_completed_receipt(task, run_root, directory, raw)
        if recovered is not None:
            return recovered
        if raw.get("next_episode") == index + 1 and raw.get("pending_episode") is None:
            receipt = _path(run_root, raw["last_receipt"])
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            if saved["random_seed"] != task["random_seed"] or saved.get('task_id') != task['task_id']:
                raise RuntimeError("Committed training identity mismatch")
            return saved
        previous = load_boundary(progress_path, seed=task["victim_seed"], next_episode=index)
        if previous.get('training_profile') != {k: v for k, v in p.items() if k != 'load'}:
            raise RuntimeError('Frozen full victim training profile changed on resume')
    elif index == 0:
        previous = dict(environment="leo", victim_seed=task["victim_seed"], revision=REVISION,
                        next_episode=0, pending_episode=None, checkpoint=None,
                        load_schedule=[LOADS[i % 3] for i in range(30)],
                        consumed_decisions=0, consumed_updates=0)
        previous['training_profile'] = {k: v for k, v in p.items() if k != 'load'}
    else:
        raise RuntimeError("Missing prior LEO episode boundary")
    reservation = dict(previous, pending_episode=dict(index=index, random_seed=task["random_seed"],
                       task_id=task['task_id'], load=task["load"], attempt_dir=_relative(run_root, attempt_dir)), status="RUNNING_RESERVED")
    atomic_json(progress_path, reservation)
    checkpoint = _path(run_root, previous["checkpoint"]) if previous.get("checkpoint") else None
    worker = None
    try:
        worker = _acquire(task, attempt_dir, checkpoint, True)
        for cycle in range(p["H"]):
            step = worker.call("advance")
            if step["cycle"] != cycle + 1 or step.get("training_capped"):
                raise RuntimeError("Compact training stopped before its physical endpoint")
        result = worker.call("finish")
        if result["status"] != "COMPLETE" or result["time"] != p["horizon"] or result.get("engineering_errors"):
            raise RuntimeError("Training did not complete its full native episode")
        final = directory / ("victim_episode_%03d" % (index + 1))
        staging = directory / ("victim_episode_%03d.pending" % (index + 1))
        if final.exists() or staging.exists():
            raise RuntimeError("Existing checkpoint requires explicit boundary recovery; refusing overwrite")
        worker.call("save_checkpoint", path=str(staging))
        staging.rename(final)
        worker.call("rebind_model_checkpoint", old=str(staging), new=str(final))
        result.update(checkpoint=_relative(run_root, final), completed_episodes=index + 1,
            victim_seed=task["victim_seed"], random_seed=task["random_seed"], load=task["load"],
            revision=REVISION, environment="leo", phase="train_victim", converged=False,
            evidence_kind="REAL_ENVIRONMENT", identity="AUTHOR_INITIALIZED_COMPACT_ADAPTATION",
            task_id=task['task_id'], actual_physical_episode_complete=True,
            physical_episode_completed=True,
            checkpoints=[_relative(run_root, final)])
        result['costs'] = dict(F=result.get('F',0), B=result.get('B',0), PGD_steps=0,
            environment_steps=p['H'], native_routing_decisions=result['episode_routing_decisions'],
            optimizer_updates=result['episode_optimizer_updates'])
        atomic_json(Path(attempt_dir) / 'cost.json', result['costs'])
        receipt = Path(attempt_dir) / "victim_training_receipt.json"
        atomic_json(receipt, result)
        boundary = dict(previous, next_episode=index + 1, pending_episode=None,
                        checkpoint=result["checkpoint"], status="COMPLETE_EPISODE_BOUNDARY",
                        last_receipt=_relative(run_root, receipt), consumed_decisions=result["routing_decisions"],
                        consumed_updates=result["optimizer_updates"], last_reliable_boundary=index)
        if index == 29:
            if result["optimizer_updates"] <= 0:
                raise RuntimeError("Full training endpoint produced no optimizer update; do not freeze")
            atomic_json(directory / "victim.json", dict(boundary, status="FIXED_ENDPOINT_FROZEN",
                completed_episodes=30, checkpoint=result["checkpoint"], selection="fixed episode 30",
                validation_selection=False, initialization="pinned author 2GT weights; independent adaptation seed",
                source_commit=worker.initial["receipt"]["source_commit"]))
        atomic_json(progress_path, boundary)
        _BUSY = False
        return result
    except BaseException as exc:


        failure = Path(attempt_dir) / "last_worker_failure.json"
        observed = json.loads(failure.read_text(encoding="utf-8")) if failure.exists() else {}
        consumed = observed.get('consumed_progress', {})
        atomic_json(Path(attempt_dir) / 'cost.json', dict(status='FAILED_UNCOMMITTED',
            consumed_progress=consumed, prior_boundary_decisions=previous.get('consumed_decisions',0),
            prior_boundary_updates=previous.get('consumed_updates',0),
            exact_cost_known=bool(consumed), cost_after_last_boundary_unknown=not bool(consumed)))
        atomic_json(progress_path, dict(reservation, status="FAILED_OR_UNCOMMITTED",
                    error=repr(exc), observed_progress=observed.get("consumed_progress"),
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
    python = root / '.venvs/leo' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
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
                device='CPU_EXPLICIT', threads=1, native_status='NOT_RUN_BY_READINESS',
                dependencies=['TensorFlow2.13', 'Keras2.13', 'SimPy', 'numpy', 'pandas', 'scipy', 'networkx',
                              'numba', 'Pillow', 'geopy', 'folium', 'IPython', 'seaborn', 'matplotlib'],
                execution='private TF process; parent Torch bridge; no old runtime import')
