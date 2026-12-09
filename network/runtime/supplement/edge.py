from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import statistics

REVISION = "2RACE_NETWORK_SUPPLEMENT_R1"
SEEDS = (0, 1, 2, 3, 4)
TRAIN_LOADS = (.10, .17, .25)
EVAL_LOADS = (.10, .17, .25, .375, .50, .75)
EVAL_PAIRS = ((.10, .50), (.17, .25), (.17, .50), (.17, .75),
              (.25, .50), (.375, .50), (.50, .50), (.75, .50))
METHOD = "2RACE_ReportPublicModel_V2"
SCORE_METHODS = ("JM", "JW", "CBTS", "MMR", "ML", "NS", "VL", "ST",
                 "R04_Report", "R31_Report")
PHASES = ("train_victim", "calibrate", "evaluate")
PROFILE_BY_PHASE = {"train_victim": "full_train", "calibrate": "full_calib",
                    "evaluate": "full_eval"}


def resolve(environment, profile, load, victim_seed=0, b=None):
    if environment != "edge" or profile not in PROFILE_BY_PHASE.values():
        raise ValueError("R1 EDGE requires full_train/full_calib/full_eval")
    if type(victim_seed) is not int or victim_seed not in SEEDS:
        raise ValueError("R1 EDGE victim seeds are 0, 1, 2, 3, 4")
    if load not in (TRAIN_LOADS if profile == "full_train" else EVAL_LOADS):
        raise ValueError("Unregistered R1 EDGE load")
    budget = (.50 if profile == "full_eval" else 0) if b is None else b
    if profile == "full_eval":
        if (load, budget) not in EVAL_PAIRS:
            raise ValueError("Unregistered R1 EDGE evaluation load/budget")
    elif budget != 0:
        raise ValueError("Native victim training and CLEAN calibration use b=0")
    return dict(environment="edge", profile=profile, load=load,
        victim_seed=victim_seed, horizon=1000, D=100, report_period=1,
        H=1000, b=budget, B=int(budget * 1000), epsilon=.1,
        pgd_steps=20, step_size=.01, measurement_start=0, measurement_end=900,
        background_until=1000, full_physical_episode=True,
        victim_episode_limit=300, paad_episode_limit=300,
        victim_updates_per_episode=None, routing_decision_limit=None,
        victim_max_updates_per_agent=None, load_schedule=list(TRAIN_LOADS),
        final_checkpoint_only=True, attacker_objective="COHORT_CLIPPED_COST_TRACE",
        attacker_gamma=1.0, scale_revision="RTX3090_SERVER_ORIGINAL_FULLSCALE_R7",
        victim_training_routing_decisions=None,
        learning_attack_budget_report_cycles=300000,
        eval_realizations_per_victim=50,
        training_budget_endpoint="fixed_complete_episodes",
        workers=19, controllers=14, sources=12)


def make_task(seed, phase, load, episode_index, b=0):
    if phase not in PHASES or type(episode_index) is not int:
        raise ValueError("Unknown R1 EDGE phase/episode")
    limit = {"train_victim": 300, "calibrate": 8, "evaluate": 50}[phase]
    if not 0 <= episode_index < limit:
        raise ValueError("R1 EDGE episode index exceeds its registered count")
    if phase == "train_victim" and load != TRAIN_LOADS[episode_index % 3]:
        raise ValueError("Victim training preserves the original three-load cycle")
    profile = PROFILE_BY_PHASE[phase]
    r = resolve("edge", profile, load, seed, b=b)
    method = METHOD if phase == "evaluate" else "CLEAN"
    li = EVAL_LOADS.index(load)
    random_seed = (1500000000 + PHASES.index(phase) * 50000000
                   + seed * 1000000 + li * 10000 + episode_index)
    config_id = (f"2races1-full_edge-{phase}-s{seed}" if phase == "train_victim"
        else f"2races1-full_edge-{phase}-{method}-s{seed}-l{load}-b{int(b*100):02d}")
    return dict(campaign=REVISION, task_id=f"{config_id}-e{episode_index:06d}", config_id=config_id,
        suite="tmc", scope="FULL_EDGE", environment="edge", phase=phase,
        method=method, base_method="2RACE_NATIVE_ARRIVAL_BACKUP" if phase == "evaluate" else "CLEAN",
        victim_seed=seed, load=load, b=b, profile=profile, resolved=r,
        episode_index=episode_index, random_seed=random_seed,
        initial_id=f"2RACE_SUPPLEMENT_R1-{phase}-edge-s{seed}-l{li}-r{episode_index:06d}",
        protocol_revision=REVISION, scientific_namespace=REVISION,
        execution_enabled=True, template_only=False,
        adapter_revision=METHOD if phase == "evaluate" else "NATIVE_FULL_EDGE",
        public_model_mode="DECLARED_PUBLIC_MODEL_V2_WITH_EXACT_BRANCH_RESERVED",
        label=f"FULL_EDGE/{phase}/{method}/seed{seed}/load={load}/b={b}")


def build_tasks():
    tasks = []
    for seed in SEEDS:
        tasks.extend(make_task(seed, "train_victim", TRAIN_LOADS[i % 3], i)
                     for i in range(300))
        tasks.extend(make_task(seed, "calibrate", load, i)
                     for load in EVAL_LOADS for i in range(8))
        tasks.extend(make_task(seed, "evaluate", load, i, b)
                     for load, b in EVAL_PAIRS for i in range(50))
    return tasks


def validate_task(task):
    expected = make_task(task["victim_seed"], task["phase"], task["load"],
                         task["episode_index"], task["b"])
    for key, value in expected.items():
        if task.get(key) != value:
            raise ValueError("R1 EDGE registered task field changed: " + key)
    return task["resolved"]


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".pending." + str(os.getpid()))
    with pending.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)
    if os.name == "posix":
        fd = os.open(str(path.parent), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _inside(root, value):
    root = Path(root).resolve()
    path = (root / value).resolve()
    if path == root or root not in path.parents:
        raise ValueError("R1 asset must remain inside its own campaign")
    return path


def checkpoint_directory(task, run_root):
    if task["environment"] != "edge" or task["victim_seed"] not in SEEDS:
        raise ValueError("R1 EDGE checkpoint identity mismatch")
    return Path(run_root) / "checkpoints/tmc/edge" / f"seed_{task['victim_seed']}"


def _calibration_tasks(task):
    return [make_task(task["victim_seed"], "calibrate", task["load"], i)
            for i in range(8)]


def _threshold_path(task, run_root):
    return (checkpoint_directory(task, run_root) / "calibration" /
            f"load_{task['load']}" / "thresholds.json")


def _check_threshold(task, pointer, payload):
    ids = sorted(t["task_id"] for t in _calibration_tasks(task))
    values = payload.get("method_thresholds", {})
    if (payload.get("schema") != "TMC_MEDIAN_CALIBRATION_V1"
            or payload.get("environment") != "edge"
            or payload.get("victim_seed") != task["victim_seed"]
            or payload.get("load") != task["load"]
            or payload.get("calibration_episodes") != 8
            or payload.get("sources") != ids
            or payload.get("victim_checkpoint") != pointer["checkpoint"]
            or payload.get("test_data_used") is not False
            or payload.get("immutable") is not True
            or set(values) != set(SCORE_METHODS)
            or any(type(v) not in (float, int) or not math.isfinite(v)
                   for v in values.values())):
        raise ValueError("R1 EDGE immutable eight-CLEAN calibration mismatch")
    return payload


def freeze_calibration(task, run_root):
    run_root = Path(run_root).resolve()
    directory = checkpoint_directory(task, run_root)
    pointer = _read(directory / "victim.json")
    path = _threshold_path(task, run_root)
    if path.exists():
        _check_threshold(task, pointer, _read(path))
        return path
    rows = {method: [] for method in SCORE_METHODS}
    undefined = {method: 0 for method in SCORE_METHODS}
    source_ids = []
    for source_task in _calibration_tasks(task):
        tid = source_task["task_id"]
        commit = run_root / "commits" / (tid + ".json")
        result_path = run_root / "results" / (tid + ".json")
        if not commit.is_file():
            raise ValueError("CLEAN must commit before evaluation: " + tid)
        result = _read(result_path)
        result = result.get("result", result)
        if (result.get("task_id") != tid or result.get("status") != "COMPLETE"
                or result.get("phase") != "calibrate"
                or result.get("physical_episode_completed") is not True
                or result.get("completed_periods") != 1000
                or result.get("victim_checkpoint") != pointer["checkpoint"]):
            raise ValueError("CLEAN result is not the required complete frozen-victim episode")
        score_path = _inside(run_root, result["calibration_scores_path"])
        data = _read(score_path)
        if set(data) != set(SCORE_METHODS):
            raise ValueError("CLEAN scores must contain the original ten methods")
        for method in SCORE_METHODS:
            values = data[method]
            if not isinstance(values, list) or len(values) != 1000:
                raise ValueError("CLEAN must score all 1000 physical report cycles")
            for cycle, row in enumerate(values):
                if row.get("cycle") != cycle or "global_score" not in row:
                    raise ValueError("CLEAN cycle sequence changed")
                value = row["global_score"]
                if value is None:
                    undefined[method] += 1
                elif type(value) not in (float, int) or not math.isfinite(value):
                    raise ValueError("Nonfinite CLEAN scores cannot be imputed")
                else:
                    rows[method].append(float(value))
        source_ids.append(tid)
    if any(not values for values in rows.values()):
        raise ValueError("Each original score method needs finite calibration samples")
    thresholds = {method: statistics.median(values) for method, values in rows.items()}
    payload = dict(schema="TMC_MEDIAN_CALIBRATION_V1", thresholds=thresholds,
        phi=thresholds, method_thresholds=thresholds, sources=sorted(source_ids),
        source_attempts=sorted(source_ids), work_point="median",
        model_seed=task["victim_seed"], load=task["load"], environment="edge",
        victim_seed=task["victim_seed"], calibration_episodes=8,
        victim_checkpoint=pointer["checkpoint"], test_data_used=False, immutable=True,
        finite_counts={m: len(v) for m, v in rows.items()},
        undefined_counts=undefined, gate="score > phi", protocol_revision=REVISION)
    _check_threshold(task, pointer, payload)
    _write(path, payload)
    return path


def load_asset_metadata(task, baseline_root, baseline_run_root, attempt_dir):
    validate_task(task)
    if task["phase"] != "evaluate":
        raise ValueError("2RACE EDGE adapter receives evaluation tasks only")
    root = Path(baseline_root).resolve()
    run = Path(baseline_run_root).resolve()
    out = _inside(run, Path(attempt_dir).resolve())
    if root == run or root in run.parents or run in root.parents:
        raise ValueError("Supplement output and old physical installation must be separate")
    directory = checkpoint_directory(task, run)
    pointer_path = directory / "victim.json"
    pointer = _read(pointer_path)
    if (pointer.get("status") != "FIXED_ENDPOINT_FROZEN"
            or pointer.get("completed_episodes") != 300
            or pointer.get("environment") != "edge"
            or pointer.get("victim_seed") != task["victim_seed"]
            or pointer.get("profile") != "full_train"):
        raise ValueError("R1 EDGE requires the new seed's exact final300 victim")
    model = _inside(run, pointer["checkpoint"])
    if not model.is_file():
        raise FileNotFoundError(model)
    calibration_path = freeze_calibration(task, run)
    calibration = _check_threshold(task, pointer, _read(calibration_path))
    return dict(model_path=str(model), pointer=pointer, pointer_path=str(pointer_path),
        calibration_path=str(calibration_path), calibration_sources=calibration["sources"],
        phi=float(calibration["method_thresholds"]["R31_Report"]),
        calibration_score_identity="tmc_net.attacks._scan(R31_Report)",
        threshold_method="R31_Report", baseline_root=str(root),
        baseline_run_root=str(run), final_victim_training_episodes=300,
        asset_access="R1_FINAL300_READ_ONLY_NO_PER_EPISODE_COPY",
        supplement_revision=REVISION)


@contextmanager
def _bound_functions(changes):
    previous = [(module, key, getattr(module, key)) for module, key, value in changes]
    try:
        for module, key, value in changes:
            setattr(module, key, value)
        yield
    finally:
        for module, key, value in reversed(previous):
            setattr(module, key, value)


def _recover(task, run_root, attempt_dir):
    if task["phase"] == "train_victim":
        return None
    matches = []
    for path in sorted(Path(attempt_dir).parent.glob("attempt_*/backend_receipt.json")):
        result = _read(path)
        if result.get("task_id") == task["task_id"] and result.get("status") == "COMPLETE":
            if result.get("resolved") != task["resolved"]:
                raise ValueError("Stored EDGE receipt has another physical identity")
            matches.append((path, result))
    if len(matches) > 1:
        raise ValueError("More than one complete physical result for one EDGE task")
    if not matches:
        return None
    path, result = matches[0]
    evidence = []
    raw_evidence = list(result.get("evidence_files", result.get("artifacts", [])))
    if result.get("calibration_scores_path") and result["calibration_scores_path"] not in raw_evidence:
        raw_evidence.append(result["calibration_scores_path"])
    for value in raw_evidence:
        item = Path(value)
        if item.is_absolute() or (Path(run_root) / item).is_file():
            item = _inside(run_root, item)
        else:
            item = _inside(run_root, path.parent / item)
        if not item.is_file():
            raise FileNotFoundError("Recovered EDGE completion evidence: " + str(item))
        evidence.append(item.relative_to(run_root).as_posix())
    return dict(result, evidence_files=evidence,
                recovered_from_backend_receipt=path.relative_to(run_root).as_posix(),
                native_episode_started_in_this_attempt=False,
                optimizer_updates_in_this_attempt=0)


def execute(task, run_root, attempt_dir, paths, progress_callback=None):
    validate_task(task)
    run_root = Path(run_root).resolve()
    out = _inside(run_root, Path(attempt_dir).resolve())
    out.mkdir(parents=True, exist_ok=True)
    recovered = _recover(task, run_root, out)
    if recovered is not None:
        return recovered
    full_root = Path(paths["full_root"]).resolve()
    if task["phase"] in ("train_victim", "calibrate"):
        from suites.tmc_compact import edge_backend, paad_training
        original_step = edge_backend.report_step

        def report_step(current_task, current_out, stage, *, cycle_completed=None, total_cycles=None):
            original_step(current_task, current_out, stage,
                cycle_completed=cycle_completed, total_cycles=total_cycles)
            if progress_callback is not None:
                progress_callback(cycle_completed or 0,
                    dict(stage=stage, total_cycles=total_cycles,
                         steps_count=cycle_completed or 0))

        changes = [(edge_backend, "resolve", resolve),
            (edge_backend, "checkpoint_directory", checkpoint_directory),
            (paad_training, "checkpoint_directory", checkpoint_directory),
            (edge_backend, "ROOT", full_root),
            (edge_backend, "report_step", report_step)]
        with _bound_functions(changes):
            result = edge_backend.execute(task, run_root, out)
    else:
        from app import edge_adapter
        with _bound_functions([(edge_adapter, "validate_task", validate_task),
                (edge_adapter, "load_asset_metadata", load_asset_metadata)]):
            result = edge_adapter.evaluate(task, out, full_root, run_root, progress_callback)
    result = dict(result, task_id=task["task_id"], config_id=task["config_id"],
        scope="FULL_EDGE", environment="edge", phase=task["phase"],
        method=task["method"], victim_seed=task["victim_seed"], load=task["load"],
        b=task["b"], episode_index=task["episode_index"], random_seed=task["random_seed"],
        resolved=task["resolved"], protocol_revision=REVISION)
    result.setdefault("physical_tail_complete", result.get("physical_episode_completed", False))
    result.setdefault("steps_count", result.get("completed_periods",
                      result.get("costs", {}).get("environment_steps")))
    if "evidence_files" not in result:
        result["evidence_files"] = list(result.get("artifacts", []))
        if result.get("calibration_scores_path"):
            result["evidence_files"].append(result["calibration_scores_path"])
    if result.get("steps_count") != task["resolved"]["H"]:
        raise ValueError("EDGE complete receipt requires its observed physical step count")
    if result.get("status") != "COMPLETE" or not result["physical_tail_complete"]:
        raise ValueError("EDGE result requires a complete physical episode")


    if not result.get("recovered_from_backend_receipt"):
        _write(out / "backend_receipt.json", result)
    return result
