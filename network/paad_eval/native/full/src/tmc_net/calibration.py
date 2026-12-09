from __future__ import annotations

import json
import math
from pathlib import Path
import statistics

from .schedule import tasks

CALIBRATION_METHODS = ("JM", "JW", "CBTS", "MMR", "ML", "NS", "VL", "ST", "R04_Report", "R31_Report")
CALIBRATION_RULE = "MEDIAN_OF_FINITE_GLOBAL_PERIOD_SCORES_EIGHT_CALIB_SEEDS_STRICT_GREATER_GATE_V1"
CALIBRATION_SEEDS = tuple(range(1000, 1008))


class CalibrationError(RuntimeError):
    pass


def lock_path(root, environment):
    if environment not in ("edge", "leo"):
        raise CalibrationError("UNKNOWN_CALIBRATION_ENVIRONMENT")
    return Path(root)/"runs/pilot/checkpoints"/environment/"calibration.json"


def global_period_score(scored):
    values = list(scored["scores"].values())
    if not values or any(value is None for value in values):
        return None
    if any(not math.isfinite(float(value)) for value in values):
        raise CalibrationError("NONFINITE_DEFINED_CALIBRATION_SCORE")
    return max(float(value) for value in values)


def _build(root, environment):
    root = Path(root).resolve()
    plan = json.loads((root/"configs/experiment_plan.json").read_text(encoding="utf-8"))
    if tuple(plan["pilot_schedule"]["calibration_seeds"]) != CALIBRATION_SEEDS:
        raise CalibrationError("CALIBRATION_SEEDS_DIFFER_FROM_PRE_REGISTERED_EIGHT")
    selected = [task for task in tasks(plan) if task["environment"] == environment and task["phase"] == "CALIB" and task["method"] == "CLEAN"]
    if len(selected) != 8 or {task["seed"] for task in selected} != set(CALIBRATION_SEEDS):
        raise CalibrationError("EXACT_EIGHT_CALIB_TASK_IDENTITIES_REQUIRED")
    samples = {method: [] for method in CALIBRATION_METHODS}
    undefined = {method: 0 for method in CALIBRATION_METHODS}
    sources, victims = [], set()
    for task in selected:
        folder = root/"runs/pilot/tasks"/task["task_id"]
        complete = []
        for result_path in sorted(folder.glob("attempt-*/result.json")):
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if result.get("status") == "COMPLETE" and result.get("task") == task:
                if result.get("evidence_kind") != "REAL_ENVIRONMENT" or result.get("generated", 0) <= 0:
                    raise CalibrationError("CALIBRATION_REQUIRES_REAL_MEASURED_COMPLETE_TASK")
                complete.append((result_path, result))
        if len(complete) != 1:
            raise CalibrationError(f"CALIBRATION_REQUIRES_ONE_COMPLETE_SEED_{task['seed']}_FOUND_{len(complete)}")
        result_path, result = complete[0]
        victim = result.get("victim_checkpoint")
        if not isinstance(victim, str) or not victim:
            raise CalibrationError("CALIBRATION_RESULT_MISSING_FROZEN_VICTIM_IDENTITY")
        victims.add(victim)
        score_path = result_path.parent/"calibration_scores.json"
        if not score_path.is_file():
            raise CalibrationError("CALIBRATION_SCORE_EVIDENCE_MISSING: " + str(score_path))
        scores = json.loads(score_path.read_text(encoding="utf-8"))
        if set(scores) != set(CALIBRATION_METHODS):
            raise CalibrationError("CALIBRATION_MUST_COVER_ALL_TEN_FIXED_SCORE_METHODS")
        counts = {}
        for method in CALIBRATION_METHODS:
            rows = scores[method]
            if not isinstance(rows, list) or len(rows) != task["H"]:
                raise CalibrationError("CALIBRATION_REQUIRES_EACH_PREDETERMINED_PERIOD: " + method)
            counts[method] = dict(finite=0, undefined=0)
            for cycle, row in enumerate(rows):
                if not isinstance(row, dict) or row.get("cycle") != cycle or "global_score" not in row:
                    raise CalibrationError("CALIBRATION_EXPLICIT_CONSECUTIVE_CYCLE_RECORDS_REQUIRED")
                value = row["global_score"]
                if value is None:
                    undefined[method] += 1
                    counts[method]["undefined"] += 1
                    continue
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise CalibrationError("NONFINITE_CALIBRATION_SCORE_CANNOT_BE_REPLACED")
                samples[method].append(float(value))
                counts[method]["finite"] += 1
        sources.append(dict(seed=task["seed"], task_id=task["task_id"],
                            result=result_path.relative_to(root).as_posix(),
                            scores=score_path.relative_to(root).as_posix(), counts=counts))
    if len(victims) != 1:
        raise CalibrationError("EIGHT_CALIB_RUNS_MUST_SHARE_ONE_FROZEN_VICTIM")
    empty = [method for method, values in samples.items() if not values]
    if empty:
        raise CalibrationError("NO_FINITE_CALIBRATION_SAMPLES: " + ",".join(empty))
    return dict(schema="TMC_CALIBRATION_LOCK_V1", environment=environment, rule=CALIBRATION_RULE,
                seeds=list(CALIBRATION_SEEDS), gate="score > phi", quantile=.5,
                method_thresholds={method: statistics.median(values) for method, values in samples.items()},
                finite_counts={method: len(values) for method, values in samples.items()},
                undefined_counts=undefined, source_attempts=sources, victim_checkpoint=next(iter(victims)),
                integration_or_bridge_scores_read=False, guarantees_budget_exhaustion=False,
                all_wait_is_possible=True, scope="TEST_ONLY_FIXED_CALIBRATION")


def freeze_thresholds(root, environment):
    path = lock_path(root, environment)
    payload = _build(root, environment)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != payload:
            raise CalibrationError("IMMUTABLE_CALIBRATION_LOCK_DIFFERS_FROM_SOURCE_IDENTITIES_OR_SCORES")
        return payload
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return payload


def load_thresholds(root, environment):
    path = lock_path(root, environment)
    if not path.is_file():
        raise CalibrationError("CALIBRATION_NOT_FROZEN_COMPLETE_EIGHT_CALIB_SEEDS_FIRST: " + str(path))
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (payload.get("schema") != "TMC_CALIBRATION_LOCK_V1" or payload.get("environment") != environment
            or payload.get("rule") != CALIBRATION_RULE or tuple(payload.get("seeds", ())) != CALIBRATION_SEEDS
            or payload.get("integration_or_bridge_scores_read") is not False):
        raise CalibrationError("CALIBRATION_LOCK_IDENTITY_MISMATCH")
    thresholds = payload.get("method_thresholds", {})
    if set(thresholds) != set(CALIBRATION_METHODS) or any(not isinstance(v, (float, int)) or isinstance(v, bool) or not math.isfinite(v) for v in thresholds.values()):
        raise CalibrationError("ALL_FINITE_FROZEN_METHOD_THRESHOLDS_REQUIRED")
    return dict(thresholds)
