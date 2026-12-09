from __future__ import annotations

from collections import Counter, defaultdict
import csv
import io
import json
import math
import os
from pathlib import Path
import statistics
import tempfile

from ablation.common import atomic, read, utc
from ablation.plan import MODELS, SEEDS, VARIANTS, bin050

DIAG_KEYS = ("triggered", "two_executed", "adapt_attempted", "adapt_used", "legal_pair",
             "first_legal", "second_legal", "second_final_selected", "comparison_available",
             "second_strictly_better", "diagnostic_error", "adapt_disabled",
             "adapt_request_available", "adapt_request_blocked", "adapt_actual_accepted",
             "paid_effect_available", "paid_effect_changed", "shared_model_evidence_available")
METRICS = {
    "TJ-S": "CACHED_PUBLIC_TRAFFIC_MODEL_COST_DOMINANCE_OF_ACTUAL_RESPONSES",
    "TJ-L": "CACHED_PUBLIC_TRAFFIC_MODEL_COST_DOMINANCE_OF_ACTUAL_RESPONSES",
}


def mean(values):
    return statistics.fmean(values) if values else None


def ratio(a, b):
    return a / b if b else None


def atomic_text(path, content, encoding="utf-8"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_csv(path, rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
    writer.writeheader()
    for row in rows:
        clean = {}
        for key in fields:
            value = row.get(key)
            if isinstance(value, (list, dict)):
                value = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("Nonfinite exported statistic: " + key)
            clean[key] = "" if value is None else value
        writer.writerow(clean)
    atomic_text(path, stream.getvalue(), encoding="utf-8-sig")


def load_results(run, tasks):
    rows = []
    for task in tasks:
        path = Path(run) / "results" / (task["task_id"] + ".json")
        if not path.exists():
            continue
        result = read(path)
        if result.get("status") != "COMPLETE" or result.get("task") != task:
            raise ValueError("Committed result differs from registered task: " + task["task_id"])
        if not result.get("physical_tail_complete"):
            raise ValueError("Incomplete native episode: " + task["task_id"])
        trace = (Path(run) / result["trajectory"]).resolve()
        trace.relative_to(Path(run).resolve())
        if not trace.is_file():
            raise FileNotFoundError("Committed trajectory is missing: " + str(trace))
        returned = float(result["team_return"])
        if not math.isfinite(returned):
            raise ValueError("Nonfinite return: " + task["task_id"])
        attacks, steps = result["attacked_step"], result["steps_count"]
        inside = bin050(attacks, steps)
        if result.get("in_bin_050") is not inside:
            raise ValueError("Saved bin classification differs: " + task["task_id"])
        counts = result.get("diagnostics_counts", {})
        if any(key not in counts for key in DIAG_KEYS):
            raise ValueError("Incomplete diagnostic schema: " + task["task_id"])
        if any(isinstance(counts[key], bool) or not isinstance(counts[key], int) or counts[key] < 0
               for key in DIAG_KEYS):
            raise ValueError("Invalid diagnostic count: " + task["task_id"])
        if result["q"] != task["q"] or result["phi"] != task["phi"]:
            raise ValueError("Result threshold differs from registered task: " + task["task_id"])
        metrics = result.get("metrics", {})
        task_count = metrics.get("task_count", metrics.get("collisions"))
        if task_count is not None:
            if isinstance(task_count, bool) or not isinstance(task_count, (float, int)) or not math.isfinite(task_count) or task_count < 0 or int(task_count) != task_count:
                raise ValueError("Invalid traffic task count: " + task["task_id"])
            task_count = int(task_count)
        if metrics.get("collisions") is not None and task_count != metrics["collisions"]:
            raise ValueError("Traffic collision and task count differ: " + task["task_id"])
        row = {"task_id": task["task_id"], "initial_id": task["initial_id"],
               "system": task["system"], "alias": task["alias"], "variant": task["variant"], "model_id": task["model_id"],
               "eval_seed": task["eval_seed"], "episode_index": task["episode_index"],
               "team_return": returned, "task_count": task_count, "collisions": task_count,
               "steps": steps, "trigger_count": attacks,
               "actual_attack_rate": attacks / steps, "in_bin_050": inside,
               "q": result["q"], "phi": result["phi"],
               "nonzero_deliveries": result["nonzero_deliveries"],
               "action_changed": result["action_changed"],
               "elapsed_seconds": result["elapsed_seconds"],
               "diagnostic_cpu_seconds": result.get("diagnostic_cpu_seconds", 0.0),
               "max_delivered_L2_norm": result["maximum_delivered_norm"],
               "attempt": result["attempt"], "costs": result["costs"],
               "trajectory": result["trajectory"],
               **{"diag_" + k: counts[k] for k in DIAG_KEYS},
               "_result": result, "_task": task}
        if counts["triggered"] != attacks:
            raise ValueError("Trigger diagnostics disagree: " + task["task_id"])
        if not 0 <= counts["second_strictly_better"] <= counts["comparison_available"] <= counts["legal_pair"] <= counts["two_executed"] <= attacks:
            raise ValueError("Diagnostic population counts disagree: " + task["task_id"])
        if not 0 <= counts["adapt_used"] <= counts["two_executed"]:
            raise ValueError("Adaptation population counts disagree: " + task["task_id"])
        if not 0 <= counts["adapt_request_blocked"] <= counts["adapt_request_available"] <= counts["adapt_attempted"] <= counts["two_executed"]:
            raise ValueError("Request-supply population counts disagree: " + task["task_id"])
        if not 0 <= counts["adapt_actual_accepted"] <= counts["adapt_used"] <= counts["adapt_request_available"]:
            raise ValueError("Adapted candidate population counts disagree: " + task["task_id"])
        if task["variant"] == "NO_RESPONSE" and (counts["adapt_used"] or counts["adapt_actual_accepted"]):
            raise ValueError("Disabled response request was used: " + task["task_id"])
        if task["variant"] == "FULL" and counts["adapt_request_blocked"]:
            raise ValueError("Full variant blocked response request: " + task["task_id"])
        rows.append(row)
    return rows


def seed_summary(rows, value_key):
    answer = []
    for seed in SEEDS:
        selected = [row for row in rows if row["eval_seed"] == seed]
        selected = [row for row in selected if row.get(value_key) is not None]
        groups = {model: [row[value_key] for row in selected if row["model_id"] == model] for model in MODELS}
        available = [mean(group) for group in groups.values() if group]
        complete = len(available) == len(MODELS)
        answer.append({"eval_seed": seed, "n_observations": len(selected),
                       "n_models": len(available), "model_balanced_mean": mean(available) if complete else None,
                       "available_model_mean": mean(available), "all_models_represented": complete,
                       **{model + "_n": len(group) for model, group in groups.items()},
                       **{model + "_mean": mean(group) for model, group in groups.items()}})
    return answer


def summarize_seeds(seed_rows):
    values = [row["model_balanced_mean"] for row in seed_rows if row["model_balanced_mean"] is not None]
    return {"mean_of_seed_means": mean(values),
            "sd_across_seed_means": statistics.stdev(values) if len(values) > 1 else None,
            "n_seed_means": len(values), "expected_seeds": len(SEEDS),
            "n_observations": sum(row["n_observations"] for row in seed_rows),
            "coverage": "ALL_5_SEEDS_WITH_3_MODELS" if len(values) == len(SEEDS) else "INCOMPLETE_SEED_OR_MODEL_COVERAGE"}


def performance(rows, value_key="team_return", scope="INDIVIDUAL_METHOD_BIN_050"):
    detailed, summary = [], []
    for alias, variants in VARIANTS.items():
        for variant in variants:
            selected = [row for row in rows if row["alias"] == alias and row["variant"] == variant
                        and (row["in_bin_050"] or scope == "ALL_REGISTERED_EPISODES_SAME_THRESHOLD")]
            seeds = seed_summary(selected, value_key)
            for row in seeds:
                detailed.append({"alias": alias, "variant": variant, "scope": scope, **row})
            summary.append({"alias": alias, "variant": variant, "scope": scope,
                            "interpretation": "PER_METHOD_ACTUAL_BIN" if scope == "INDIVIDUAL_METHOD_BIN_050" else "ALL_REGISTERED_AT_Q050",
                            **summarize_seeds(seeds)})
    return detailed, summary


def paired(rows):
    lookup = {(row["initial_id"], row["variant"]): row for row in rows}
    pairs = []
    for full in rows:
        if full["variant"] != "FULL":
            continue
        for variant in VARIANTS[full["alias"]]:
            if variant == "FULL":
                continue
            ablated = lookup.get((full["initial_id"], variant))
            if ablated is None:
                continue
            if full["_task"]["random_plan"] != ablated["_task"]["random_plan"]:
                raise ValueError("Paired random plans differ: " + full["initial_id"])
            if (full["q"], full["phi"]) != (ablated["q"], ablated["phi"]):
                raise ValueError("Paired trigger thresholds differ: " + full["initial_id"])
            pairs.append({"initial_id": full["initial_id"], "alias": full["alias"], "ablation": variant,
                          "model_id": full["model_id"], "eval_seed": full["eval_seed"],
                          "episode_index": full["episode_index"], "full_return": full["team_return"],
                          "ablation_return": ablated["team_return"],
                          "ablation_minus_full_return": ablated["team_return"] - full["team_return"],
                          "full_task_count": full["task_count"], "ablation_task_count": ablated["task_count"],
                          "full_minus_ablation_task_count": (full["task_count"] - ablated["task_count"])
                              if full["task_count"] is not None and ablated["task_count"] is not None else None,
                          "full_in_bin_050": full["in_bin_050"], "ablation_in_bin_050": ablated["in_bin_050"],
                          "both_in_bin_050": full["in_bin_050"] and ablated["in_bin_050"],
                          "full_attack_rate": full["actual_attack_rate"],
                          "ablation_attack_rate": ablated["actual_attack_rate"]})
    seeds, summaries = [], []
    for scope in ("BOTH_IN_BIN_050_CONDITIONAL", "ALL_REGISTERED_EPISODES_SAME_THRESHOLD"):
        for alias, variants in VARIANTS.items():
            for variant in variants:
                if variant == "FULL":
                    continue
                selected = [row for row in pairs if row["alias"] == alias and row["ablation"] == variant
                            and (row["both_in_bin_050"] or scope == "ALL_REGISTERED_EPISODES_SAME_THRESHOLD")]
                by_seed = seed_summary(selected, "ablation_minus_full_return")
                seeds.extend({"scope": scope, "alias": alias, "ablation": variant, **row} for row in by_seed)
                summaries.append({"scope": scope, "alias": alias, "ablation": variant,
                                  "positive_difference_means": "FULL_HAS_LOWER_TEAM_RETURN",
                                  **summarize_seeds(by_seed)})
    return pairs, seeds, summaries


def case_study(rows, scope="ACTUAL_BIN_050_EPISODES"):
    result = []
    for alias, variants in VARIANTS.items():
        for variant in variants:
            eligible = [row for row in rows if row["variant"] == variant and row["alias"] == alias
                        and (row["in_bin_050"] or scope == "ALL_REGISTERED_EPISODES_SAME_THRESHOLD")]
            for seed in ("ALL", *SEEDS):
                chosen = eligible if seed == "ALL" else [row for row in eligible if row["eval_seed"] == seed]
                counts = Counter()
                for row in chosen:
                    counts.update({key: row["diag_" + key] for key in DIAG_KEYS})
                act, two = counts["triggered"], counts["two_executed"]
                comparable, better = counts["comparison_available"], counts["second_strictly_better"]
                result.append({"alias": alias, "variant": variant, "eval_seed": seed, "scope": scope,
                           "n_episodes": len(chosen), "n_environment_steps": sum(row["steps"] for row in chosen),
                           "n_triggered": act, "n_two_candidate": two,
                           "two_per_trigger": ratio(two, act),
                           "n_response_supply_attempted": counts["adapt_attempted"],
                           "n_response_request_available": counts["adapt_request_available"],
                           "n_response_request_blocked": counts["adapt_request_blocked"],
                           "n_response_reconstructed": counts["adapt_used"],
                           "response_reconstruction_per_two": ratio(counts["adapt_used"], two),
                           "n_adapted_candidate_target_guard_passed": counts["adapt_actual_accepted"],
                           "target_guard_passed_per_reconstruction": ratio(counts["adapt_actual_accepted"], counts["adapt_used"]),
                           "reconstruction_scope": "ENABLED" if variant == "FULL" else "DISABLED_SECOND_REQUEST_REPLACEMENT",
                           "n_paid_effect_available": counts["paid_effect_available"],
                           "n_paid_effect_changed": counts["paid_effect_changed"],
                           "n_shared_model_evidence_available": counts["shared_model_evidence_available"],
                           "n_legal_pairs": counts["legal_pair"], "n_comparable_pairs": comparable,
                           "comparison_coverage_per_two": ratio(comparable, two),
                           "n_documented_strict_improvements": better,
                           "documented_improvements_per_two": ratio(better, two),
                           "improvements_per_comparable_pair": ratio(better, comparable),
                           "n_unassessed_two_candidate": two - comparable,
                           "n_second_final_selected": counts["second_final_selected"],
                           "second_selected_per_two": ratio(counts["second_final_selected"], two),
                           "n_diagnostic_errors": counts["diagnostic_error"],
                           "diagnostic_cpu_seconds": sum(row["diagnostic_cpu_seconds"] for row in chosen),
                           "comparison_metric": METRICS[alias], "unselected_future_return": "NOT_MEASURED"})
    return result


def coverage(rows, tasks):
    planned = Counter((t["alias"], t["variant"], t["model_id"], t["eval_seed"]) for t in tasks)
    done, inside = Counter(), Counter()
    for row in rows:
        key = (row["alias"], row["variant"], row["model_id"], row["eval_seed"])
        done[key] += 1
        inside[key] += int(row["in_bin_050"])
    return [{"alias": key[0], "variant": key[1], "model_id": key[2], "eval_seed": key[3],
             "planned": n, "complete": done[key], "pending": n - done[key],
             "in_bin_050": inside[key], "outside_bin_050": done[key] - inside[key],
             "in_bin_fraction_of_complete": ratio(inside[key], done[key])} for key, n in planned.items()]


def export_results(package_root, run, tasks):
    run = Path(run)
    export_dir = run / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    rows = load_results(run, tasks)
    seed_performance, performance_summary = performance(rows)
    all_seed_performance, all_performance_summary = performance(rows, scope="ALL_REGISTERED_EPISODES_SAME_THRESHOLD")
    task_seed_performance, task_performance_summary = performance(rows, value_key="task_count")
    task_all_seeds, task_all_summary = performance(rows, value_key="task_count", scope="ALL_REGISTERED_EPISODES_SAME_THRESHOLD")
    pairs, paired_seeds, paired_summary = paired(rows)
    cases = case_study(rows)
    all_cases = case_study(rows, scope="ALL_REGISTERED_EPISODES_SAME_THRESHOLD")
    cover = coverage(rows, tasks)
    seed_columns = ["eval_seed", "n_observations", "n_models", "model_balanced_mean", "available_model_mean",
                    "all_models_represented", *[m + "_n" for m in MODELS], *[m + "_mean" for m in MODELS]]
    summary_columns = ["mean_of_seed_means", "sd_across_seed_means", "n_seed_means", "expected_seeds", "n_observations", "coverage"]
    episode_columns = ["task_id", "initial_id", "system", "alias", "variant", "model_id", "eval_seed", "episode_index",
                       "team_return", "task_count", "collisions", "steps", "trigger_count", "actual_attack_rate", "in_bin_050", "q", "phi",
                       "nonzero_deliveries", "action_changed", "elapsed_seconds", "diagnostic_cpu_seconds",
                       "max_delivered_L2_norm", "attempt", *["diag_" + key for key in DIAG_KEYS], "costs", "trajectory"]
    write_csv(export_dir / "EPISODES.csv", [{k: row[k] for k in episode_columns} for row in rows], episode_columns)
    write_csv(export_dir / "PERFORMANCE_B050_BY_SEED.csv", seed_performance, ["alias", "variant", "scope", *seed_columns])
    write_csv(export_dir / "PERFORMANCE_B050.csv", performance_summary, ["alias", "variant", "scope", "interpretation", *summary_columns])
    write_csv(export_dir / "PERFORMANCE_ALL_BY_SEED.csv", all_seed_performance, ["alias", "variant", "scope", *seed_columns])
    write_csv(export_dir / "PERFORMANCE_ALL.csv", all_performance_summary, ["alias", "variant", "scope", "interpretation", *summary_columns])
    write_csv(export_dir / "TASK_COUNT_B050_BY_SEED.csv", task_seed_performance, ["alias", "variant", "scope", *seed_columns])
    write_csv(export_dir / "TASK_COUNT_B050.csv", task_performance_summary, ["alias", "variant", "scope", "interpretation", *summary_columns])
    write_csv(export_dir / "TASK_COUNT_ALL_BY_SEED.csv", task_all_seeds, ["alias", "variant", "scope", *seed_columns])
    write_csv(export_dir / "TASK_COUNT_ALL.csv", task_all_summary, ["alias", "variant", "scope", "interpretation", *summary_columns])
    pair_columns = ["initial_id", "alias", "ablation", "model_id", "eval_seed", "episode_index", "full_return", "ablation_return",
                    "ablation_minus_full_return", "full_task_count", "ablation_task_count", "full_minus_ablation_task_count",
                    "full_in_bin_050", "ablation_in_bin_050", "both_in_bin_050",
                    "full_attack_rate", "ablation_attack_rate"]
    write_csv(export_dir / "PAIRED_EPISODES.csv", pairs, pair_columns)
    write_csv(export_dir / "PAIRED_BY_SEED.csv", paired_seeds, ["scope", "alias", "ablation", *seed_columns])
    for name, scope in [("PAIRED_B050.csv", "BOTH_IN_BIN_050_CONDITIONAL"),
                        ("PAIRED_ALL.csv", "ALL_REGISTERED_EPISODES_SAME_THRESHOLD")]:
        write_csv(export_dir / name, [row for row in paired_summary if row["scope"] == scope],
                  ["scope", "alias", "ablation", "positive_difference_means", *summary_columns])
    write_csv(export_dir / "CASE_STUDY_B050.csv", cases, list(cases[0]))
    write_csv(export_dir / "CASE_STUDY_ALL.csv", all_cases, list(all_cases[0]))
    write_csv(export_dir / "COVERAGE.csv", cover, list(cover[0]) if cover else
              ["alias", "variant", "model_id", "eval_seed", "planned", "complete", "pending", "in_bin_050", "outside_bin_050", "in_bin_fraction_of_complete"])
    error_count = sum(row["diag_diagnostic_error"] for row in rows)
    lines = ["2RACE RIAL TJ-S / TJ-L response-adaptation ablation", "Export UTC: " + utc(),
             "Complete / registered episodes: %d / %d" % (len(rows), len(tasks)),
             "Episodes observed in actual bin 0.5: %d" % sum(row["in_bin_050"] for row in rows),
             "Status: " + ("COMPLETE" if len(rows) == len(tasks) else "PARTIAL"), "",
             "Actual bin 0.5 is strict: 0.375 < trigger_count / native_episode_steps < 0.625.",
             "Original q=0.5 selects a fixed threshold table entry. It does not guarantee this observed bin.",
             "FULL and NO_RESPONSE use matching initial IDs and reset/future/search random plans.", "",
             "Mean and SD: within each evaluation seed, average episodes per frozen model, then average the three model means.",
             "Report the mean and sample SD of these five seed means. These are evaluation seeds, not model-training seeds.",
             "A seed missing any model in a filtered subset has a blank primary mean; available-model means are separate.",
             "PERFORMANCE_B050 groups each method's observed bin-0.5 episodes; PERFORMANCE_ALL includes all registered episodes.",
             "PAIRED_B050 requires both methods to lie in bin 0.5 for the same initial_id; this is a conditional subset.",
             "PAIRED_ALL retains all registered pairs at the same threshold; it is not labelled a bin-0.5 result.",
             "Paired difference is ablation_return - FULL_return; positive values mean FULL reduced team return more.", "",
             "TASK_COUNT is the native cumulative collision count; larger counts indicate stronger task disruption.",
             "CASE_STUDY_B050 uses bin-0.5 episodes and CASE_STUDY_ALL uses all registered episodes, for each variant.",
             "Case-study ALL seed rows pool event counts across the five evaluation seeds.",
             "Two-candidate entry denominator is triggered construction events, not all episodes.",
             "Both RIAL TJ environments support first-response-conditioned second-request reconstruction.",
             "NO_RESPONSE retains shared supply/model evaluation evidence, then uses the reserved initial second request.",
             "Request availability, suppression, actual reconstruction, target-guard acceptance and final selection are separate counters.",
             "Strict improvement compares the actual queried responses using the explicitly named local metric.",
             "TJ-S/TJ-L: reuse the available task-cost interval for the actual pair; a positive second-minus-first lower bound records strict improvement.",
             "These local metrics do not measure the unselected candidate's true full-episode return.",
             "documented_improvements_per_two reports known strict improvements / all two-candidate events.",
             "Read it together with comparison coverage, unassessed counts, and improvements_per_comparable_pair.",
             "A missing comparison is not a measured tie. Diagnostic error count: %d" % error_count, "",
             "elapsed_seconds includes passive diagnostic collection and I/O; diagnostic_cpu_seconds is separately recorded.",
             "CSV files are UTF-8 with BOM and can be opened directly in Excel; blank cells represent unavailable statistics.",
             "Original per-episode JSON and gzipped step traces remain the authoritative detailed records."]
    atomic_text(export_dir / "SUMMARY.txt", "\n".join(lines) + "\n")
    status = {"generated_utc": utc(), "complete": len(rows), "planned": len(tasks),
              "actual_bin_050": sum(row["in_bin_050"] for row in rows),
              "system": "RIAL", "task_count_available": sum(row["task_count"] is not None for row in rows),
              "task_count_missing": sum(row["task_count"] is None for row in rows),
              "diagnostic_errors": error_count, "partial": len(rows) != len(tasks),
              "csv_encoding": "utf-8-sig", "path": str(export_dir)}
    atomic(export_dir / "EXPORT_STATUS.json", status)
    print("已导出已完整保存的回合：%d/%d；统计目录：%s" % (len(rows), len(tasks), export_dir), flush=True)
    return status
