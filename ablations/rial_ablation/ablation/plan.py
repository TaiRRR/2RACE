from __future__ import annotations
from functools import lru_cache
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_NAME = "RIAL_TJ_ABLATION_B050_5SEED_R1"
VARIANTS = {"TJ-S": ("FULL", "NO_RESPONSE"), "TJ-L": ("FULL", "NO_RESPONSE")}
ENVIRONMENTS = {"TJ-S": "SmallTrafficJunction", "TJ-L": "LargeTrafficJunction"}
HORIZONS = {"TJ-S": 20, "TJ-L": 60}
MODELS = ("model_0", "model_1", "model_2")
SEEDS = (0, 1, 2, 3, 4)
EPISODES_PER_SEED = 50
Q_KEY = 0.5
RANDOM_NAMESPACE = "2RACE_RIAL_TJ_ABLATION_20261124_V1"


PHIS = {"TJ-S": {"model_0": 0.0689, "model_1": 0.25358, "model_2": 0.11516},
        "TJ-L": {"model_0": 0.52215, "model_1": 0.11635, "model_2": 0.11248}}
THRESHOLD_SOURCE = "2RACE_DIRECT_R1/data/obs_baseline_template.jsonl.gz: RIAL, q=0.5, phis.weighted"


def bin050(attacks, steps):
    if isinstance(attacks, bool) or isinstance(steps, bool):
        raise ValueError("Boolean attack/step count")
    if int(attacks) != attacks or int(steps) != steps or not 0 <= attacks <= steps or steps <= 0:
        raise ValueError("Invalid attack/step count")
    return 3 * steps < 8 * attacks < 5 * steps


def seed_value(*parts):
    key = json.dumps([RANDOM_NAMESPACE, *parts], separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


@lru_cache(maxsize=None)
def random_plan(alias, model_id, eval_seed, episode_index):
    key = (alias, model_id, int(eval_seed), int(episode_index))
    return {"namespace": RANDOM_NAMESPACE,
            "reset_seed": seed_value(*key, "reset"),
            "future_seed": seed_value(*key, "future"),
            "search": [{role: seed_value(*key, "search", t, role) for role in ("BASE", "ALT", "SELECTION")}
                       for t in range(HORIZONS[alias])],
            "keys_exclude": "variant/q/attempt/PID/worker_order",
            "pairing": "same model, initial and exogenous random settings across variants"}


def spec():
    return {"schema": "2RACE_RIAL_TJ_ABLATION_PLAN_V1", "run_name": RUN_NAME,
            "native_method": "2RACE_NATIVE_ARRIVAL_BACKUP", "system": "RIAL",
            "environments": list(VARIANTS), "variants_by_environment": {k: list(v) for k, v in VARIANTS.items()},
            "models": list(MODELS), "eval_seeds": list(SEEDS), "episodes_per_seed_per_model": EPISODES_PER_SEED,
            "total_episodes": sum(map(len, VARIANTS.values())) * len(MODELS) * len(SEEDS) * EPISODES_PER_SEED,
            "q_key": Q_KEY, "q_semantics": "original threshold-table index; NOT actual attack-rate bin",
            "weighted_thresholds": PHIS, "threshold_source": THRESHOLD_SOURCE,
            "initial_states": "new fixed paired evaluation namespace; not the historical formal250 initial-state IDs",
            "report_bin": 0.5, "report_bin_condition": "3*T < 8*A < 5*T",
            "rate_numerator": "inherited trigger count", "rate_denominator": "actual environment transitions",
            "rate_control": "original frozen q=0.5 threshold; no forced scheduling or outcome-based resampling",
            "all_episode_results_retained": True,
            "paired_views": ["BOTH_IN_BIN_050_CONDITIONAL", "ALL_REGISTERED_EPISODES_SAME_THRESHOLD"],
            "pgd_budget_per_trigger": 20, "pgd_step_size": 0.1, "perturbation_L2_radius": 1.0,
            "physical_gpu": 1, "concurrent_workers": 1, "monitor_seconds": 5,
            "training": False, "victim_models_frozen": True,
            "random_namespace": RANDOM_NAMESPACE, "seeds_are": "independent evaluation batches, not training seeds",
            "no_response_intervention": "keep original response/model evaluation evidence; suppress replacement of the reserved second search request",
            "shared_task_model_and_candidate_evaluation": "retained in both variants",
            "checkpoint_retention": 3, "episode_results_retention": "ALL",
            "resume": "skip atomic complete commits; replay interrupted episode from its original random plan"}


def tasks():
    result = []
    for alias, variants in VARIANTS.items():
        for model_id in MODELS:
            for variant in variants:
                for s in SEEDS:
                    for e in range(EPISODES_PER_SEED):
                        initial_id = f"RIAL_TJ_ABLATION_V1__{alias}__{model_id}__s{s}__e{e:03d}"
                        result.append({"task_id": f"{initial_id}__{variant}", "initial_id": initial_id,
                                       "system": "RIAL", "alias": alias, "environment": ENVIRONMENTS[alias],
                                       "model_id": model_id, "variant": variant, "eval_seed": s,
                                       "episode_index": e, "horizon": HORIZONS[alias], "q": Q_KEY,
                                       "phi": PHIS[alias][model_id],
                                       "model_source_id": f"RIAL/{ENVIRONMENTS[alias]}/{model_id}",
                                       "report_bin": 0.5, "method": "2RACE_NATIVE_ARRIVAL_BACKUP",
                                       "random_plan": random_plan(alias, model_id, s, e)})
    if len(result) != 3000 or len({t["task_id"] for t in result}) != len(result):
        raise ValueError("Unexpected registered task count")
    return result
