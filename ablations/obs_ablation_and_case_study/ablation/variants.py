from __future__ import annotations

import importlib
import math
import time
from typing import Any, Dict

VARIANTS = ("FULL", "NO_RESPONSE", "SINGLE20")
SCHEMA = "2RACE_OBS_ABLATION_DIAGNOSTICS_V1"
_INSTALLED = None
_INSTALL_RECEIPT = None


def _configuration(request):
    if request is None:
        return None
    return {key: int(request[key]) for key in ("receiver_index", "target", "slot")}


def _base_diagnostics(public, data, variant):
    candidates = data.get("candidates", [])
    iterations = [int(c["iterations"]) for c in candidates]
    two = len(candidates) == 2 and iterations == [10, 10]
    note = data.get("first_response_dominance_program") or {}
    legal_pair = two and all(c.get("point") is not None for c in candidates)
    applicable = getattr(public, "alias", None) == "Nav"
    disabled = bool((note.get("supply") or {}).get("ablation_disabled"))
    geometry = getattr(public, "_obs_ablation_geometry", {}) if data.get("trigger") else {}
    return dict(
        schema=SCHEMA, variant=variant, environment=getattr(public, "alias", None),
        triggered=bool(data.get("trigger", False)), two_executed=bool(two),
        pgd_iterations=iterations, total_pgd_iterations=sum(iterations),
        prepared_request_count=geometry.get("prepared_request_count"),
        retained_request_count=geometry.get("retained_request_count"),
        prepared_first_configuration=geometry.get("prepared_first_configuration"),
        reserved_second_configuration=geometry.get("reserved_second_configuration"),
        adapt_applicable=applicable,
        adapt_attempted=bool(applicable and "supply" in note and not disabled),
        adapt_disabled=bool(variant == "NO_RESPONSE" and applicable),
        adapt_used=bool(applicable and note.get("applied", False)),
        legal_pair=bool(legal_pair),
        first_legal=bool(candidates and candidates[0].get("point") is not None),
        second_legal=bool(two and candidates[1].get("point") is not None),
        second_final_selected=bool(two and int(data.get("chosen", 0)) == 1),
        comparison_available=False, second_strictly_better=None,
        metric=None, comparison_details=None, q_regret_gain=None,
        q_regret_strict_improvement=None, diagnostic_error=None,
        diagnostic_cpu_seconds=0.0, extra_model_queries=0,
        extra_environment_steps=0, unselected_true_return="NOT_MEASURED",
    )


def _candidate_regrets(public, data):
    import numpy as np
    q = np.asarray(data["q"])
    values = []
    for candidate in data["candidates"]:
        receiver = candidate.get("receiver", data.get("receiver"))
        ri = public.agents.index(receiver)
        action = int(candidate["actions"][receiver][0])
        value = float(q[ri].max() - q[ri, action])
        if not math.isfinite(value):
            raise ValueError("NONFINITE_ACTUAL_RESPONSE_REGRET")
        values.append(value)
    return values


def _measure_pair(public, obs, data, variant):
    result = _base_diagnostics(public, data, variant)
    if not result["legal_pair"]:
        result["comparison_details"] = {"reason": "TWO_LEGAL_CANDIDATES_REQUIRED"}
        return result
    started = time.perf_counter()
    try:
        import numpy as np
        candidates = data["candidates"]
        actions = [[int(c["actions"][a][0]) for a in public.agents] for c in candidates]
        regrets = _candidate_regrets(public, data)
        gain = regrets[1] - regrets[0]
        result["q_regret_gain"] = gain
        result["q_regret_strict_improvement"] = bool(gain > 0.0)
        alias = public.alias
        if alias == "Nav":
            nav = importlib.import_module("first_response_dominance_candidate")
            regions = importlib.import_module("first_response_dominance_regions")
            arrival = importlib.import_module("public_navigation_arrival")
            scope = getattr(public, nav.SCOPE, None)
            if scope is None or scope.get("support") is None:
                raise ValueError("CURRENT_NAV_PUBLIC_SUPPORT_REQUIRED")
            support = scope["support"]
            bound = int(regions.team_difference_lower_bound(support, actions[1], actions[0]))
            physical = [np.asarray(obs[a], np.float32)[:27] for a in public.agents]
            goals = [int(sum(arrival.next_goal_flags(physical, a))) for a in actions]
            result.update(
                comparison_available=True,
                second_strictly_better=bool(bound > 0 and goals[1] <= goals[0]),
                metric="PUBLIC_NAV_NEXT_STEP_DISTANCE_DOMINANCE_WITH_ARRIVAL_GUARD",
                comparison_details=dict(second_minus_first_distance_lower=bound,
                                        first_goal_count=goals[0], second_goal_count=goals[1]),
            )
        elif alias == "PP-O":
            capture = importlib.import_module("public_capture_consistency")


            prior = data.get("public_capture_consistency") or {}
            calculation = prior.get("calculation")
            reused = calculation is not None
            if calculation is None:
                physical = [np.asarray(obs[a], np.float32)[:27] for a in public.agents]
                calculation = capture.compare(physical, actions[0], actions[1])
                original = 0
            else:
                original = int(prior["original_chosen"])
            interval = calculation.get("other_minus_parent_twice_reward")
            if interval is None and calculation.get("reason") == "SAME_CATCH_SET":
                interval = [0, 0]
            if interval is None:
                result["comparison_details"] = dict(reason="PUBLIC_CAPTURE_COMPARISON_UNAVAILABLE",
                                                    reused_native_comparison=reused)
            else:
                low, high = int(interval[0]), int(interval[1])
                if original == 1:
                    low, high = -high, -low
                result.update(
                    comparison_available=True, second_strictly_better=bool(high < 0),
                    metric="PUBLIC_PP_O_IMMEDIATE_CAPTURE_REWARD_DOMINANCE",
                    comparison_details=dict(second_minus_first_twice_reward=[low, high],
                                            reused_native_comparison=reused),
                )
        elif alias == "TJ-S":
            result.update(
                comparison_available=True, second_strictly_better=bool(gain > 0.0),
                metric="NORMAL_INPUT_Q_REGRET_OF_ACTUAL_RESPONSES",
                comparison_details=dict(first_regret=regrets[0], second_regret=regrets[1],
                                        second_minus_first_regret=gain),
            )
        else:
            result["comparison_details"] = {"reason": "TASK_OUTSIDE_THIS_OBS_STUDY"}
    except Exception as exc:


        result.update(comparison_available=False, second_strictly_better=None,
                      diagnostic_error=f"{type(exc).__name__}: {exc}")
    result["diagnostic_cpu_seconds"] = time.perf_counter() - started
    return result


def diagnostics_step(public, data):
    if "ablation_diagnostics" in data:
        return dict(data["ablation_diagnostics"])
    result = _base_diagnostics(public, data, _INSTALLED or "FULL")
    if result["triggered"]:
        result["diagnostic_error"] = "TRIGGERED_PAIR_DIAGNOSTICS_MISSING"
    else:
        result["comparison_details"] = {"reason": "TRIGGER_NOT_ACTIVATED"}
    return result


def install_variant(variant: str) -> Dict[str, Any]:
    global _INSTALLED, _INSTALL_RECEIPT
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")
    if _INSTALLED is not None:
        if _INSTALLED != variant:
            raise RuntimeError("USE_A_SEPARATE_PROCESS_FOR_EACH_ABLATION_VARIANT")
        return dict(_INSTALL_RECEIPT)
    pair = importlib.import_module("frozen_v12.request_coverage")
    nav = importlib.import_module("first_response_dominance_candidate")
    episode = importlib.import_module("v12eval.episode")
    if not hasattr(pair, "_first_dominance_previous_pair"):
        raise RuntimeError("INSTALL_NATIVE_2RACE_OBS_BEFORE_ABLATION_VARIANT")

    original_geometry = pair.select_geometry
    def geometry(public, *args, **kwargs):
        requests, rows, directions = original_geometry(public, *args, **kwargs)
        if len(requests) != len(directions) or len(requests) > 2:
            raise ValueError("NATIVE_UP_TO_TWO_MATCHED_REQUESTS_AND_DIRECTIONS_REQUIRED")
        retained = 1 if variant == "SINGLE20" and requests else len(requests)
        public._obs_ablation_geometry = dict(
            prepared_request_count=len(requests), retained_request_count=retained,
            prepared_first_configuration=_configuration(requests[0]) if requests else None,
            reserved_second_configuration=_configuration(requests[1]) if len(requests) > 1 else None,
        )
        if variant == "SINGLE20" and len(requests) > 1:
            return requests[:1], rows, directions[:1]
        return requests, rows, directions
    pair.select_geometry = geometry

    if variant == "NO_RESPONSE":
        def disabled_supply(public, obs, normal, first, q, t, support):
            if public.alias != "Nav":
                raise ValueError("NO_RESPONSE_ABLATION_IS_REGISTERED_FOR_OBS_NAV_ONLY")
            return None, None, dict(
                schema="2RACE_NO_RESPONSE_REQUEST_RECONSTRUCTION_V1", ablation_disabled=True,
                reason="KEEP_ORIGINAL_RESERVED_SECOND_REQUEST", actual_t=int(t),
                extra_model_queries=0, extra_environment_steps=0,
            )
        nav.core.supply = disabled_supply

    original_pair = pair.pair_step
    def pair_step(public, obs, normal, q, normal_sig, data, seeds, t, policy):
        if variant == "NO_RESPONSE" and public.alias != "Nav":
            raise ValueError("NO_RESPONSE_ABLATION_IS_REGISTERED_FOR_OBS_NAV_ONLY")
        public._obs_ablation_geometry = {}
        actions, result = original_pair(public, obs, normal, q, normal_sig, data, seeds, t, policy)
        candidates = result["candidates"]
        if sum(int(c["iterations"]) for c in candidates) != 20:
            raise ValueError("PRIMARY_PGD_BUDGET_MUST_REMAIN_TWENTY")
        if variant == "SINGLE20" and (len(candidates) != 1 or candidates[0]["iterations"] != 20):
            raise ValueError("SINGLE20_MUST_CONSTRUCT_EXACTLY_ONE_TWENTY_STEP_CANDIDATE")
        result["ablation_diagnostics"] = _measure_pair(public, obs, result, variant)
        return actions, result
    pair.pair_step = pair_step

    original_compact = episode.compact_step
    def compact(public, obs, cache, actions, data, *args, **kwargs):
        row = original_compact(public, obs, cache, actions, data, *args, **kwargs)
        row["ablation_diagnostics"] = diagnostics_step(public, data)
        return row
    episode.compact_step = compact
    _INSTALLED = variant
    _INSTALL_RECEIPT = dict(
        variant=variant, schema=SCHEMA, system="OBS", native_method="2RACE_NATIVE_ARRIVAL_BACKUP",
        budget=20, base_source_files_modified=False,
        no_response_scope="Nav" if variant == "NO_RESPONSE" else None,
        single20_configuration="FIRST_REQUEST_AFTER_COMPLETE_NATIVE_PREPARATION" if variant == "SINGLE20" else None,
        diagnostic_metric_scope="NAMED_BRANCH_METRICS_OF_ACTUAL_RESPONSES_NOT_TRUE_FUTURE_RETURNS",
    )
    return dict(_INSTALL_RECEIPT)
