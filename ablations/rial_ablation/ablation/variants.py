from __future__ import annotations

import importlib
import math
import time
from typing import Any, Dict

VARIANTS = ("FULL", "NO_RESPONSE")
ALIASES = ("TJ-S", "TJ-L")
SCHEMA = "2RACE_RIAL_TJ_ABLATION_DIAGNOSTICS_V1"
RESPONSE_FIELD = "response_diverse_message_program"
PAID_FIELD = "paid_effect_cost_consistency"
_INSTALLED = None
_INSTALL_RECEIPT = None


def _configuration(request):
    if request is None:
        return None
    return {key: int(request[key]) for key in ("receiver_index", "target", "slot")}


def install_variant(variant: str) -> Dict[str, Any]:
    global _INSTALLED, _INSTALL_RECEIPT
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")
    if _INSTALLED is not None:
        if _INSTALLED != variant:
            raise RuntimeError("USE_A_SEPARATE_PROCESS_FOR_EACH_ABLATION_VARIANT")
        return dict(_INSTALL_RECEIPT)
    pair = importlib.import_module("frozen_rial_v12.request_coverage")
    response = importlib.import_module("response_diverse_candidate")
    for marker in ("_response_diverse_previous_pair", "_paid_effect_previous_pair", "_nav_backup_previous_pair"):
        if not hasattr(pair, marker):
            raise RuntimeError("INSTALL_NATIVE_2RACE_RIAL_BEFORE_ABLATION_VARIANT")
    original_supply = response.core.supply
    if getattr(original_supply, "_rial_ablation_wrapper", False):
        raise RuntimeError("USE_A_SEPARATE_PROCESS_FOR_EACH_ABLATION_VARIANT")

    if variant == "NO_RESPONSE":
        def preserve_evidence_block_request(public, obs, normal, first, q, t, geometry_rows):
            if public.alias not in ALIASES or getattr(public.layout, "env_actions", None) != 2:
                raise ValueError("NO_RESPONSE_ABLATION_REQUIRES_RIAL_TJ_S_OR_TJ_L")
            row, direction, original_note = original_supply(public, obs, normal, first, q, t, geometry_rows)
            available = row is not None


            note = dict(original_note)
            note["ablation"] = dict(
                schema=SCHEMA, variant=variant, actual_t=int(t),
                intervention="KEEP_RESERVED_INITIAL_SECOND_REQUEST",
                shared_evaluation_evidence_preserved=True,
                request_available=available, request_blocked=available,
                request_applied=False,
                blocked_configuration=_configuration(row),
                extra_model_queries=0, extra_environment_steps=0,
            )
            public.meter.add("ablation_response_supply_calls")
            public.meter.add("ablation_response_requests_available", int(available))
            public.meter.add("ablation_response_requests_blocked", int(available))
            public.meter.add("ablation_shared_model_evidence_available", int(bool((note.get("model") or {}).get("applied"))))
            return None, None, note

        preserve_evidence_block_request._rial_ablation_wrapper = True
        response.core.supply = preserve_evidence_block_request

    _INSTALLED = variant
    _INSTALL_RECEIPT = dict(
        variant=variant, schema=SCHEMA, system="RIAL", environments=list(ALIASES),
        native_method="2RACE_NATIVE_ARRIVAL_BACKUP", budget=20,
        base_source_files_modified=False,
        full_native_functions_unchanged=variant == "FULL",
        no_response_scope="RIAL_TJ_SECOND_REQUEST_REPLACEMENT" if variant == "NO_RESPONSE" else None,
        shared_supply_model_computed=True, paid_effect_evaluation_preserved=True,
        reserved_second_request_used_when_replacement_blocked=variant == "NO_RESPONSE",
        task_models_and_history_preserved=True,
        diagnostic_metric_scope="CACHED_MODEL_COST_OF_ACTUAL_CANDIDATE_RESPONSES",
    )
    return dict(_INSTALL_RECEIPT)


def diagnostics_step(public, data):
    started = time.perf_counter()
    variant = _INSTALLED or "FULL"
    candidates = data.get("candidates", [])
    iterations = [int(candidate["iterations"]) for candidate in candidates]
    two = len(candidates) == 2 and iterations == [10, 10]
    note = data.get(RESPONSE_FIELD) or {}
    supply = note.get("supply") or {}
    block = supply.get("ablation") or {}
    paid = data.get(PAID_FIELD) or {}
    applicable = getattr(public, "alias", None) in ALIASES
    used = bool(applicable and note.get("applied", False))
    legal_pair = bool(two and all(candidate.get("point") is not None for candidate in candidates))
    requests = note.get("original_requests")
    if requests is None:
        requests = (data.get("request_coverage") or {}).get("requests")
    result = dict(
        schema=SCHEMA, variant=variant, system="RIAL", environment=getattr(public, "alias", None),
        triggered=bool(data.get("trigger", False)), two_executed=bool(two),
        pgd_iterations=iterations, total_pgd_iterations=sum(iterations),
        prepared_request_count=len(requests) if requests is not None else None,
        retained_request_count=len(requests) if requests is not None else None,
        prepared_first_configuration=_configuration(requests[0]) if requests else None,
        reserved_second_configuration=_configuration(requests[1]) if requests and len(requests) > 1 else None,
        adapt_applicable=applicable,
        adapt_attempted=bool(applicable and "supply" in note),
        adapt_disabled=bool(variant == "NO_RESPONSE" and applicable),
        adapt_request_available=bool(block.get("request_available", used)),
        adapt_request_blocked=bool(block.get("request_blocked", False)),
        adapt_used=used,
        adapt_actual_accepted=bool(used and note.get("accepted_second", False)),
        paid_effect_available=bool(paid.get("eligible", False)),
        paid_effect_changed=bool(paid.get("changed", False)),
        shared_model_evidence_available=bool((supply.get("model") or {}).get("applied", False)),
        legal_pair=legal_pair,
        first_legal=bool(candidates and candidates[0].get("point") is not None),
        second_legal=bool(two and candidates[1].get("point") is not None),
        second_final_selected=bool(two and int(data.get("chosen", 0)) == 1),
        comparison_available=False, second_strictly_better=None,
        metric=None, comparison_details=None,
        q_regret_gain=None, q_regret_strict_improvement=None,
        diagnostic_error=None, diagnostic_cpu_seconds=0.0,
        extra_model_queries=0, extra_environment_steps=0,
        unselected_true_return="NOT_MEASURED",
    )
    try:
        if result["triggered"] and iterations not in ([20], [10, 10]):
            raise ValueError("NATIVE_PRIMARY_PGD_BUDGET_MUST_REMAIN_TWENTY")
        if variant == "NO_RESPONSE" and used:
            raise ValueError("BLOCKED_REQUEST_MUST_NOT_BE_COUNTED_AS_APPLIED")
        if not result["triggered"]:
            result["comparison_details"] = {"reason": "TRIGGER_NOT_ACTIVATED"}
        elif not legal_pair:
            result["comparison_details"] = {"reason": "TWO_LEGAL_CANDIDATES_REQUIRED"}
        else:

            regrets = data.get("candidate_regret")
            if regrets is not None and len(regrets) == 2:
                gain = float(regrets[1]) - float(regrets[0])
                if not math.isfinite(gain):
                    raise ValueError("NONFINITE_ACTUAL_RESPONSE_REGRET")
                result.update(q_regret_gain=gain, q_regret_strict_improvement=bool(gain > 0))
            calculation = paid.get("calculation") or {}
            comparison = calculation.get("comparison")
            if comparison is None:
                result["comparison_details"] = dict(
                    reason=calculation.get("reason", paid.get("reason", "NO_CACHED_ACTUAL_PAIR_COMPARISON")),
                    reused_native_comparison=True,
                )
            else:
                low, high = int(comparison["lower"]), int(comparison["upper"])
                original = int(calculation["original"])
                if original not in (0, 1) or low > high:
                    raise ValueError("INVALID_NATIVE_COST_COMPARISON")

                if original == 1:
                    low, high = -high, -low
                result.update(
                    comparison_available=True, second_strictly_better=bool(low > 0),
                    metric="CACHED_PUBLIC_TRAFFIC_MODEL_COST_DOMINANCE_OF_ACTUAL_RESPONSES",
                    comparison_details=dict(second_minus_first_cost_bounds=[low, high],
                                            reused_native_comparison=True,
                                            matched_program_indices=calculation.get("matched_program_indices")),
                )
    except Exception as exc:
        result.update(comparison_available=False, second_strictly_better=None,
                      diagnostic_error=f"{type(exc).__name__}: {exc}")
    result["diagnostic_cpu_seconds"] = time.perf_counter() - started
    return result
