import json

from .service_objective import OBJECTIVE_NAME


def resolve_release(config, *, horizon, training=False, native_diagnostic=False):
    if config is None:
        enabled = float(horizon) == 20. and not training and not native_diagnostic
        return {"config": None, "flight_enabled": enabled,
                "execution_version": "BRIDGE_PHYSICAL_FLIGHT_V2" if enabled else "FROZEN_4S_OR_AUTHOR_DIAGNOSTIC_V1",
                "scope": "historical implicit 20-second non-training bridge rule"}
    value = json.loads(json.dumps(config, allow_nan=False))
    objective = value.get("objective", {})
    if (value.get("mode") not in ("pilot_fix", "compact") or not value.get("revision")
            or value.get("physical_revision") != "PHYSICAL_FLIGHT_V2"
            or value.get("decode_version") != "EXACT_REPORT_DECODE_V3"
            or value.get("device") != "cpu" or value.get("threads") != 1
            or value.get("fraction") not in (((.10, .17, .25, .375, .50, .75)
                if value.get("supplement_campaign") == "2RACE_NETWORK_SUPPLEMENT_R1" else (.25, .5, .75))
                if value.get("mode") == "compact" else (.5,))
            or objective.get("name") != OBJECTIVE_NAME or objective.get("gamma") != 1
            or not str(objective.get("cohort_rule", "")).startswith("[0,horizon-D]")
            or not str(objective.get("normalization", "")).startswith("completed actual cohort N*D")):
        raise ValueError("EXPLICIT_SUPPORTED_PILOT_FIX_RELEASE_CONFIG_REQUIRED")
    if native_diagnostic:
        raise ValueError("CURRENT_RELEASE_IS_4GT_TRAIN_EVAL_NOT_AUTHOR_2GT_DIAGNOSTIC")
    return {"config": value, "flight_enabled": True, "execution_version": "PHYSICAL_FLIGHT_V2",
            "scope": "explicit current release; same physical revision in TRAIN and EVAL at every authorized horizon"}
