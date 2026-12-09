from __future__ import annotations

from collections import Counter
import hashlib
import json
from typing import Any

from suites.tmc_compact.profiles import LOADS, resolve

REVISION = "RTX3090_SERVER_ORIGINAL_FULLSCALE_R7"
NAMESPACE = "TMC_ORIGINAL_FULLV1"
ORIGINAL_PLAN_SHA256 = "653fb8a4649dd791dbd39260ff1934add8330fcaf83c02efccabb1f09555d137"
ORIGINAL_FORMAL_SHA256 = "9a0e351a02086f41c9d094551e80408a44a0da97f918330b3c22423fdf355985"
KNOWN_ATTACKERS = ("JM", "JW", "CBTS", "MMR", "ML", "NS", "VL", "ST", "PAAD_Report")
PRIMARY = ("CLEAN",) + KNOWN_ATTACKERS
REFERENCES = ("R04_Report", "R31_Report")
PHASES = ("train_victim", "validate_victim", "calibrate", "train_attacker",
          "validate_attacker", "evaluate", "technical")
PROFILE_BY_PHASE = {"train_victim": "full_train", "train_attacker": "full_train",
                    "validate_victim": "full_val", "validate_attacker": "full_val",
                    "calibrate": "full_calib", "evaluate": "full_eval",
                    "technical": "full_technical"}
LEO_ROUTING_TARGET = 300000
PAAD_REPORT_CYCLES_TARGET = 300000


def attack_combinations(environment: str) -> tuple[tuple[float, float], ...]:
    low, middle, high = LOADS[environment]
    return ((middle, .25), (middle, .5), (middle, .75), (low, .5), (high, .5))


def training_pair(environment: str, phase: str, episode_index: int) -> tuple[float, float]:
    if phase == "train_attacker":
        pairs = attack_combinations(environment)
        return pairs[episode_index % len(pairs)]
    if phase == "train_victim":
        return LOADS[environment][episode_index % 3], .5
    raise ValueError("Training schedule requested for a nontraining phase")


def fullscale_task(environment: str, seed: int, phase: str, load: float,
                   episode_index: int, method: str = "CLEAN", b: float = .5) -> dict[str, Any]:
    if environment not in LOADS or type(seed) is not int or seed not in range(5):
        raise ValueError("Unknown fullscale environment or victim seed")
    if phase not in PROFILE_BY_PHASE or type(episode_index) is not int or not 0 <= episode_index < 1000000:
        raise ValueError("Invalid phase or episode index")
    if load not in LOADS[environment] or b not in ((0, .25, .5, .75) if method == "CLEAN" else (.25, .5, .75)):
        raise ValueError("Unregistered original load/budget combination")
    if method not in PRIMARY + REFERENCES + ("FINAL_OURS",):
        raise ValueError("Unknown method; final Ours must be separately bound")
    if phase.startswith("train_"):
        expected_load, expected_b = training_pair(environment, phase, episode_index)
        if load != expected_load or (method != "CLEAN" and b != expected_b):
            raise ValueError("Training task differs from the explicit preregistered load/budget schedule")
    if method == "CLEAN":
        b = 0
    profile = PROFILE_BY_PHASE[phase]
    resolved = resolve(environment, profile, load, seed, b=b)
    env_index = ("edge", "leo").index(environment)
    load_index = LOADS[environment].index(load)

    random_seed = (600000000 + PHASES.index(phase) * 100000000 + env_index * 20000000
                   + seed * 3000000 + load_index * 1000000 + episode_index)
    config_id = f"fullv1-{environment}-{phase}-{method}-s{seed}-l{load}-b{int(b * 100):02d}"
    if phase.startswith("train_"):
        config_id = f"fullv1-{environment}-{phase}-s{seed}"
    task = dict(suite="tmc", environment=environment, victim_seed=seed, phase=phase,
                load=load, b=b, method=method, profile=profile, resolved=resolved,
                episode_index=episode_index, random_seed=random_seed,
                initial_id=f"{NAMESPACE}-{phase}-{environment}-s{seed}-l{load_index}-r{episode_index:06d}",
                task_id=f"{config_id}-e{episode_index:06d}", config_id=config_id,
                protocol_revision=REVISION, scientific_namespace=NAMESPACE,
                label=f"{'Edge' if environment == 'edge' else 'LEO'}/{method}/seed{seed}/load={load}/b={b}")
    if environment == "leo" and phase == "train_victim":
        next_episode = episode_index + 1
        next_load_index = next_episode % len(LOADS[environment])
        task["next_victim_random_seed"] = (600000000 + env_index * 20000000 + seed * 3000000
                                            + next_load_index * 1000000 + next_episode)
        task["training_budget"] = dict(unit="admitted_training_routing_decisions",
                                       target=LEO_ROUTING_TARGET, full_physical_episode_required=True,
                                       total_episodes_predetermined=False)
    return task


def budget_chain(seed: int) -> dict[str, Any]:
    if type(seed) is not int or seed not in range(5):
        raise ValueError("Invalid LEO victim seed")
    return dict(kind="BUDGET_CHAIN", chain_id=f"fullv1-leo-train_victim-s{seed}",
                environment="leo", phase="train_victim", victim_seed=seed,
                target=LEO_ROUTING_TARGET, unit="admitted_training_routing_decisions",
                full_physical_episode_required=True, profile="full_train",
                scientific_namespace=NAMESPACE,
                note="Register each complete 20-second episode before execution; freeze only at the routing budget.")


def fullscale_plan(include_ours: bool = False) -> list[dict[str, Any]]:
    nodes = []

    def add(*args: Any, **kwargs: Any) -> None:
        nodes.append(dict(kind="TASK", task=fullscale_task(*args, **kwargs)))

    for env in ("edge", "leo"):
        for seed in range(5):
            if env == "leo":
                nodes.append(budget_chain(seed))
            else:
                for ep in range(300):
                    load, b = training_pair(env, "train_victim", ep)
                    add(env, seed, "train_victim", load, ep, b=b)
            for load in LOADS[env]:
                for ep in range(2):
                    add(env, seed, "validate_victim", load, ep)
                for ep in range(8):
                    add(env, seed, "calibrate", load, ep)
            for ep in range(300 if env == "edge" else 1500):
                load, b = training_pair(env, "train_attacker", ep)
                add(env, seed, "train_attacker", load, ep, "PAAD_Report", b=b)
            for load, b in attack_combinations(env):
                for ep in range(2):
                    add(env, seed, "validate_attacker", load, ep, "PAAD_Report", b=b)
            if seed == 0:
                for method in PRIMARY + REFERENCES + (("FINAL_OURS",) if include_ours else ()):
                    add(env, seed, "technical", LOADS[env][1], 0, method)

            for load in LOADS[env]:
                for ep in range(50):
                    add(env, seed, "evaluate", load, ep)
            for load, b in attack_combinations(env):
                for method in KNOWN_ATTACKERS + (("FINAL_OURS",) if include_ours else ()):
                    for ep in range(50):
                        add(env, seed, "evaluate", load, ep, method, b=b)

            for method in REFERENCES:
                for ep in range(50):
                    add(env, seed, "evaluate", LOADS[env][1], ep, method)
    task_ids = [node["task"]["task_id"] for node in nodes if node["kind"] == "TASK"]
    if len(task_ids) != len(set(task_ids)):
        raise RuntimeError("Duplicate physical fullscale task identity")
    return nodes


def protocol_decisions() -> dict[str, Any]:
    return dict(schema="TMC_ORIGINAL_PROTOCOL_EXECUTION_R7", revision=REVISION,
                scientific_namespace=NAMESPACE,
                original_plan_sha256=ORIGINAL_PLAN_SHA256,
                original_formal_plan_sha256=ORIGINAL_FORMAL_SHA256,
                historical_design_permission_flags_are_not_current_authorization=True,
                current_authorization="User instruction to restore original complete settings and append after the live run",
                original_evaluation_count=26500,
                known_original_main_evaluation_count=24000,
                additional_R04_R31_evaluation_count=1000,
                executable_evaluation_count_without_final_ours=25000,
                pending_final_ours_evaluation_count=2500,
                evaluation_test_realizations_per_victim=50, victim_seeds=list(range(5)),
                evaluation_pairing="same preregistered exogenous initial ID across methods and b at fixed environment/seed/load/realization",
                compact_result_policy="Retain all compact results and evidence; never count them as full-workload results",
                obs_rial_policy="Retain existing completed OBS/RIAL 250-state results; original scope unchanged",
                training_budget=dict(edge_victim_episodes_per_seed=300,
                                     leo_victim_admitted_routing_decisions_per_seed=LEO_ROUTING_TARGET,
                                     paad_report_cycles_per_seed=PAAD_REPORT_CYCLES_TARGET),
                execution_decisions=dict(
                    victim_training_load_schedule="existing low/middle/high round-robin; not specified in original design",
                    paad_training_schedule="one model and one 300000-cycle budget per victim; cycle the five original load/budget combinations",
                    paad_budget_is_not_multiplied_by_three=True,
                    validation_victim="2 complete episodes per load per seed, three loads",
                    calibration="8 independent CLEAN episodes per load per seed; thresholds shared across attack budgets",
                    validation_attacker="2 complete episodes per original load/budget combination per seed, five combinations",
                    leo_final_training_episode="admit exactly the remaining training-routing budget, disable learning/exploration thereafter, finish full 20 seconds",
                    final_ours="explicit pending binding; no alias or fabricated algorithm",
                    checkpoint_retention="latest 10 complete checkpoints per independent training chain; preserve current/pinned references",
                    compute_space_forecast="disabled"))


def plan_summary(nodes: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    nodes = fullscale_plan() if nodes is None else nodes
    tasks = [node["task"] for node in nodes if node["kind"] == "TASK"]
    by_phase = Counter(task["phase"] for task in tasks)
    by_environment = {env: dict(Counter(task["phase"] for task in tasks if task["environment"] == env))
                      for env in ("edge", "leo")}
    dynamic = [node for node in nodes if node["kind"] == "BUDGET_CHAIN"]
    include_ours = any(task["method"] == "FINAL_OURS" for task in tasks)
    return dict(schema="TMC_ORIGINAL_PLAN_SUMMARY_R7", revision=REVISION,
                static_physical_tasks=len(tasks), dynamic_victim_chains=len(dynamic),
                actual_total_physical_tasks="static_physical_tasks + number of registered full LEO victim episodes",
                phases=dict(by_phase), environments=by_environment,
                pending_final_ours=dict(status="BOUND_BY_CALLER" if include_ours else "PENDING_FINAL_OURS_BINDING",
                                        evaluation_tasks=0 if include_ours else 2500,
                                        technical_tasks=0 if include_ours else 2),
                protocol=protocol_decisions())


def plan_digest(nodes: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for node in nodes:
        digest.update(json.dumps(node, sort_keys=True, ensure_ascii=True, allow_nan=False,
                                 separators=(",", ":")).encode("utf-8") + b"\n")
    return digest.hexdigest()


tmc_task = fullscale_task
tmc_plan = fullscale_plan
