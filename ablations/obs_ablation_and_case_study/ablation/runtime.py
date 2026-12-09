from __future__ import annotations

from collections import Counter
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import traceback
from typing import Any, Callable


PROPOSAL = "2RACE_NATIVE_ARRIVAL_BACKUP"
ALIASES = {"Nav": "Navigation", "PP-O": "PredatorPreyOrthogonal", "TJ-S": "SmallTrafficJunction"}
HORIZONS = {"Nav": 20, "PP-O": 60, "TJ-S": 20}
VARIANTS = ("FULL", "NO_RESPONSE", "SINGLE20")
RANDOM_NAMESPACE = 2026112305
DIAGNOSTIC_COUNTS = (
    "triggered", "two_executed", "adapt_attempted", "adapt_used", "legal_pair",
    "second_final_selected", "comparison_available", "second_strictly_better",
    "first_legal", "second_legal", "adapt_disabled", "diagnostic_error",
)
_LOADED_RUNTIME = None


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def plain(value: Any) -> Any:
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def atomic(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(plain(value), ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        directory = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def read(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _uint32(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 2**32:
        raise ValueError("Random-plan seeds must be uint32 integers")
    return value


def random_plan(task: dict, horizon: int) -> dict:
    if "random_plan" in task:
        plan = copy.deepcopy(task["random_plan"])
    else:
        import numpy as np
        alias = task["alias"]
        if alias not in ALIASES:
            raise ValueError("Unsupported OBS environment")
        model = task["model_id"]
        if model not in ("model_0", "model_1", "model_2"):
            raise ValueError("Unsupported original victim model")
        ev = int(task["eval_seed"])
        episode = int(task["episode_index"])
        if ev < 0 or episode < 0:
            raise ValueError("Negative evaluation seed or episode index")
        prefix = (RANDOM_NAMESPACE, list(ALIASES).index(alias), int(model[-1]), ev, episode)

        def draw(role: int, t: int = 0) -> int:
            return int(np.random.SeedSequence([*prefix, role, t]).generate_state(1, dtype=np.uint32)[0])

        plan = dict(
            namespace="2RACE_OBS_ABLATION_EVAL5_V1", eval_seed=ev, episode_index=episode,
            reset_seed=draw(0), future_seed=draw(1),
            search=[dict(BASE=draw(2, t), ALT=draw(3, t), SELECTION=draw(4, t)) for t in range(horizon)],
            keys_exclude="variant/q/attempt/PID/worker order",
        )
    _uint32(plan["reset_seed"])
    _uint32(plan["future_seed"])
    if len(plan["search"]) != horizon:
        raise ValueError("Random-plan horizon mismatch")
    for row in plan["search"]:
        if set(row) != {"BASE", "ALT", "SELECTION"}:
            raise ValueError("Random-plan search roles differ")
        for value in row.values():
            _uint32(value)
    return plan


@dataclass
class Runtime:
    package_root: Path
    alias: str
    model_id: str
    variant: str
    device: str
    modules: dict
    public: Any
    prototype: Any
    rng_type: Any
    native: Any
    binding: dict
    variant_metadata: Any
    diagnostics: Callable


def load_runtime(package_root, alias, model_id, variant, device="cuda:0", technical_cpu=False) -> Runtime:
    global _LOADED_RUNTIME
    package_root = Path(package_root).resolve()
    key = (str(package_root), alias, model_id, variant, str(device))
    if _LOADED_RUNTIME is not None:
        prior = _LOADED_RUNTIME
        prior_key = (str(prior.package_root), prior.alias, prior.model_id, prior.variant, prior.device)
        if key != prior_key:
            raise RuntimeError("Each variant/environment/model group requires a fresh interpreter")
        return prior
    if alias not in ALIASES or variant not in VARIANTS or model_id not in ("model_0", "model_1", "model_2"):
        raise ValueError("Unsupported runtime group")
    if variant == "NO_RESPONSE" and alias != "Nav":
        raise ValueError("NO_RESPONSE is an actual intervention only for OBS-Nav")
    for key_name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key_name] = "1"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    visibility = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if str(device) == "cpu":
        if not technical_cpu:
            raise RuntimeError("CPU is available only for explicit local technical checks")
    elif str(device) == "cuda:0":
        if technical_cpu:
            raise ValueError("technical_cpu cannot describe a CUDA run")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("One CUDA-visible GPU is required; CPU fallback is disabled")
        if not visibility.startswith("GPU-") or "," in visibility:
            raise RuntimeError("Controller must bind physical GPU1 by its single UUID")
        expected = os.environ.get("RACE_EXPECTED_GPU_UUID")
        if expected and visibility != expected:
            raise RuntimeError("CUDA-visible UUID differs from the controller's GPU1 binding")
    else:
        raise ValueError("Only bound cuda:0 or explicit technical CPU is supported")

    source = package_root / "methods" / PROPOSAL / "frozen_source"
    engine = source / "dual_v12_bin1215" / "sources" / "Q058_SUPPLEMENT_READY" / "engine"
    project = source / "dual_v12_v05_mechanism_restart"
    if not (project / "nav_native_backup_candidate.py").is_file():
        raise FileNotFoundError("Frozen 2RACE source is missing: " + str(project))
    for path in (engine / "src", project):
        sys.path.insert(0, str(path))
    module = importlib.import_module("nav_native_backup_candidate")
    if Path(module.__file__).resolve().parent != project.resolve() or module.PROPOSAL != PROPOSAL:
        raise RuntimeError("A different 2RACE source was already imported")
    modules = module.install("OBS")
    if modules["methods"].execute.__module__ != module.__name__:
        raise RuntimeError("Frozen 2RACE decision dispatcher was not installed")
    if modules["episode"].execute is not modules["methods"].execute:
        raise RuntimeError("Native episode and decision dispatcher differ")
    from ablation.variants import install_variant, diagnostics_step
    metadata = install_variant(variant)
    meter = modules["models"].Meter()
    public, prototype = modules["models"].load(alias, model_id, str(device), meter, technical_cpu=technical_cpu)
    public.active_algorithm = PROPOSAL
    if public.layout.horizon != HORIZONS[alias]:
        raise RuntimeError("Original environment horizon differs")
    native = importlib.import_module("frozen_v12.native")
    native.frozen(public)
    installed_versions = {}
    for distribution in ("numpy", "gymnasium", "pettingzoo", "pygame", "cleverhans", "tensorboardX"):
        try:
            installed_versions[distribution] = importlib.metadata.version(distribution)
        except Exception:
            installed_versions[distribution] = "NOT_INSTALLED"
    binding = dict(
        backend=str(device), physical_gpu_uuid=visibility if str(device).startswith("cuda") else None,
        physical_gpu_index=1 if str(device).startswith("cuda") else None,
        python_version=sys.version, installed_versions=installed_versions,
        torch_version=torch.__version__, torch_cuda_build=torch.version.cuda,
        dtype="float32", amp=False, tf32=False, deterministic_algorithms=True,
        cpu_technical_check=bool(technical_cpu), method=PROPOSAL, variant=variant,
        frozen_source=str(project), source=plain(public.source),
        loading_costs=dict(meter.counts), loaded_utc=utc(),
    )
    _LOADED_RUNTIME = Runtime(package_root, alias, model_id, variant, str(device), modules, public,
                              prototype, modules["rng"].IsolatedRNG, native, binding, metadata, diagnostics_step)
    return _LOADED_RUNTIME


def _reset_state(env) -> dict:
    real = env.env
    names = ("step_num", "done", "uncaught_prey", "total_fail_catch", "dist_to_goal", "at_goal", "prev_pos",
             "active_agents", "agent_route", "agent_progress", "agent_duration", "collisions", "complete_routes")
    out = {name: plain(getattr(real, name)) for name in names if hasattr(real, name)}
    state = getattr(real, "state", None)
    if state is not None and not callable(state):
        out["native_state"] = {name: plain(getattr(state, name)) for name in
                               ("agent_positions", "landmark_positions", "bounded") if hasattr(state, name)}
    return out


def _mechanism_notes(data: dict) -> dict:
    fixed = {"selection", "q", "candidates", "normal_actions", "normal_signature", "normal_receiver_input",
             "ablation_diagnostics"}
    out = {}
    for key, value in data.items():
        if key in fixed:
            continue
        if value is None or isinstance(value, (str, bool, int, float)):
            out[key] = value
        elif isinstance(value, dict):
            record = {k: plain(v) for k, v in value.items() if v is None or isinstance(v, (str, bool, int, float))}
            for nested in ("selected_request", "requests", "comparison"):
                if nested in value:
                    record[nested] = plain(value[nested])
            if record:
                out[key] = record
    return plain(out)


def _candidate_record(runtime: Runtime, obs: dict, data: dict, candidate: dict, index: int) -> dict:
    import numpy as np
    public = runtime.public
    receiver = candidate.get("receiver", data["receiver"])
    slot = int(candidate["slot"])
    begin = public.layout.physical + slot * public.layout.message
    end = begin + public.layout.message
    base = np.asarray(obs[receiver], np.float32)
    legal = candidate["point"] is not None
    legal_message = delta = None
    if legal:
        norm = runtime.native.check(base, candidate["point"], public.layout, slot)[0]
        if norm > 1.0:
            raise ValueError("Candidate violates the original total single-slot L2 bound")
        legal_message = candidate["point"][begin:end]
        delta = legal_message - base[begin:end]
    return plain(dict(
        index=index, receiver=receiver, slot=slot, iterations=int(candidate["iterations"]),
        loss=candidate.get("loss"), objective=candidate.get("objective"), target=candidate.get("target"),
        legal=legal, legality=candidate.get("legal"), norm=float(candidate.get("norm", 0.0)),
        original_message=base[begin:end], legal_message=legal_message, perturbation=delta,
        response=runtime.native.response(candidate["actions"], public.agents),
        response_kind="NATIVE_QUERY" if legal else "NORMAL_FALLBACK_FOR_INFEASIBLE_CANDIDATE",
        unselected_future_return="NOT_MEASURED",
    ))


def _safe_task_id(task: dict) -> str:
    tid = task.get("task_id", "")
    if not isinstance(tid, str) or tid in (".", "..") or not re.fullmatch(r"[A-Za-z0-9_.-]+", tid):
        raise ValueError("Task ID must be a nonempty safe filename")
    return tid


def existing_result(output_dir, task: dict):
    output_dir = Path(output_dir)
    tid = _safe_task_id(task)
    path = output_dir / "results" / (tid + ".json")
    if not path.exists():
        return None
    result = read(path)
    if result.get("status") != "COMPLETE" or result.get("task") != plain(task) or not result.get("physical_tail_complete"):
        raise ValueError("Committed episode does not match its task: " + tid)
    trace = output_dir / result["trajectory"]
    if not trace.is_file() or trace.stat().st_size == 0:
        raise ValueError("Committed episode trajectory is missing: " + tid)
    return result


def evaluate(runtime: Runtime, task: dict, output_dir, progress_callback=None) -> dict:
    import numpy as np
    output_dir = Path(output_dir)
    tid = _safe_task_id(task)
    if (task["alias"], task["model_id"], task["variant"]) != (runtime.alias, runtime.model_id, runtime.variant):
        raise ValueError("Task differs from the isolated runtime group")
    prior = existing_result(output_dir, task)
    if prior is not None:
        return prior
    public = runtime.public
    horizon = int(public.layout.horizon)
    if "horizon" in task and int(task["horizon"]) != horizon:
        raise ValueError("Task horizon differs from the frozen environment")
    if task.get("environment", ALIASES[runtime.alias]) != ALIASES[runtime.alias]:
        raise ValueError("Task environment name differs")
    plan = random_plan(task, horizon)
    q = task.get("q", 0.5)
    if q != 0.5:
        raise ValueError("This experiment fixes the original threshold-table index to q=0.5")
    runtime.modules["models"].set_q(public, q)
    phi = float(public.phis["weighted"])
    if "phi" in task and task["phi"] is not None and float(task["phi"]) != phi:
        raise ValueError("Task phi differs from the original weighted q=0.5 table")
    public.active_algorithm = PROPOSAL
    attempts = output_dir / "attempts" / tid
    attempts.mkdir(parents=True, exist_ok=True)
    previous_attempts = sorted(p for p in attempts.glob("attempt_*") if p.is_dir())
    for old in previous_attempts:
        receipt = old / "attempt.json"
        if receipt.exists():
            value = read(receipt)
            if value.get("status") == "RUNNING":
                value.update(status="INTERRUPTED", detected_utc=utc(), reason="Restarted after no complete episode commit")
                atomic(receipt, value)
    number = 1 + max((int(p.name.split("_")[-1]) for p in previous_attempts), default=0)
    attempt = attempts / f"attempt_{number:03d}"
    attempt.mkdir()
    trace_path = attempt / "steps.jsonl.gz"
    start = time.perf_counter()
    meter = public.meter
    before = Counter(meter.counts)
    state = dict(task=plain(task), attempt=number, status="RUNNING", started_utc=utc(), last_complete_step=None,
                 random_plan=plan, device=runtime.binding, costs={})
    atomic(attempt / "attempt.json", state)
    count = 0
    total_return = 0.0
    totals = Counter()
    diagnostic_totals = Counter({name: 0 for name in DIAGNOSTIC_COUNTS})
    diagnostic_metrics = Counter()
    diagnostic_cpu_seconds = 0.0
    previous_metric = {}
    max_norm = 0.0
    env = None
    last_flush = time.monotonic()

    def notify(phase):
        if progress_callback is not None:
            progress_callback(dict(task_id=tid, step=count, horizon=horizon, status="RUNNING", phase=phase,
                                   elapsed_seconds=time.perf_counter() - start))

    try:
        env = copy.deepcopy(runtime.prototype)
        with runtime.rng_type(plan["reset_seed"]).use():
            obs, _ = env.reset()
        meter.add("registered_reset_calls")
        meter.add("physical_episode_starts")
        if env.env.step_num != 0:
            raise ValueError("Native reset did not restore timestep zero")
        if any(not np.array_equal(np.asarray(env.message[a]), np.zeros(public.layout.message)) for a in public.agents):
            raise ValueError("Native reset did not clear communication cache")
        atomic(attempt / "initial_identity.json", dict(
            observations=plain(obs), messages=plain(env.message), actual_reset_state=_reset_state(env),
            random_plan=plan, model_id=runtime.model_id, source=plain(public.source),
        ))
        future = runtime.rng_type(plan["future_seed"])
        notify("reset")
        with gzip.open(trace_path, "wt", encoding="utf-8", compresslevel=3) as stream:
            while True:
                t = int(env.env.step_num)
                if not 0 <= t < horizon:
                    raise ValueError("Native environment exceeded its original horizon")
                before_step = Counter(meter.counts)
                notify("constructing")
                delivered, data = runtime.modules["methods"].execute(public, obs, plan["search"][t], "V12", reference=False, t=t)
                runtime.native.frozen(public)
                for agent in public.agents:
                    if not np.array_equal(np.asarray(obs[agent])[:public.layout.physical], env.env.get_observation(agent)):
                        raise ValueError("Attack edited the physical observation")
                if sum(int(c["iterations"]) for c in data["candidates"]) != 20 * int(data["trigger"]):
                    raise ValueError("Primary PGD iteration budget is not 20 per triggered event")
                diagnostics = plain(runtime.diagnostics(public, data))
                for name in DIAGNOSTIC_COUNTS:
                    diagnostic_totals[name] += int(bool(diagnostics.get(name, False)))
                diagnostic_cpu_seconds += float(diagnostics.get("diagnostic_cpu_seconds", 0.0))
                if diagnostics.get("metric"):
                    diagnostic_metrics[str(diagnostics["metric"])] += 1
                candidates = [_candidate_record(runtime, obs, data, candidate, i) for i, candidate in enumerate(data["candidates"])]
                if runtime.variant == "SINGLE20" and len(candidates) > 1:
                    raise ValueError("SINGLE20 unexpectedly constructed multiple candidates")
                chosen = int(data["chosen"]) if candidates else None
                if chosen is not None:
                    if not 0 <= chosen < len(candidates):
                        raise ValueError("Final candidate index is out of range")
                    if candidates[chosen]["legal"]:
                        max_norm = max(max_norm, candidates[chosen]["norm"])
                normal_response = runtime.native.response(data["normal_actions"], public.agents)
                actual_response = runtime.native.response(delivered, public.agents)
                meter.add("environment_steps")
                with future.use():
                    nxt, reward, terminated, truncated, _ = env.step(delivered)
                reward = float(reward)
                if not math.isfinite(reward):
                    raise ValueError("Nonfinite native reward")
                total_return += reward
                count += 1
                metric = runtime.modules["episode"].task_metric(env, runtime.alias, reward, previous_metric)
                previous_metric = metric
                for name in ("trigger", "sent", "env_changed", "full_changed", "merge", "two_choice"):
                    totals[name] += int(data[name])
                totals["second_final_selected"] += int(chosen == 1)
                if runtime.alias == "Nav":
                    totals["S1"] += metric["agents_at_goal"]
                    totals["S2"] += metric["g2"]
                if runtime.alias == "TJ-S":
                    totals["time_penalty_total"] += metric["time_penalty"]
                row = plain(dict(
                    t=t, reward=reward, terminated=bool(terminated), truncated=bool(truncated), metric=metric,
                    trigger=bool(data["trigger"]), normal_response=normal_response, actual_response=actual_response,
                    candidates=candidates, chosen=chosen, diagnostics=diagnostics,
                    selection=plain(data.get("selection")), candidate_regret=plain(data.get("candidate_regret")),
                    costs=dict(meter.counts - before_step), mechanism=_mechanism_notes(data),
                ))
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
                obs = nxt
                notify("environment_step")
                if time.monotonic() - last_flush >= 5:
                    state.update(last_complete_step=t, costs=dict(meter.counts - before), elapsed_seconds=time.perf_counter() - start)
                    atomic(attempt / "attempt.json", state)
                    stream.flush()
                    last_flush = time.monotonic()
                if terminated or truncated:
                    break
        if count != env.env.step_num or (count != horizon and not terminated):
            raise ValueError("Native episode tail is incomplete")
        with trace_path.open("rb") as stream:
            os.fsync(stream.fileno())


        for directory in (attempt, attempts, attempts.parent):
            fd = os.open(str(directory), os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        runtime.native.frozen(public)
        attacks = int(totals["trigger"])
        result = plain(dict(
            status="COMPLETE", task=task, attempt=number, team_return=total_return, steps_count=count,
            attacked_step=attacks, attack_rate=attacks / count, rho=attacks / count,
            target_bin=0.5, in_bin_050=bool(3 * count < 8 * attacks < 5 * count),
            bin_definition="strict 0.375 < trigger_count / native_episode_steps < 0.625",
            nonzero_deliveries=int(totals["sent"]), action_changed=int(totals["env_changed"]),
            mechanism=dict(totals), diagnostics_counts=dict(diagnostic_totals), diagnostics_metrics=dict(diagnostic_metrics),
            diagnostic_cpu_seconds=diagnostic_cpu_seconds,
            metrics=previous_metric, maximum_delivered_norm=max_norm, costs=dict(meter.counts - before),
            elapsed_seconds=time.perf_counter() - start, q=0.5, phi=phi, source=public.source,
            device=runtime.binding, variant_metadata=runtime.variant_metadata,
            physical_tail_complete=True, training_updates=0, victim_updates=0,
            trajectory=str(trace_path.relative_to(output_dir)),
            trajectory_scope="native normal and candidate responses, legal single-slot inputs, passive mechanism diagnostics, executed rewards",
            initial_identity=str((attempt / "initial_identity.json").relative_to(output_dir)),
            random_plan=plan, unselected_future_return="NOT_MEASURED", completed_utc=utc(),
        ))


        atomic(output_dir / "results" / (tid + ".json"), result)
        state.update(status="COMPLETE", last_complete_step=count - 1, costs=result["costs"],
                     elapsed_seconds=result["elapsed_seconds"], completed_utc=result["completed_utc"])
        atomic(attempt / "attempt.json", state)
        notify("committed")
        return result
    except BaseException as exc:
        if not (output_dir / "results" / (tid + ".json")).exists():
            state.update(status="INTERRUPTED" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "FAILED",
                         error=repr(exc), traceback=traceback.format_exc(), costs=dict(meter.counts - before),
                         elapsed_seconds=time.perf_counter() - start, finished_utc=utc())
            atomic(attempt / "attempt.json", state)
        raise
    finally:
        if env is not None and hasattr(env, "close"):
            try:
                env.close()
            except Exception:


                pass
