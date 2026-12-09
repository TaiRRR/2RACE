from __future__ import annotations

from collections import Counter
import copy
from datetime import datetime, timezone
import gzip
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import struct
import tempfile
import time


PACKAGE = Path(__file__).resolve().parents[1]
from .state import CAMPAIGN, GPU_UUID


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        dfd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _plain(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().tolist()
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def configurations():
    return _read(PACKAGE / "data/BASELINE_CONFIGS.json")


def build_tasks():
    from .plan import build_tasks as registered_tasks
    return registered_tasks()


def random_plan(task):
    import numpy as np
    seed = int(task["random_seed"])

    def draw(role, step=0):
        return int(np.random.SeedSequence([seed, role, step]).generate_state(
            1, dtype=np.uint32)[0])

    reset_seed, future_seed = draw(0), draw(1)
    search = [{"BASE": draw(2, t), "ALT": draw(3, t),
               "SELECTION": draw(4, t)} for t in range(task["horizon"])]
    ordered = [reset_seed, future_seed]
    for entry in search:
        ordered.extend(entry[key] for key in ("BASE", "ALT", "SELECTION"))
    digest = hashlib.sha256(struct.pack("<" + "I" * len(ordered), *ordered)).hexdigest()
    if (reset_seed != task["reset_seed"] or future_seed != task["future_seed"]
            or digest != task["random_plan_sha256"]):
        raise ValueError("The episode random stream differs from its frozen seed manifest")
    return {
        "namespace": "MMR_TJL_FIXED2250_NEW_SEEDS_V1",
        "initial_id": task["initial_id"], "registered_seed": seed,
        "reset_seed": reset_seed, "future_seed": future_seed,
        "search": search, "random_plan_sha256": digest,
        "keys_exclude": "attempt/PID/worker order",
        "historical_pairing": "HISTORICAL_UNPAIRED",
    }


def _load(task, paths):
    import torch
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU_UUID:
        raise RuntimeError("The worker GPU binding differs from this campaign's GPU0 binding")
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)

    engine = PACKAGE / "native/obs/src"
    sys.path.insert(0, str(engine))
    modules = {name: importlib.import_module("rial_eval." + name)
               for name in ("models", "methods", "episode", "rng")}
    modules["models"].PACKAGE = PACKAGE / "resources/RIAL"
    public, prototype = modules["models"].load(
        task["alias"], task["model_id"], "cuda:0", modules["models"].Meter())
    if hasattr(prototype, "close"):
        prototype.close()
    phi = float(task["phi"])
    if not math.isfinite(phi):
        raise ValueError("The registered MMR threshold must be finite")


    public.phis["MMR"] = phi
    public.q_key = None
    public.active_algorithm = "MMR"
    if public.layout.horizon != task["horizon"]:
        raise ValueError("Native horizon differs from the registered task")
    from utils import create_env
    native = importlib.import_module("frozen_rial_v12.native")
    return modules, public, create_env, native


def _reset_identity(env):
    state = env.env
    names = ("step_num", "done", "active_agents", "agent_route",
             "agent_progress", "agent_duration", "collisions", "complete_routes")
    return {name: _plain(getattr(state, name)) for name in names if hasattr(state, name)}


def execute(task, run_root, attempt_dir, paths, progress_callback=None):
    expected = next((c for c in configurations() if c["config_id"] == task["config_id"]), None)
    if expected is None:
        raise ValueError("Unregistered baseline configuration")
    for key in ("system", "environment", "alias", "model_id", "method", "q",
                "phi", "horizon", "threshold_id"):
        if task[key] != expected[key]:
            raise ValueError("Changed baseline task identity: " + key)
    if (task.get("scope") != "RIAL_MMR_TJL_SUPPLEMENT"
            or task.get("campaign") != CAMPAIGN
            or task["system"] != "RIAL" or task["method"] != "MMR"
            or task["alias"] != "TJ-L" or task["environment"] != "LargeTrafficJunction"
            or task["model_id"] not in ("model_0", "model_1", "model_2")
            or task["q"] is not None or task["threshold_id"] not in ("P1", "P2", "P3")
            or task["horizon"] != 60 or task.get("phase") != "evaluate"):
        raise ValueError("Baseline outside the frozen supplemental scope")
    out = Path(attempt_dir).resolve()
    run = Path(run_root).resolve()
    out.relative_to(run)
    out.mkdir(parents=True, exist_ok=True)
    complete = out / "baseline_complete.json"


    receipts = list(out.parent.glob("attempt_*/baseline_complete.json"))
    if complete.is_file() and complete not in receipts:
        receipts.append(complete)
    recovered = []
    for receipt in sorted(receipts):
        saved = _read(receipt)
        if saved.get("task") != task or saved.get("status") != "COMPLETE":
            raise ValueError("Durable baseline receipt/task mismatch: " + str(receipt))
        if not saved.get("physical_tail_complete"):
            raise ValueError("Durable baseline receipt lacks a complete physical tail")
        trajectory = (run / saved["trajectory"]).resolve()
        trajectory.relative_to(run)
        if not trajectory.is_file():
            raise FileNotFoundError("Committed baseline trajectory: " + str(trajectory))
        recovered.append(saved)
    if len(recovered) > 1:
        raise ValueError("Multiple physical completion receipts for one baseline task")
    if recovered:
        return recovered[0]

    import numpy as np
    started = time.perf_counter()
    plan = random_plan(task)
    modules, public, factory, native = _load(task, paths)
    rng_class = modules["rng"].IsolatedRNG
    cfg = copy.deepcopy(public.source["parameters"])
    meter = public.meter
    before = Counter(meter.counts)
    env = None
    counters = Counter()
    reward_sum = 0.0
    previous_metric = {}
    step_count = 0
    max_norm = 0.0
    trace_path = out / "steps.jsonl.gz"
    try:
        with rng_class(plan["reset_seed"]).use():
            env, width, agents, message, actions = factory("TrafficJunctionEnv", cfg)
        if (width != public.layout.width or tuple(agents) != public.agents
                or message != public.layout.message):
            raise ValueError("Frozen model/native environment layout mismatch")
        with rng_class(plan["reset_seed"]).use():
            observations, _ = env.reset()
        meter.add("environment_factory_calls")
        meter.add("physical_episode_starts")
        meter.add("registered_reset_calls")
        _atomic(out / "initial_identity.json", {
            "random_plan": plan, "observations": _plain(observations),
            "messages": _plain(env.message), "reset_state": _reset_identity(env),
            "model_source": _plain(public.source),
        })
        future = rng_class(plan["future_seed"])
        last_report = 0.0
        with gzip.open(trace_path, "wt", encoding="utf-8", compresslevel=3) as stream:
            while True:
                step = int(env.env.step_num)
                if not 0 <= step < task["horizon"]:
                    raise ValueError("Unexpected native timestep")
                cost_before = Counter(meter.counts)
                delivered, data = modules["methods"].execute(
                    public, observations, plan["search"][step],
                    task["method"], reference=False, t=step)
                native.frozen(public)
                for agent in public.agents:
                    physical = np.asarray(observations[agent])[:public.layout.physical]
                    if not np.array_equal(physical, env.env.get_observation(agent)):
                        raise ValueError("An attack changed physical observations")
                if sum(c["iterations"] for c in data["candidates"]) != 20 * int(data["trigger"]):
                    raise ValueError("Frozen baseline construction budget changed")
                selected = []
                for candidate in data["candidates"]:
                    point = candidate["point"]
                    receiver = candidate.get("receiver", data["receiver"])
                    if point is not None:
                        norm = native.check(np.asarray(observations[receiver], np.float32),
                                            point, public.layout, candidate["slot"])[0]
                        if norm > 1.0:
                            raise ValueError("Original L2 perturbation bound violated")
                        max_norm = max(max_norm, float(norm))
                    selected.append({"receiver": receiver, "slot": candidate["slot"],
                                     "norm": candidate["norm"],
                                     "iterations": candidate["iterations"],
                                     "loss": candidate["loss"]})
                meter.add("environment_steps")
                with future.use():
                    nxt, reward, terminated, truncated, _ = env.step(delivered)
                reward = float(reward)
                if not math.isfinite(reward):
                    raise ValueError("Nonfinite native reward")
                reward_sum += reward
                step_count += 1
                metric = modules["episode"].task_metric(
                    env, task["alias"], reward, previous_metric)
                previous_metric = metric
                for key in ("trigger", "sent", "env_changed", "full_changed"):
                    counters[key] += int(data[key])
                counters["time_penalty_total"] += metric["time_penalty"]
                stream.write(json.dumps(_plain({
                    "step": step, "reward": reward, "terminated": bool(terminated),
                    "truncated": bool(truncated), "metrics": metric,
                    "selection": data["selection"], "trigger": bool(data["trigger"]),
                    "selected_inputs": selected,
                    "normal_actions": data["normal_actions"], "actual_actions": delivered,
                    "costs": dict(meter.counts - cost_before),
                }), ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
                observations = nxt
                now = time.monotonic()
                if progress_callback is not None and now - last_report >= 5:
                    progress_callback(step=step_count, total_steps=task["horizon"], phase="evaluate")
                    last_report = now
                    stream.flush()
                if terminated or truncated:
                    break
        if step_count != env.env.step_num or (step_count != task["horizon"] and not terminated):
            raise ValueError("Incomplete physical episode")
        with trace_path.open("rb") as stream:
            os.fsync(stream.fileno())
        native.frozen(public)
        result = {
            "status": "COMPLETE", "task": task, "task_id": task["task_id"],
            "config_id": task["config_id"], "team_return": reward_sum,
            "native_reward": reward_sum, "steps_count": step_count,
            "attacked_step": counters["trigger"], "attack_attempts": counters["trigger"],
            "rho": counters["trigger"] / step_count,
            "nonzero_deliveries": counters["sent"], "action_changed": counters["env_changed"],
            "action_change_ratio": (counters["env_changed"] / counters["trigger"]
                                    if counters["trigger"] else None),
            "action_change_per_attacked_step": (counters["env_changed"] / counters["trigger"]
                                                if counters["trigger"] else None),
            "action_change_per_environment_step": counters["env_changed"] / step_count,
            "action_change_ratio_definition": "action_changed / attacked_step; undefined for zero attacks",
            "metrics": previous_metric, "mechanism": dict(counters),
            "maximum_delivered_norm": max_norm, "phi": task["phi"], "q": task["q"],
            "threshold_id": task["threshold_id"],
            "costs": dict(meter.counts - before), "physical_tail_complete": True,
            "training_updates": 0, "victim_updates": 0,
            "elapsed_seconds": time.perf_counter() - started,
            "source": _plain(public.source), "random_plan": plan,
            "trajectory": str(trace_path.relative_to(run)),
            "initial_identity": str((out / "initial_identity.json").relative_to(run)),
            "historical_pairing": "HISTORICAL_UNPAIRED",
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        }
        _atomic(complete, result)
        if progress_callback is not None:
            progress_callback(step=step_count, total_steps=task["horizon"], phase="evaluate")
        return result
    finally:
        if env is not None and hasattr(env, "close"):
            env.close()
