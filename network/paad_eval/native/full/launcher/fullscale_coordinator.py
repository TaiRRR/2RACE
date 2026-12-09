from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import traceback

ROOT = Path(__file__).resolve().parents[1]
for entry in (str(ROOT), str(ROOT / "src")):
    if entry not in sys.path:
        sys.path.insert(0, entry)
sys.dont_write_bytecode = True

from r7_common import (ENGINEERING_REVISION, GPU_UUID, PROTOCOL_REVISION,
    atomic_json, atomic_jsonl, inside, lock_file, name, now, process_identity,
    process_state, read_json, read_jsonl, sync_dir, validate_inherited_guard,
    worker_blockers)
from .fullscale_plans import (fullscale_plan, fullscale_task, plan_digest,
                             plan_summary, training_pair)
from .store import Store
from handoff_full_runtime import ENGINEERING_REVISION as HANDOFF_ENGINEERING_REVISION


class FullStore(Store):
    def __init__(self, run, tasks, *, fixture=False):
        self.active_attempt = None
        super().__init__(run, tasks, fixture=fixture)
        self.reconcile_committed_attempts()

    def reconcile_committed_attempts(self):
        for tid, receipt in self.committed.items():
            task = self.tasks[tid]
            directory = inside(self.root, receipt["result"]).parent
            path = directory / "attempt.json"
            record = read_json(path)
            if (any(record.get(key) != task.get(key) for key in ("task_id", "random_seed", "initial_id"))
                    or record.get("fixture", False) != self.fixture):
                raise RuntimeError("Committed attempt bookkeeping has a different identity")
            if record.get("status") == "SUCCESS":
                continue
            if record.get("status") not in ("RUNNING", "FAILED", "NEEDS_REVIEW", "INTERRUPTED"):
                raise RuntimeError("Unknown pre-publication attempt status at a durable commit")
            previous = record["status"]
            record.setdefault("metadata_recoveries", []).append(dict(
                recovered_utc=now(), source="VERIFIED_DURABLE_SUCCESS_COMMIT",
                previous_status=previous, new_physical_episodes=0, optimizer_updates=0))
            record.update(previous_status=previous, status="SUCCESS")
            if "wall_seconds" not in record:
                record["interrupted_wall_seconds_status"] = "UNKNOWN_AT_CRASH; no downtime added to compute cost"
            atomic_json(path, record)

    def register(self, task):
        previous = self.tasks.get(task["task_id"])
        if previous is not None:
            if previous != task:
                raise RuntimeError("Dynamic task identity changed")
            return


        atomic_jsonl(self.root / "tasks.jsonl", list(self.tasks.values()) + [task])
        self.tasks[task["task_id"]] = task
        self.phase_total[task["suite"], task["phase"]] += 1
        self.config_total[task["config_id"]] += 1

    def snapshot(self, task=None, state="RUNNING", message=None):
        phases = [dict(suite=suite, phase=phase, completed=self.phase_done[suite, phase], total=total)
                  for (suite, phase), total in self.phase_total.items()]
        value = dict(schema="TMC_FULLSCALE_PROGRESS_R7", run_id=self.root.name,
                     updated_utc=now(), state=state, phases=phases, fixture=self.fixture,
                     committed_unique=len(self.committed), registered_tasks=len(self.tasks),
                     total_includes_dynamic_victim_episodes=True,
                     pending_final_ours=True)
        if task:
            dynamic = task["environment"] == "leo" and task["phase"] == "train_victim"
            current = dict(task_id=task["task_id"], label=task["label"],
                           config_id=task["config_id"], environment=task["environment"],
                           phase=task["phase"], victim_seed=task["victim_seed"],
                           episode_index=task["episode_index"], method=task["method"],
                           completed=self.config_done[task["config_id"]],
                           total=None if dynamic else self.config_total[task["config_id"]],
                           H=task["resolved"]["H"], dynamic_budget=dynamic)
            if dynamic:
                current["routing_target"] = task["training_budget"]["target"]
            if self.active_attempt is not None:
                attempt = Path(self.active_attempt)
                if attempt.parent.name == task["task_id"]:
                    current["attempt_rel"] = attempt.relative_to(self.root).as_posix()
            value["current"] = current
        if message:
            value["message"] = message
        atomic_json(self.root / "progress.json", value)
        return value


def validate_registry(nodes, tasks):
    expected = {row["task"]["task_id"]: row["task"] for row in nodes if row["kind"] == "TASK"}
    chains = {row["chain_id"]: row for row in nodes if row["kind"] == "BUDGET_CHAIN"}
    seen, by_chain = set(), {}
    for task in tasks:
        tid = task.get("task_id")
        if tid in seen:
            raise RuntimeError("Duplicate registered fullscale task")
        seen.add(tid)
        if tid in expected:
            if task != expected[tid]:
                raise RuntimeError("Registered original task differs from the frozen plan: " + tid)
            continue
        chain = chains.get(task.get("config_id"))
        if chain is None:
            raise RuntimeError("Task is outside the registered original plan: " + str(tid))
        index = task.get("episode_index")
        load, b = training_pair("leo", "train_victim", index)
        actual = fullscale_task("leo", chain["victim_seed"], "train_victim", load, index, b=b)
        if actual != task:
            raise RuntimeError("Dynamic LEO task differs from its deterministic chain identity")
        by_chain.setdefault(chain["chain_id"], []).append(index)
    if not set(expected).issubset(seen):
        raise RuntimeError("A static original task was removed from the registered queue")
    for indices in by_chain.values():
        if sorted(indices) != list(range(len(indices))):
            raise RuntimeError("Dynamic LEO episode registration has a gap")
    return True


def pending_ours(nodes):

    known = {node["task"]["task_id"] for node in nodes if node["kind"] == "TASK"}
    missing = [node["task"] for node in fullscale_plan(include_ours=True)
               if node["kind"] == "TASK" and node["task"]["task_id"] not in known]
    if len(missing) != 2502 or any(task["method"] != "FINAL_OURS" for task in missing):
        raise RuntimeError("Pending final Ours matrix differs from its original definition")
    return dict(schema="TMC_FULLSCALE_PENDING_OURS_R7", status="PENDING_FINAL_OURS_BINDING",
                reason="Final Ours implementation/release is not bound; R04 and R31 retain their own identities",
                evaluation_tasks=2500, technical_tasks=2, tasks=missing)


def prepare_run(root, run_id, legacy_root, legacy_run_id):
    root, legacy_root = Path(root).resolve(), Path(legacy_root).resolve()
    run = root / "runs" / name(run_id)
    name(legacy_run_id)
    nodes = fullscale_plan()
    digest = plan_digest(nodes)
    if run.exists():
        manifest = read_json(run / "run.json")
        if (manifest.get("plan_digest") != digest or manifest.get("protocol_revision") != PROTOCOL_REVISION
                or manifest.get("run_id") != run_id
                or manifest.get("legacy_root") != str(legacy_root)
                or manifest.get("legacy_run_id") != legacy_run_id):
            raise RuntimeError("Existing fullscale run has a different scientific or source identity")
        if list(read_jsonl(run / "plan.jsonl")) != nodes:
            raise RuntimeError("Existing original plan changed")
        validate_registry(nodes, list(read_jsonl(run / "tasks.jsonl")))
        return run
    run.parent.mkdir(parents=True, exist_ok=True)
    pending = Path(tempfile.mkdtemp(prefix="." + run_id + ".pending-", dir=run.parent))
    try:
        atomic_jsonl(pending / "plan.jsonl", nodes)
        atomic_jsonl(pending / "tasks.jsonl", [row["task"] for row in nodes if row["kind"] == "TASK"])
        atomic_json(pending / "PLAN_SUMMARY.json", plan_summary(nodes))
        atomic_json(pending / "PENDING_FINAL_OURS.json", pending_ours(nodes))
        atomic_json(pending / "run.json", dict(
            schema="TMC_ORIGINAL_FULLSCALE_RUN_R7", run_id=run_id,
            release_id=PROTOCOL_REVISION, protocol_revision=PROTOCOL_REVISION,
            engineering_revision=HANDOFF_ENGINEERING_REVISION,
            runtime_basis_revision=ENGINEERING_REVISION,
            plan_digest=digest, fixture=False, created_utc=now(),
            authorization="USER_AUTHORIZED_EPISODE_BOUNDARY_HANDOFF_R8",
            legacy_root=str(legacy_root), legacy_run_id=legacy_run_id,
            source_policy="Independent R8 entry; R7 original protocol unchanged; stopped compact results retained as separate evidence",
            final_ours="PENDING_FINAL_OURS_BINDING",
            checkpoint_retention=dict(revision=ENGINEERING_REVISION, keep=10, mode="native_after_commit"),
            max_retry_per_identity=1, disk_forecast_enabled=False))
        atomic_json(pending / "progress.json", dict(
            schema="TMC_FULLSCALE_PROGRESS_R7", run_id=run_id, updated_utc=now(),
            state="QUEUED_AFTER_AUTHORIZED_BOUNDARY", committed_unique=0,
            pending_final_ours=True))
        os.rename(pending, run)
        sync_dir(run.parent)
    except BaseException:

        raise
    return run


def read_committed(store, task):
    receipt = store.committed[task["task_id"]]
    return read_json(inside(store.root, receipt["result"]))


def validate_budget_result(task, payload, previous=0):
    if not (task["environment"] == "leo" and task["phase"] == "train_victim"):
        return
    count, done = payload.get("training_routing_decisions"), payload.get("training_budget_completed")
    target = task["training_budget"]["target"]
    if (type(count) is not int or not previous <= count <= target or type(done) is not bool
            or done != (count == target) or payload.get("physical_episode_completed") is not True):
        raise RuntimeError("Full LEO checkpoint lacks a monotonic real training budget and complete physical episode")
    if count == previous and not done:
        raise RuntimeError("Full physical LEO training episode admitted zero new training decisions")


def finish_commit(store, worker, task):
    receipt = store.committed.get(task["task_id"])
    if receipt is None or receipt.get("status") != "SUCCESS":
        raise RuntimeError("Cleanup requires a durable successful commit")
    directory = inside(store.root, receipt["result"]).parent
    evidence = dict(schema="TMC_FULLSCALE_POST_COMMIT_R7", task_id=task["task_id"],
                    commit_preserved=True, new_physical_episodes=0, optimizer_updates=0,
                    started_utc=now(), result=receipt["result"])
    try:


        worker.close()
        atomic_json(directory / "post_commit_worker_cleanup.json",
                    dict(evidence, status="RECYCLED_AFTER_COMMIT", finished_utc=now()))
        if task["phase"] in ("train_victim", "train_attacker"):
            from checkpoint_retention10 import prune_fullscale_after_commit
            retirement = prune_fullscale_after_commit(store.root, task, store.committed, keep=10)
            atomic_json(directory / "post_commit_checkpoint_retention.json", retirement)
    except Exception as error:
        worker.boundary_cleanup_failed = True
        atomic_json(directory / "post_commit_r7_error.json", dict(
            evidence, status="NEEDS_REVIEW", finished_utc=now(), error=repr(error)))
        raise RuntimeError("Committed episode preserved; post-commit cleanup requires review: " + str(error)) from error


def execute_task(store, worker, original, binding, *, stopping=lambda: False,
                 previous_budget=0, prepare_dependencies=True):
    tid = original["task_id"]
    if tid in store.committed:
        return read_committed(store, original)
    if stopping():
        store.snapshot(state="STOPPED", message="Boundary stop; no active episode was interrupted")
        raise InterruptedError("Boundary stop requested")
    task = dict(original, device_binding=binding)
    if prepare_dependencies:
        if task["phase"] in ("train_attacker", "validate_attacker", "technical", "evaluate"):
            from suites.tmc_compact.runner import aggregate_calibration
            task["calibration_checkpoint"] = str(aggregate_calibration(
                store.root, task, store.committed, store.tasks))
        if task["phase"] in ("technical", "evaluate"):
            from suites.tmc_compact.runner import freeze
            freeze(store.root, task, store.committed, store.tasks)
    store.active_attempt = None
    store.snapshot(task)
    for _ in range(2):


        if store.recover_result(task):
            result = read_committed(store, task)
            validate_budget_result(task, result, previous_budget)
            finish_commit(store, worker, task)
            return result
        boundary = store.recovery_boundary(task)
        if boundary is not None:
            store.active_attempt = boundary
            store.snapshot(task)
            payload = store.recover_boundary_result(task, boundary)
            if payload is None:
                payload = worker.execute(task, boundary)
            if not payload.get("recovered_from_backend_receipt") and payload.get("native_episode_started_in_this_attempt") is not False:
                raise RuntimeError("Boundary recovery did not prove zero new physical episodes")
            validate_budget_result(task, payload, previous_budget)
            store.commit(task, boundary, payload)
            finish_commit(store, worker, task)
            return read_committed(store, task)
        if stopping():
            raise InterruptedError("Boundary stop requested")
        directory = store.begin(task)
        store.active_attempt = directory
        store.snapshot(task)
        try:
            if task["phase"] == "technical":
                from .smoke import charge_technical
                charge_technical(task, directory)
            payload = worker.execute(task, directory)
            validate_budget_result(task, payload, previous_budget)
            store.commit(task, directory, payload)
        except Exception as error:
            marker = store.root / "commits" / (tid + ".json")
            if marker.exists():


                raise RuntimeError("Successful commit exists; recover publication without another simulation: " + str(error)) from error
            store.failure(task, directory, error)
            worker.capture_owned_resources(directory)
            worker.close()
            from .leo_fix2 import requires_review
            if requires_review(task, directory, error):
                raise
            lowered = str(error).lower()
            if any(word in lowered for word in ("missing", "resource", "mismatch", "calibration", "test_only",
                      "checkpoint", "configuration", "retry_limit", "uncommitted", "boundary",
                      "no space", "quota", "permission", "budget", "qualification")):
                raise
            continue

        finish_commit(store, worker, task)
        return read_committed(store, task)
    raise RuntimeError("RETRY_LIMIT_EXHAUSTED: " + tid)


def drive_plan(store, worker, nodes, binding, *, stopping=lambda: False, prepare_dependencies=True):
    current = None
    try:
        for node in nodes:
            if node["kind"] == "TASK":
                current = node["task"]
                execute_task(store, worker, current, binding, stopping=stopping,
                             prepare_dependencies=prepare_dependencies)
                continue
            if node["kind"] != "BUDGET_CHAIN":
                raise RuntimeError("Unknown original plan node")
            previous, index = 0, 0
            while True:
                load, b = training_pair("leo", "train_victim", index)
                current = fullscale_task("leo", node["victim_seed"], "train_victim", load, index, b=b)
                store.register(current)
                result = execute_task(store, worker, current, binding, stopping=stopping,
                                      previous_budget=previous, prepare_dependencies=prepare_dependencies)
                validate_budget_result(current, result, previous)
                previous = result["training_routing_decisions"]
                atomic_json(store.root / "budget_chains" / (node["chain_id"] + ".json"), dict(
                    schema="TMC_FULLSCALE_ROUTING_BUDGET_R7", chain_id=node["chain_id"],
                    completed_physical_episodes=index + 1, admitted_training_routing_decisions=previous,
                    target=node["target"], budget_completed=result["training_budget_completed"],
                    last_committed_task=current["task_id"], updated_utc=now()))
                if result["training_budget_completed"]:
                    extra = [task for task in store.tasks.values() if task["config_id"] == node["chain_id"]
                             and task["episode_index"] > index]
                    if extra:
                        raise RuntimeError("LEO tasks were registered beyond the completed training budget")
                    break
                index += 1
        if len(store.committed) != len(store.tasks):
            raise RuntimeError("Fullscale completion has uncommitted registered identities")
        store.active_attempt = None
        store.snapshot(state="KNOWN_COMPLETE_PENDING_OURS",
                       message="All bound original tasks committed; unbound final Ours remains explicitly pending")
        return "KNOWN_COMPLETE_PENDING_OURS"
    except InterruptedError:
        store.snapshot(current, state="STOPPED", message="Boundary stop; completed results retained")
        return "STOPPED"
    except Exception as error:
        atomic_json(store.root / "blocked_queues.json", dict(fullscale=dict(
            status="NEEDS_REVIEW", task_id=current.get("task_id") if current else None,
            error=str(error), recorded_utc=now(), traceback=traceback.format_exc())))
        store.snapshot(current, state="NEEDS_REVIEW", message=str(error))
        raise


def run(root, run_id, legacy_root, legacy_run_id, global_guard_fd):
    root, legacy_root = Path(root).resolve(), Path(legacy_root).resolve()
    if root != ROOT or sys.platform != "linux":
        raise RuntimeError("Fullscale native execution requires this exact installed Linux release")
    validate_inherited_guard(global_guard_fd, legacy_root / "runs/start.guard")
    from handoff_full_runtime import require_handoff
    handoff = require_handoff(root, recheck_boundary=True, global_guard_fd=global_guard_fd)
    if (handoff["full_run_id"] != run_id or handoff["legacy_run_id"] != legacy_run_id
            or handoff["legacy_root"] != str(legacy_root)):
        raise RuntimeError("The stopped-boundary handoff belongs to another full run")
    from .fullscale_gpu import require_qualification, runtime_environment
    require_qualification(root)
    run_root = prepare_run(root, run_id, legacy_root, legacy_run_id)
    with lock_file(run_root / "coordinator.guard"):
        blockers = worker_blockers(root, run_id)
        if blockers:
            raise RuntimeError("A previous fullscale worker remains active or unproved: " + json.dumps(blockers))
        tasks = list(read_jsonl(run_root / "tasks.jsonl"))
        nodes = list(read_jsonl(run_root / "plan.jsonl"))
        validate_registry(nodes, tasks)
        store = FullStore(run_root, tasks)


        from .gpu import bind
        base, binding = bind(run_root)
        if binding["physical_uuid"] != GPU_UUID:
            raise RuntimeError("The registered physical GPU1 UUID changed")
        env = runtime_environment(root, "torch", base_env=base)
        env["TMC_RUN_ROOT"] = str(run_root)
        env["PYTHONPATH"] = str(root) + os.pathsep + str(root / "src")
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        for variable in ("TMC_LEO_GPU_TRIAL", "TMC_LEO_TRIAL_DEADLINE_MONOTONIC", "TMC_LEO_FIX2_TRIAL"):
            env.pop(variable, None)
        for variable, relative in {"TMPDIR": "tmp", "TMP": "tmp", "TEMP": "tmp",
                "MPLCONFIGDIR": ".cache/matplotlib", "KERAS_HOME": ".cache/keras",
                "TORCH_HOME": ".cache/torch", "XDG_CACHE_HOME": ".cache"}.items():
            directory = root / relative
            directory.mkdir(parents=True, exist_ok=True)
            env[variable] = str(directory)
        from .coordinator import NativeWorker
        worker = NativeWorker(run_root, env)
        identity = dict(process_identity(), run_id=run_id, run_root=str(run_root),
                        release_id=PROTOCOL_REVISION, engineering_revision=HANDOFF_ENGINEERING_REVISION,
                        runtime_basis_revision=ENGINEERING_REVISION)
        atomic_json(run_root / "owner.json", identity)
        atomic_json(root / "runs/worker.lock", identity)
        atomic_json(root / "runs/ACTIVE.json", dict(run_id=run_id))
        stopping = False
        def request_stop(*_):
            nonlocal stopping
            stopping = True
        signal.signal(signal.SIGTERM, request_stop)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        completed = False
        try:


            latest = {}
            for task in store.tasks.values():
                if task["task_id"] not in store.committed or task["phase"] not in ("train_victim", "train_attacker"):
                    continue
                previous = latest.get(task["config_id"])
                if previous is None or previous["episode_index"] < task["episode_index"]:
                    latest[task["config_id"]] = task


            for task in latest.values():
                finish_commit(store, worker, task)
            state = drive_plan(store, worker, nodes, binding, stopping=lambda: stopping)
            if state == "KNOWN_COMPLETE_PENDING_OURS":
                from .fullscale_export import export_fullscale
                try:
                    summary = export_fullscale(root, run_root, legacy_root=legacy_root, legacy_run_id=legacy_run_id)
                    if (summary.get("known_registered_work_complete") is not True
                            or summary.get("known_evaluation_matrix_complete") is not True):
                        raise RuntimeError("Export found incomplete/invalid bound results; inspect " + summary["summary_path"])
                    atomic_json(run_root / "EXPORT_COMPLETION.json", dict(
                        schema="TMC_FULLSCALE_EXPORT_COMPLETION_R7", status="EXPORTED",
                        run_id=run_id, exported_utc=now(), summary=summary))
                except Exception as error:
                    atomic_json(run_root / "EXPORT_ERROR.json", dict(
                        status="NEEDS_REVIEW", error=str(error), traceback=traceback.format_exc(),
                        committed_results_preserved=True, recorded_utc=now()))
                    store.snapshot(state="NEEDS_REVIEW", message="Completed episodes retained; export requires review: " + str(error))
                    raise
            completed = True
            return state
        finally:
            try:
                worker.close()
                blockers = [row for row in worker_blockers(root, run_id)
                            if row["identity"].get("pid") != os.getpid()]
                if blockers:
                    raise RuntimeError("Exact native child remains alive; ownership evidence retained")
                atomic_json(run_root / "owner_finished.json", dict(identity, finished_utc=now(),
                            coordinator_returned_normally=completed))
                lock = root / "runs/worker.lock"
                saved = read_json(lock, default={})
                if saved.get("pid") == os.getpid() and saved.get("start_ticks") == identity["start_ticks"]:
                    lock.unlink()
            except Exception as error:
                store.snapshot(state="NEEDS_REVIEW", message="Owned worker cleanup failed: " + str(error))
                raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--legacy-root", required=True)
    parser.add_argument("--legacy-run-id", required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--global-guard-fd", type=int)
    args = parser.parse_args(argv)
    if args.prepare_only:
        result = prepare_run(args.root, args.run_id, args.legacy_root, args.legacy_run_id)
        print(json.dumps(dict(status="ALL_ORIGINAL_TASKS_REGISTERED", run_root=str(result)), ensure_ascii=False))
        return 0
    if args.global_guard_fd is None:
        parser.error("Native execution requires the continuation controller's inherited global guard")
    state = run(args.root, args.run_id, args.legacy_root, args.legacy_run_id, args.global_guard_fd)
    return 0 if state == "KNOWN_COMPLETE_PENDING_OURS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
