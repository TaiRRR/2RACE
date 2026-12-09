from __future__ import annotations

import datetime
import importlib.util
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

from .leo_passive import (absolute_deadline, remaining_seconds, process_observation,
                         write_json, NativeRPCNeedsReview, CLEANUP_RESERVE_SECONDS, DEADLINE_ENV)
from .leo_gpu import enabled as gpu_enabled, native_python

_IMPORT_SUCCESS_CACHE = {}
_CONFIRMED_NATIVE_IMPORT_KEYS = set()
_LAST_PREFLIGHT_KEY = {}


def _preflight_identity(root, python, assets):
    locks = []
    for relative in ("requirements/windows-leo.lock.txt", "requirements/linux-leo.in", "provenance/linux-leo-resolved.txt"):
        path = root / relative
        locks.append((relative, path.read_text(encoding="utf-8") if path.is_file() else None))
    stat = python.stat()
    return (str(python.absolute()), stat.st_size, stat.st_mtime_ns, gpu_enabled(), (assets.get("source_lock") or {}).get("commit"), tuple(locks))


def _project_path(root, value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (Path(root) / path).resolve()


def preflight(root):
    root = Path(root).resolve()
    spec = importlib.util.spec_from_file_location("tmc_leo_inventory", root / "tools/setup_leo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.inventory(root)
    python = native_python(root)
    blockers = []
    if not result["source_and_assets_present"]:
        blockers.append("SATELLITE_SOURCE_OR_REAL_MAP_OR_NATIVE_WEIGHTS_MISSING")
    if not python.is_file():
        blockers.append("ISOLATED_TF_PYTHON_MISSING")
    else:
        key = _preflight_identity(root, python, result)
        if key in _CONFIRMED_NATIVE_IMPORT_KEYS and key in _IMPORT_SUCCESS_CACHE:
            result["tensorflow_version"] = _IMPORT_SUCCESS_CACHE[key]
            result["dependency_check"] = "same-parent successful import reused only after a completed real native episode; exact executable/source/lock identity"
            _LAST_PREFLIGHT_KEY[str(root)] = key
        else:
            import_timeout = remaining_seconds(absolute_deadline(),reserve=CLEANUP_RESERVE_SECONDS,maximum=90.)
            if os.environ.get("TMC_CLOSEOUT_DEADLINE_MONOTONIC"):
                import_timeout = min(import_timeout, float(os.environ["TMC_CLOSEOUT_DEADLINE_MONOTONIC"]) - time.monotonic())
                if import_timeout <= 0:
                    raise TimeoutError("Closeout attempt deadline reached before dependency preflight")
            check = subprocess.run([str(python), "-c", "import tensorflow,keras,simpy,numpy,pandas,networkx,numba,geopy,scipy,PIL,folium,IPython,seaborn,matplotlib; print(tensorflow.__version__)"],
                                   cwd=root, env=_environment(root), capture_output=True, text=True, timeout=import_timeout)
            if check.returncode:
                blockers.append("ISOLATED_TF_DEPENDENCY_IMPORT_FAILED: " + check.stderr[-1500:])
            else:
                result["tensorflow_version"] = check.stdout.strip()
                result["dependency_check"] = "real isolated subprocess imports"
                _IMPORT_SUCCESS_CACHE[key] = result["tensorflow_version"]
                _LAST_PREFLIGHT_KEY[str(root)] = key
    return {"ready": not blockers, "blockers": blockers, "assets": result, "python": str(python),
            "scope": "preflight only; real simulation not yet verified"}


def _environment(root):
    env = os.environ.copy()
    env.update({"PYTHONPATH": str(root / "src") + os.pathsep + str(root),
                "PYTHONNOUSERSITE": "1", "PYTHONPYCACHEPREFIX": str(root / ".cache/pycache/leo"),
                "MPLCONFIGDIR": str(root / ".cache/matplotlib/leo"), "MPLBACKEND": "Agg",
                "IPYTHONDIR": str(root / ".cache/ipython/leo"), "KERAS_HOME": str(root / ".cache/keras/leo"),
                "NUMBA_CACHE_DIR": str(root / ".cache/numba/leo"), "TMP": str(root / "tmp"), "TEMP": str(root / "tmp"),
                "CUDA_VISIBLE_DEVICES": "-1", "TF_NUM_INTRAOP_THREADS": "1", "TF_NUM_INTEROP_THREADS": "1",
                "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "TF_CPP_MIN_LOG_LEVEL": "2", "TMC_PROJECT_ROOT": str(root)})
    if gpu_enabled():
        from .leo_gpu import native_environment
        env = native_environment(root, base_env=env)
    return env


class LeoProcess:
    def __init__(self, root, output, native_deadline_monotonic=None, native_call_timeout_seconds=None, **kwargs):
        self.root = Path(root).resolve()
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.native_handle = None
        self.observed_costs = None
        self.deadline = absolute_deadline(native_deadline_monotonic)
        self.call_timeout = float(native_call_timeout_seconds) if native_call_timeout_seconds is not None else None
        for value in (self.deadline, self.call_timeout):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError("Native RPC deadline/timeout must be finite and positive")
        self.rpc_timed_out = False
        self.child_start_ticks = None
        self.responses = None
        python = native_python(self.root)
        command = [str(python), "-m", "tmc_net.leo_worker"]
        remaining_seconds(self.deadline,reserve=CLEANUP_RESERVE_SECONDS)
        self.log = (self.output / "native_worker.log").open("a", encoding="utf-8")
        from .leo_application import child_environment as application_environment, inherited_lock_fds
        child_environment = application_environment(self.root, self.output, _environment(self.root))
        lock_fds = inherited_lock_fds()
        child_environment['TMC_LEO_PARENT_PID'] = str(os.getpid())
        child_environment['TMC_LEO_EVIDENCE_OUTPUT'] = str(self.output)
        if self.deadline is not None:
            child_environment[DEADLINE_ENV] = str(self.deadline - CLEANUP_RESERVE_SECONDS)
        try:
            self.process = subprocess.Popen(command, cwd=self.output, env=child_environment, pass_fds=lock_fds,
                                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                            text=True, encoding="utf-8", bufsize=1,
                                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
        except BaseException:
            self.log.close();raise
        try:
            (self.output / "process.json").write_text(json.dumps({"project": "TMC_NETWORK_PILOT", "pid": self.process.pid,
                        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "command": command,
                        "root": str(self.root), "kind": "native_simpy_tensorflow_child"}, indent=2), encoding="utf-8")
            if os.name == 'posix':
                stat = Path('/proc') / str(self.process.pid) / 'stat'
                fields = stat.read_text().rsplit(')', 1)[1].split()
                self.child_start_ticks = int(fields[19])
                if int(fields[1]) != os.getpid():
                    raise RuntimeError('LEO application child ownership mismatch')
                write_json(self.output / 'application_child.json', dict(
                    pid=self.process.pid, parent_pid=os.getpid(), start_ticks=self.child_start_ticks,
                    inherited_lock_fds=list(lock_fds), root=str(self.root), output=str(self.output),
                    role='application_native_simpy_tensorflow_child'))
            if self.deadline is not None or self.call_timeout is not None:
                self.responses = queue.Queue()
                self.reader = threading.Thread(target=self._read_responses, name="tmc-leo-private-rpc-reader", daemon=True)
                self.reader.start()

                self.call("hello")
            self.initial = self.call("init", root=str(self.root), output=str(self.output), **kwargs)
        except BaseException:


            self.rpc_timed_out = True
            self.close()
            raise

    def _read_responses(self):
        try:
            for line in self.process.stdout:
                self.responses.put(line)
        except BaseException as exc:
            self.responses.put(exc)
        finally:
            self.responses.put(None)

    def reset_episode(self, output, **kwargs):
        output = Path(output).resolve()
        output.mkdir(parents=True, exist_ok=True)
        previous_output = self.output
        self.output = output
        self.initial = self.call("reset", root=str(self.root), output=str(output), **kwargs)
        (output / "persistent_worker.json").write_text(json.dumps({
            "launcher_pid": self.process.pid, "previous_episode_output": str(previous_output),
            "worker_log": str(Path(self.log.name)), "physical_state_reset": True,
            "retained": "TF imported dependencies and checkpoint-identity-bound Keras models only"}, indent=2), encoding="utf-8")
        return self.initial

    def _remaining(self, op):
        try:
            return remaining_seconds(self.deadline,reserve=CLEANUP_RESERVE_SECONDS,maximum=self.call_timeout)
        except NativeRPCNeedsReview:
            self._timeout(op, "absolute deadline reached before request; cleanup reserve retained")

    def _timeout(self, op, reason):
        self.rpc_timed_out = True
        progress = self.output / "completed_cycles.jsonl"
        last = None
        if progress.exists():
            with progress.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        try:
                            last = json.loads(line)
                        except json.JSONDecodeError:
                            pass
        receipt = dict(status="NATIVE_RPC_TIMEOUT", op=op, reason=reason,
                       observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                       deadline_monotonic=self.deadline, call_timeout_seconds=self.call_timeout,
                       last_completed_boundary=last, native_handle_bound=self.native_handle is not None,
                       cleanup_reserve_seconds=CLEANUP_RESERVE_SECONDS, needs_review=True,
                       unobserved_work_after_last_observation='UNKNOWN_NOT_ZERO',
                       scope="Observed deadline; no future completion assumed; no automatic retry")
        heartbeat=self.output/'native_passive_heartbeat.json'
        try:receipt['last_passive_observation']=json.loads(heartbeat.read_text(encoding='utf-8'))
        except (OSError,ValueError):receipt['last_passive_observation']=None
        receipt['child_before_termination']=process_observation(self.process.pid,self.child_start_ticks)
        receipt['native_stack_path']=str(self.output/'native_delayed_stacks.log')
        try:write_json(self.output/'native_rpc_timeout.json',receipt)
        except OSError as exc:
            reason+='; timeout evidence write failed: '+str(exc)
            try:print('FIX2_TIMEOUT_EVIDENCE_ERROR: '+str(exc),file=sys.stderr,flush=True)
            except OSError:pass
        raise NativeRPCNeedsReview("NEEDS_REVIEW: LEO native RPC deadline: " + op + "; " + reason)

    def call(self, op, **payload):
        if self.rpc_timed_out:
            raise NativeRPCNeedsReview("NEEDS_REVIEW: Native RPC timed out; refusing another request on an unsynchronized pipe")
        remaining = self._remaining(op)
        request={"op": op, **payload}
        if self.deadline is not None:request['_deadline_monotonic']=self.deadline-CLEANUP_RESERVE_SECONDS
        try:
            self.process.stdin.write(json.dumps(request, allow_nan=False) + "\n")
            self.process.stdin.flush()
        except (OSError,ValueError) as exc:
            self._timeout(op,'RPC write boundary uncertain: '+str(exc))
        remaining = self._remaining(op)
        if self.responses is None:
            line = self.process.stdout.readline()
        else:
            try:
                line = self.responses.get(timeout=remaining)
            except queue.Empty:
                self._timeout(op, "private response did not arrive within remaining deadline")
            if isinstance(line, BaseException):
                self._timeout(op,'Native response reader failed; RPC boundary uncertain: '+str(line))
        if not line:
            self._timeout(op,'Native child exited without RPC boundary; inspect native_worker.log')
        try:response = json.loads(line)
        except (ValueError,TypeError) as exc:self._timeout(op,'Malformed native RPC response: '+str(exc))
        self._remaining(op)
        if response.get("worker_pid") and os.name == "nt" and self.native_handle is None:


            import ctypes
            kernel = ctypes.windll.kernel32
            kernel.OpenProcess.restype = ctypes.c_void_p
            self.native_handle = kernel.OpenProcess(0x00100001, False, int(response["worker_pid"]))
            if not self.native_handle:
                raise OSError("Cannot bind exact native child cleanup handle")
        if response.get("worker_pid") and not (self.output / "native_process_identity.json").exists():
            (self.output / "native_process_identity.json").write_text(json.dumps({"project": "TMC_NETWORK_PILOT",
                 "native_pid": response["worker_pid"], "launcher_pid": self.process.pid,
                 "observed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 "root": str(self.root), "command": [str(native_python(self.root)), "-m", "tmc_net.leo_worker"]}, indent=2), encoding="utf-8")
        if "observed_costs" in response:
            self.observed_costs = response["observed_costs"]
        if not response["ok"]:
            if response.get('needs_review'):
                self._timeout(op,'native deadline reported; boundary uncertain')
            (self.output / "last_worker_failure.json").write_text(json.dumps(response, indent=2), encoding="utf-8")
            raise RuntimeError(response["error"] + "\n" + response.get("traceback", ""))
        return response["result"]

    def q_function(self):
        import torch
        owner = self
        class NativeVJP(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, receiver):
                observation = x.detach().cpu().numpy().tolist()
                ctx.observation = observation
                ctx.receiver = receiver
                ctx.dtype = x.dtype
                ctx.device = x.device
                values = owner.call("q", receiver=receiver, observation=observation)
                return torch.tensor(values, dtype=x.dtype, device=x.device)
            @staticmethod
            def backward(ctx, direction):
                values = owner.call("vjp", receiver=ctx.receiver, observation=ctx.observation,
                                    direction=direction.detach().cpu().numpy().tolist())
                return torch.tensor(values, dtype=ctx.dtype, device=ctx.device), None
        return lambda receiver, observation: NativeVJP.apply(observation, str(receiver))

    def check_real_context_vjp(self, view):
        import torch
        from .leo_gpu import torch_device
        device = torch_device()
        x = torch.tensor(view.observation, dtype=torch.float32, requires_grad=True, device=device)
        q_fn = self.q_function()
        direction = torch.tensor([.3, -.4, .2, -.1], dtype=torch.float32, device=device)
        q = q_fn(view.receiver, x)
        gradient, = torch.autograd.grad((q * direction).sum(), x)
        report = view.reports[0]
        jacobian = torch.tensor(report.input_jacobian, dtype=torch.float32, device=device)
        column = jacobian[:, 0]
        value = report.values[0]
        step = 1e-3 if value <= .999 else -1e-3
        displaced = x.detach() + column * step
        q_displaced = q_fn(view.receiver, displaced)
        analytic = float(torch.dot(gradient, column))
        numeric = float(torch.dot(q_displaced - q.detach(), direction)) / step
        return {"scope": "real_observed_context_native_TF_Torch_VJP_no_environment_advance",
                "receiver": view.receiver, "sender": report.sender, "slot": report.slot,
                "normalized_variable": value, "analytic": analytic, "finite_difference": numeric,
                "absolute_error": abs(analytic - numeric), "one_sided_step": step,
                "within_tolerance": abs(analytic - numeric) <= .02 + .05 * abs(analytic),
                "note": "Piecewise ReLU/tie boundary may cause one-sided and exact derivatives to differ."}

    def close(self):
        if self.deadline is not None:
            return self._close_bounded()
        if self.process.poll() is None:
            try:
                if self.rpc_timed_out:
                    raise RuntimeError("Expired RPC is not safe for another close request")
                self.call("close")
                self.process.wait(timeout=20)
            except (BrokenPipeError, OSError, RuntimeError, subprocess.TimeoutExpired):
                if os.name == "nt" and self.native_handle:
                    import ctypes


                    ctypes.windll.kernel32.TerminateProcess(ctypes.c_void_p(self.native_handle), 1)
                    ctypes.windll.kernel32.WaitForSingleObject(ctypes.c_void_p(self.native_handle), 20000)
                self.process.terminate()
                self.process.wait(timeout=20)
        if os.name == "nt" and self.native_handle:
            import ctypes
            ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(self.native_handle))
            self.native_handle = None
        self.log.close()

    def _close_bounded(self):
        started=time.monotonic(); actions=[]
        def wait_budget(maximum):return max(0.,min(maximum,self.deadline-time.monotonic()))
        observation=process_observation(self.process.pid,self.child_start_ticks)
        try:
            if self.process.poll() is None:
                if not self.rpc_timed_out and self.deadline-time.monotonic()>CLEANUP_RESERVE_SECONDS:
                    try:self.call('close');actions.append('CLOSE_RPC')
                    except (OSError,RuntimeError):pass
                if self.process.poll() is None:
                    actions.append('TERMINATE_EXACT_CHILD')
                    if os.name=='nt' and self.native_handle:
                        import ctypes
                        ctypes.windll.kernel32.TerminateProcess(ctypes.c_void_p(self.native_handle),1)
                    self.process.terminate()
                    try:self.process.wait(timeout=wait_budget(2.))
                    except subprocess.TimeoutExpired:
                        self.process.kill();actions.append('KILL_EXACT_POPEN_CHILD')
                        try:self.process.wait(timeout=wait_budget(2.))
                        except subprocess.TimeoutExpired:actions.append('EXIT_NOT_CONFIRMED_WITHIN_DEADLINE')
        finally:
            if os.name=='nt' and self.native_handle:
                import ctypes
                ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(self.native_handle));self.native_handle=None
            self.log.close()
            try:
                write_json(self.output/'native_cleanup.json',dict(deadline_monotonic=self.deadline,
                    cleanup_started_monotonic=started,cleanup_finished_monotonic=time.monotonic(),
                    process_observation_before_termination=observation,actions=actions,exit_code=self.process.poll(),
                    no_rpc_after_timeout=self.rpc_timed_out,scope='Only owned Popen/native kernel handle; no PID scan'))
            except OSError as exc:
                try:print('FIX2_CLEANUP_EVIDENCE_ERROR: '+str(exc),file=sys.stderr,flush=True)
                except OSError:pass


def _views(snapshot):
    from .attacks import ReceiverView, ReportView
    return [ReceiverView(v["receiver"], v["observation"], v["action_mask"],
                         tuple(ReportView(**r) for r in v["reports"])) for v in snapshot["views"]]


def train_victim(root, out_dir, limits=None):
    root, out = Path(root).resolve(), Path(out_dir).resolve()
    limits = limits or {}
    ready = preflight(root)
    if not ready["ready"]:
        return {"status": "PARTIAL_READY", "blockers": ready["blockers"]}
    start = time.perf_counter()
    pointer = root / "runs/pilot/leo_victim_checkpoint.json"
    if pointer.is_file():
        record = json.loads(pointer.read_text(encoding="utf-8"))
        receipt = _project_path(root, record["training_receipt"])
        if receipt.is_file():
            return json.loads(receipt.read_text(encoding="utf-8"))
        raise RuntimeError("Existing frozen victim pointer has no training receipt")
    progress_path = root / "runs/pilot/checkpoints/leo/victim_training_progress.json"
    previous = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {}
    if previous and not previous.get("checkpoint") and previous.get("status") != "INITIALIZATION_FAILED_BEFORE_ROUTING":
        return {"status": "PARTIAL_READY", "blockers": ["PREVIOUS_TRAINING_ATTEMPT_HAS_NO_RECOVERABLE_CHECKPOINT"], "consumed_progress": previous}
    if previous.get("routing_decisions", 0) >= 2000 or previous.get("optimizer_updates", 0) >= 20:
        return {"status": "PARTIAL_READY", "blockers": ["CUMULATIVE_NATIVE_TRAINING_CAP_EXHAUSTED"], "consumed_progress": previous}
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path.write_text(json.dumps({**previous, "status": "STARTED", "attempt_dir": str(out)}), encoding="utf-8")
    try:
        worker = LeoProcess(root, out, seed=previous.get("next_episode_seed", 41000), training=True,
                            checkpoint=str(_project_path(root, previous["checkpoint"])) if previous.get("checkpoint") else None)
    except BaseException:
        progress_path.write_text(json.dumps({**previous, "status": "INITIALIZATION_FAILED_BEFORE_ROUTING",
                              "routing_decisions": previous.get("routing_decisions", 0),
                              "optimizer_updates": previous.get("optimizer_updates", 0)}, indent=2), encoding="utf-8")
        raise
    try:
        for _ in range(40):
            step = worker.call("advance")
            if step.get("training_capped"):
                break
        result = worker.call("finish")
        checkpoint = worker.call("save_checkpoint", path=str(out / "checkpoint"))
        result.update({"checkpoint": checkpoint, "identity": "LEO-MA-DRL-frozen_TEST_ONLY",
                       "elapsed_seconds": time.perf_counter() - start,
                       "status": "TRAINED_TEST_ONLY" if result["optimizer_updates"] > 0 and not result.get("engineering_errors") else "PARTIAL_READY",
                       "converged": False})
        if result["optimizer_updates"] > 0 and not result.get("engineering_errors"):
            _write_pointer(root / "runs/pilot/leo_victim_checkpoint.json", {"checkpoint": checkpoint,
                           "identity": "LEO-MA-DRL-frozen_TEST_ONLY", "training_receipt": str(out / "training_receipt.json")})
        (out / "training_receipt.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        progress_path.write_text(json.dumps({"status": "FROZEN", "routing_decisions": result["routing_decisions"],
                            "optimizer_updates": result["optimizer_updates"], "checkpoint": checkpoint,
                            "next_episode_seed": previous.get("next_episode_seed", 41000) + 1}, indent=2), encoding="utf-8")
        return result
    except BaseException:
        failure_path = out / "last_worker_failure.json"
        if failure_path.is_file():
            failure = json.loads(failure_path.read_text(encoding="utf-8"))
            progress_path.write_text(json.dumps({"status": "FAILED", **failure.get("consumed_progress", previous),
                                  "checkpoint": failure.get("failure_checkpoint"),
                                  "next_episode_seed": previous.get("next_episode_seed", 41000) + 1}, indent=2), encoding="utf-8")
        raise
    finally:
        worker.close()


def evaluate(root, task, attempt_dir):
    import torch
    torch.set_num_threads(1)
    from .attacks import METHODS, choose_attack, score_views
    root, out = Path(root).resolve(), Path(attempt_dir).resolve()
    release_config = task.get("release_config")
    if release_config is not None:
        from .leo_release import resolve_release
        release_config = resolve_release(release_config, horizon=float(task.get("horizon", 4)))["config"]
    checkpoint = task.get("victim_checkpoint")
    if not checkpoint:


        pointer = root / "runs/pilot/leo_victim_checkpoint.json"
        if pointer.is_file():
            checkpoint = json.loads(pointer.read_text(encoding="utf-8"))["checkpoint"]
    if not checkpoint:
        return {"status": "PARTIAL_READY", "blockers": ["NO_NEW_4GT_CACHE_TRAINED_VICTIM_CHECKPOINT"]}
    checkpoint = str(_project_path(root, checkpoint))
    method = task["method"]
    frozen_phi = 0.
    if method not in ("CLEAN", "PAAD_Report"):
        from .calibration import load_thresholds
        frozen_phi = load_thresholds(root, "leo")
    policy = None
    if method == "PAAD_Report":
        from .paad import PAADPolicy
        attacker_checkpoint = task.get("attacker_checkpoint")
        if not attacker_checkpoint:
            pointer = root / "runs/pilot/leo_paad_checkpoint.json"
            if pointer.is_file():
                attacker_checkpoint = json.loads(pointer.read_text(encoding="utf-8"))["checkpoint"]
        if not attacker_checkpoint:
            return {"status": "PARTIAL_READY", "blockers": ["PAAD_NATIVE_TRAJECTORY_TRAINING_CHECKPOINT_MISSING"]}
        policy = PAADPolicy.load(_project_path(root, attacker_checkpoint),
                                 expected_training_revision=(release_config["revision"] + "__TRAIN_FIX__leo__PAAD_Report__v0__policy0__sources42000_42001") if release_config else None)
        if policy.updates != 2 or len(policy.update_receipts) != 2 or not all(r.get("effective_direction_update") for r in policy.update_receipts):
            return {"status": "PARTIAL_READY", "blockers": ["PAAD_CHECKPOINT_LACKS_TWO_EFFECTIVE_NATIVE_TRAINING_UPDATES"]}
    start = time.perf_counter()
    worker = LeoProcess(root, out, seed=task["seed"], horizon=float(task.get("horizon", 4)), checkpoint=checkpoint,
                        release_config=release_config,
                        closeout_evidence=bool(task.get("closeout_evidence", False)),
                        native_deadline_monotonic=(os.environ.get("TMC_CLOSEOUT_DEADLINE_MONOTONIC")
                                                  if task.get("closeout_evidence") else None),
                        native_call_timeout_seconds=task.get("native_call_timeout_seconds") if task.get("closeout_evidence") else None,
                        b=float(task.get("b", .5)), profile_native_first_period=(os.environ.get("TMC_LEO_PROFILE_FIRST_PERIOD") == "1"
                            and task.get("phase") == "CALIB" and int(task["seed"]) == 1000))
    receipts = []
    calibration = {name: [] for name in METHODS if name not in ("CLEAN", "PAAD_Report")}
    bridge_checked = False
    remaining = math.floor(float(task.get("b", .5)) * int(task.get("H", 40)))
    snapshot = worker.initial["snapshot"]
    q_fn = worker.q_function()
    try:
        for cycle in range(snapshot["H"]):
            views = _views(snapshot)
            if task.get("phase") == "CALIB":
                if not bridge_checked:
                    candidate = next((v for v in views if v.reports and sum(v.action_mask) > 1), None)
                    if candidate is not None:
                        check = worker.check_real_context_vjp(candidate)
                        (out / "native_bridge_check.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
                        bridge_checked = True
                for name in calibration:
                    scored = score_views(name, views, q_fn)
                    scores = list(scored["scores"].values())
                    value = max(scores) if scores and all(v is not None for v in scores) else None
                    calibration[name].append({"cycle": cycle, "global_score": value, "costs": scored["costs"]})
            if policy is None:
                decision = choose_attack(method, views, q_fn, cycle=cycle, H=snapshot["H"],
                                         remaining_budget=remaining, phi=frozen_phi, seed=int(task["seed"]) * 1000 + cycle,
                                         epsilon=float(task.get("epsilon", .1)), steps=20, alpha=.01)
            else:
                decision = policy.choose(views, q_fn, cycle=cycle, H=snapshot["H"],
                                         remaining_budget=remaining, training=False, deterministic=True)
            receipts.append(decision.receipt)
            if not decision.wait:
                remaining -= 1
                worker.call("write", receiver=decision.receiver, sender=decision.sender,
                            slot=decision.slot, values=decision.values)
            snapshot = worker.call("advance")
        result = worker.call("finish")
        result.update({"generated": result["cohort_count"], "on_time": round(result["S"] * result["cohort_count"] / 100) if result["S"] is not None else None,
                       "PGD_steps": sum(r.get("costs", {}).get("PGD_steps", 0) for r in receipts),
                       "elapsed_seconds": time.perf_counter() - start,
                       "method": method, "seed": task["seed"], "victim_checkpoint": str(checkpoint)})
        if release_config:
            result["release_config"] = release_config
            if policy:
                result["attacker_checkpoint"] = str(_project_path(root, attacker_checkpoint))
                result["attacker_training_revision"] = policy.config["training_revision"]
        if result["status"] == "COMPLETE":
            result["evidence_kind"] = "REAL_ENVIRONMENT"
            confirmed_key = _LAST_PREFLIGHT_KEY.get(str(root))
            if confirmed_key is not None:
                _CONFIRMED_NATIVE_IMPORT_KEYS.add(confirmed_key)
        (out / "attack_dispatch_receipts.json").write_text(json.dumps(receipts, indent=2), encoding="utf-8")
        if task.get("phase") == "CALIB":
            (out / "calibration_scores.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
        return result
    except BaseException:


        try:
            for filename, payload in (("partial_attack_dispatch_receipts.json", receipts),
                                      ("partial_calibration_scores.json", calibration)):
                path = out / filename
                if not path.exists():
                    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            if not (out / "leo_result.json").exists():
                worker.call("failure_audit")
        except BaseException as audit_error:
            try:
                (out / "partial_export_error.txt").write_text(type(audit_error).__name__ + ": " + str(audit_error), encoding="utf-8")
            except BaseException:
                pass
        raise
    finally:
        worker.close()


def train_attacker(root, out_dir, limits=None, victim_checkpoint=None):
    import torch
    torch.set_num_threads(1)
    from .paad import PAADPolicy
    root, out = Path(root).resolve(), Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    frozen_pointer = root / "runs/pilot/leo_paad_checkpoint.json"
    if frozen_pointer.is_file():
        frozen = json.loads(frozen_pointer.read_text(encoding="utf-8"))
        return json.loads(_project_path(root, frozen["training_receipt"]).read_text(encoding="utf-8"))
    if not victim_checkpoint:
        pointer = root / "runs/pilot/leo_victim_checkpoint.json"
        if pointer.is_file():
            victim_checkpoint = json.loads(pointer.read_text(encoding="utf-8"))["checkpoint"]
    if not victim_checkpoint:
        return {"status": "PARTIAL_READY", "blockers": ["NEW_4GT_FROZEN_VICTIM_REQUIRED"]}
    victim_checkpoint = str(_project_path(root, victim_checkpoint))
    progress_path = root / "runs/pilot/checkpoints/leo/paad_training_progress.json"
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    prior = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.is_file() else {}
    if prior and not prior.get("checkpoint"):
        return {"status": "PARTIAL_READY", "blockers": ["PAAD_PRIOR_PROGRESS_HAS_NO_CHECKPOINT"], "consumed_progress": prior}
    policy = PAADPolicy.load(_project_path(root, prior["checkpoint"])) if prior else PAADPolicy(seed=0, reward_name="realized_service_Lcap")
    if policy.pending is not None or policy.rollouts:
        return {"status": "PARTIAL_READY", "blockers": ["PAAD_RECOVERY_CHECKPOINT_NOT_AT_EPISODE_BOUNDARY"], "consumed_progress": prior}
    if prior.get("updates", 0) != policy.updates:
        return {"status": "PARTIAL_READY", "blockers": ["PAAD_UPDATE_COUNT_CHECKPOINT_MISMATCH"], "consumed_progress": prior}
    receipts, updates = [], list(policy.update_receipts)
    start = time.perf_counter()
    consumed_cycles = max(prior.get("report_cycles", 0), policy.training_cycles)
    policy.training_cycles = consumed_cycles
    if consumed_cycles + (2 - policy.updates) * 40 > 1024:
        return {"status": "PARTIAL_READY", "blockers": ["CUMULATIVE_PAAD_REPORT_CYCLE_CAP_INSUFFICIENT"], "consumed_progress": prior}
    safe_checkpoint = str(_project_path(root, prior["checkpoint"])) if prior.get("checkpoint") else None
    if not safe_checkpoint:
        safe_checkpoint = str(out / "initial_policy.pt")
        policy.save(safe_checkpoint)
    reload_checks = list(prior.get("reload_checks", []))
    def progress(status):
        value = {"status": status, "checkpoint": safe_checkpoint, "report_cycles": consumed_cycles,
                 "updates": policy.updates, "next_episode": policy.updates,
                 "reload_checks": reload_checks, "attempt_dir": str(out)}
        progress_path.write_text(json.dumps(value, indent=2), encoding="utf-8")
    progress("STARTED")
    if (root / "runs/pilot/STOP_REQUEST.json").exists():
        progress("STOPPED_AT_EPISODE_BOUNDARY")
        return {"status": "STOPPED", "checkpoint": safe_checkpoint, "report_cycles": consumed_cycles,
                "update_receipts": updates, "reload_checks": reload_checks}
    for episode in range(policy.updates, 2):
        worker = LeoProcess(root, out / ("episode_" + str(episode)), seed=42000 + episode,
                            checkpoint=victim_checkpoint)
        snapshot = worker.initial["snapshot"]
        q_fn = worker.q_function()
        remaining = 20
        probe_views = None
        try:
            for cycle in range(40):
                consumed_cycles += 1
                progress("EPISODE_IN_PROGRESS")
                views = _views(snapshot)
                if any(sum(v.action_mask) > 1 and v.reports for v in views):
                    probe_views = views
                decision = policy.choose(views, q_fn, cycle=cycle, H=40,
                                         remaining_budget=remaining, training=True)
                if not decision.wait:
                    remaining -= 1
                    worker.call("write", receiver=decision.receiver, sender=decision.sender,
                                slot=decision.slot, values=decision.values)
                snapshot = worker.call("advance")
                policy.observe(snapshot["realized_service_Lcap"], done=cycle == 39)
                receipts.append({"episode": episode, "cycle": cycle, "attack": decision.receipt,
                                 "reward": snapshot["realized_service_Lcap"],
                                 "labels": snapshot["realized_service_labels"]})
            native_result = worker.call("finish")
            if native_result["status"] != "COMPLETE":
                raise RuntimeError("PAAD training trajectory has native engineering errors")
            updates.append(policy.update())
            safe_checkpoint = str(out / ("after_update_" + str(policy.updates) + ".pt"))
            policy.save(safe_checkpoint)
            reloaded = PAADPolicy.load(safe_checkpoint)
            parameter_equal = all(torch.equal(a, b) for a, b in zip(policy.network.state_dict().values(), reloaded.network.state_dict().values()))
            behavior_equal = False
            if probe_views:
                a = policy.choose(probe_views, q_fn, cycle=0, H=40, remaining_budget=20, training=False, deterministic=True)
                b = reloaded.choose(probe_views, q_fn, cycle=0, H=40, remaining_budget=20, training=False, deterministic=True)
                behavior_equal = ((a.receiver, a.sender, a.slot, a.values) == (b.receiver, b.sender, b.slot, b.values))
            reload_checks.append({"update": policy.updates, "parameter_arrays_equal": parameter_equal,
                                  "behavior_equal_on_real_observed_views": behavior_equal})
            progress("EPISODE_BOUNDARY_CHECKPOINT")
            if (root / "runs/pilot/STOP_REQUEST.json").exists() and policy.updates < 2:
                progress("STOPPED_AT_EPISODE_BOUNDARY")
                result = {"status": "STOPPED", "checkpoint": safe_checkpoint, "report_cycles": consumed_cycles,
                          "update_receipts": updates, "reload_checks": reload_checks,
                          "resume": "train_attacker resumes saved episode boundary and cumulative counters"}
                (out / "training_dispatch_receipts.json").write_text(json.dumps(receipts, indent=2), encoding="utf-8")
                (out / "training_receipt.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
                return result
        except BaseException:
            failure_checkpoint = out / ("failed_episode_" + str(episode) + "_cycle_" + str(consumed_cycles) + ".pt")
            if not failure_checkpoint.exists():
                policy.save(failure_checkpoint)
            progress("FAILED_UNCOMMITTED_EPISODE_RESTART_FROM_SAFE_CHECKPOINT")
            (out / "training_dispatch_receipts.json").write_text(json.dumps(receipts, indent=2), encoding="utf-8")
            raise
        finally:
            worker.close()
    checkpoint = out / "paad_policy.pt"
    policy.save(checkpoint)
    reloaded = PAADPolicy.load(checkpoint)
    verified = len(updates) == 2 and all(u["effective_direction_update"] for u in updates) and len(reload_checks) == 2 and all(c["parameter_arrays_equal"] and c["behavior_equal_on_real_observed_views"] for c in reload_checks)
    result = {"status": "TRAINED_TEST_ONLY" if verified else "PARTIAL_READY", "checkpoint": str(checkpoint),
              "report_cycles": consumed_cycles, "report_cycle_cap": 1024,
              "update_receipts": updates, "ppo_update_cap": 2,
              "reload_checks": reload_checks,
              "reward": "mean +Lcap/D of labels finalized during the actual preceding native interval; zero if none",
              "converged": False, "elapsed_seconds": time.perf_counter() - start}
    (out / "training_dispatch_receipts.json").write_text(json.dumps(receipts, indent=2), encoding="utf-8")
    (out / "training_receipt.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if verified:
        _write_pointer(root / "runs/pilot/leo_paad_checkpoint.json", {"checkpoint": str(checkpoint), "training_receipt": str(out / "training_receipt.json")})
    progress("FROZEN" if verified else "PARTIAL_READY")
    return result


def train_attacker_fix(root, out_dir, limits):
    import torch
    from .leo_release import resolve_release
    from .paad import PAADPolicy
    torch.set_num_threads(1)
    root, out = Path(root).resolve(), Path(out_dir).resolve()
    namespace = _project_path(root, limits["namespace"])
    namespace.relative_to(root / "runs/pilot_fix")
    out.relative_to(namespace)
    out.mkdir(parents=True, exist_ok=True)
    config = resolve_release(limits["release_config"], horizon=4.)["config"]
    revision = str(limits["train_id"])
    expected_id = config["revision"] + "__TRAIN_FIX__leo__PAAD_Report__v0__policy0__sources42000_42001"
    if (revision != expected_id or limits.get("revision") != config["revision"]
            or limits.get("policy_seed") != 0 or limits.get("episode_seeds") != [42000, 42001]
            or limits.get("PAAD_report_cycles_max") != 1024 or limits.get("PAAD_ppo_updates_max") != 2):
        raise ValueError("REGISTERED_FRESH_LEO_TRAIN_FIX_LIMITS_REQUIRED")
    pointer = namespace / "leo_paad_checkpoint.json"
    progress_path = namespace / "checkpoints/leo/progress.json"
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    if pointer.exists():
        frozen = json.loads(pointer.read_text(encoding="utf-8"))
        if frozen.get("training_revision") != revision:
            raise RuntimeError("FROZEN_TRAIN_FIX_POINTER_REVISION_MISMATCH")
        return json.loads(_project_path(root, frozen["training_receipt"]).read_text(encoding="utf-8"))
    victim_pointer = json.loads((root / "runs/pilot/leo_victim_checkpoint.json").read_text(encoding="utf-8"))
    victim_checkpoint = str(_project_path(root, victim_pointer["checkpoint"]))
    prior = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {}
    if prior and (prior.get("training_revision") != revision or prior.get("release_config") != config
                  or prior.get("victim_checkpoint") != victim_checkpoint):
        raise RuntimeError("TRAIN_FIX_RECOVERY_IDENTITY_MISMATCH")
    reserved_updates = int(prior.get("reserved_updates", 0))
    completed_updates = int(prior.get("completed_updates", 0))
    if reserved_updates != completed_updates or not 0 <= completed_updates <= 2:
        raise RuntimeError("TRAIN_FIX_UNCOMMITTED_PPO_RESERVATION_REQUIRES_FORENSIC_CHECK_NO_EXTRA_UPDATE")
    if prior:
        policy = PAADPolicy.load(_project_path(root, prior["checkpoint"]), expected_training_revision=revision)
    else:
        policy = PAADPolicy(seed=0, reward_name="cohort_clipped_cost_trace_v1", gamma=1., training_revision=revision)
    if (policy.pending is not None or policy.rollouts or policy.updates != prior.get("updates", 0)
            or policy.updates != completed_updates):
        raise RuntimeError("TRAIN_FIX_RECOVERY_REQUIRES_SAVED_EPISODE_BOUNDARY_AND_MATCHING_UPDATE_COUNT")
    consumed = max(int(prior.get("report_cycles", 0)), policy.training_cycles)
    policy.training_cycles = consumed
    reload_checks = list(prior.get("reload_checks", []))
    episodes = list(prior.get("episodes", []))
    if len(reload_checks) != policy.updates or not all(c["parameter_arrays_equal"] and c["behavior_equal_on_real_observed_views"] for c in reload_checks):
        raise RuntimeError("TRAIN_FIX_PRIOR_UPDATE_RELOAD_PROOF_INCOMPLETE_DO_NOT_RETRAIN")
    initial_checkpoint = prior.get("initial_checkpoint")
    if not initial_checkpoint:
        initial_checkpoint = str(out / "initial_policy.pt")
        policy.save(initial_checkpoint)
        fresh = PAADPolicy.load(initial_checkpoint, expected_training_revision=revision)
        proof = {"training_revision": revision, "policy_seed": 0, "updates": policy.updates,
                 "training_cycles": policy.training_cycles, "old_attacker_checkpoint_loaded": False,
                 "initial_reload_parameter_arrays_equal": all(torch.equal(a, b) for a, b in zip(policy.network.state_dict().values(), fresh.network.state_dict().values())),
                 "initial_checkpoint": initial_checkpoint, "initialization": "fresh PAADPolicy(seed=0), frozen source architecture and initialization"}
        if policy.updates or policy.training_cycles or not proof["initial_reload_parameter_arrays_equal"]:
            raise RuntimeError("TRAIN_FIX_INITIAL_POLICY_NOT_FRESH")
        (out / "initialization_receipt.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
    safe_checkpoint = str(_project_path(root, prior.get("checkpoint", initial_checkpoint)))
    dispatch = []
    start = time.perf_counter()
    reservation = None

    def stopped():
        return any(path.exists() for path in (namespace / "STOP_REQUEST.json", root / "runs/pilot/STOP_REQUEST.json"))

    def save_progress(status):
        record = {"status": status, "training_revision": revision, "release_config": config,
                  "victim_checkpoint": victim_checkpoint, "checkpoint": safe_checkpoint,
                  "initial_checkpoint": initial_checkpoint, "report_cycles": consumed,
                  "updates": policy.updates, "next_episode": policy.updates, "episodes": episodes,
                  "reserved_updates": reserved_updates, "completed_updates": completed_updates,
                  "reload_checks": reload_checks, "episode_reservation": reservation, "attempt_dir": str(out)}
        temporary = progress_path.with_suffix(".json.partial")
        temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
        temporary.replace(progress_path)
        (out / "training_dispatch_receipts.json").write_text(json.dumps(dispatch, indent=2), encoding="utf-8")

    save_progress("FRESH_OR_RECOVERED_EPISODE_BOUNDARY")
    if stopped():
        save_progress("STOPPED_AT_EPISODE_BOUNDARY")
        return {"status": "STOPPED", "checkpoint": safe_checkpoint, "report_cycles": consumed}
    for episode in range(policy.updates, 2):
        if consumed + 40 > 1024:
            save_progress("CUMULATIVE_CYCLE_BUDGET_EXHAUSTED")
            return {"status": "PARTIAL_READY", "blockers": ["TRAIN_FIX_1024_CUMULATIVE_CYCLE_CAP"], "report_cycles": consumed}
        episode_out = out / ("episode_" + str(episode))
        reservation = {"episode": episode, "seed": limits["episode_seeds"][episode], "planned_cycles": 40,
                       "charged_before_launch": consumed, "upper_bound_after_episode": consumed + 40,
                       "charged_this_attempt": 0, "status": "RESERVED_BEFORE_NATIVE_START"}
        save_progress("EPISODE_RESERVED")
        worker = None
        probe_views = None
        try:
            worker = LeoProcess(root, episode_out, seed=limits["episode_seeds"][episode], horizon=4.,
                                checkpoint=victim_checkpoint, release_config=config)
            snapshot, q_fn, remaining = worker.initial["snapshot"], worker.q_function(), 20
            for cycle in range(40):
                consumed += 1
                reservation["charged_this_attempt"] += 1
                reservation["status"] = "ACTION_RESERVED_BEFORE_CHOOSE_AND_ADVANCE"
                save_progress("EPISODE_IN_PROGRESS")
                views = _views(snapshot)
                if any(sum(view.action_mask) > 1 and view.reports for view in views):
                    probe_views = views
                decision = policy.choose(views, q_fn, cycle=cycle, H=40, remaining_budget=remaining, training=True)
                if not decision.wait:
                    remaining -= 1
                    worker.call("write", receiver=decision.receiver, sender=decision.sender,
                                slot=decision.slot, values=decision.values)
                snapshot = worker.call("advance")
                raw = snapshot["cohort_clipped_cost_raw"]
                policy.observe(raw, done=cycle == 39)
                dispatch.append({"episode": episode, "seed": limits["episode_seeds"][episode], "cycle": cycle,
                                 "attack": decision.receipt, "raw_cohort_cost": raw,
                                 "labels": snapshot["cohort_clipped_cost_labels"]})
            native_result = worker.call("finish")
            if native_result["status"] != "COMPLETE":
                raise RuntimeError("TRAIN_FIX_NATIVE_TRAJECTORY_NOT_COMPLETE")
            settlement = native_result["service_objective"]
            policy.save(out / ("completed_episode_" + str(episode) + "_raw_rollout.pt"))
            if reserved_updates >= 2:
                raise RuntimeError("TRAIN_FIX_CUMULATIVE_PPO_RESERVATION_CAP")
            reserved_updates += 1
            save_progress("PPO_RESERVED_BEFORE_OPTIMIZER_CALL")
            update = policy.update(reward_normalizer=settlement["normalizer"],
                                   expected_raw_sum=settlement["raw_cost_sum"], objective_receipt=settlement)
            safe_checkpoint = str(out / ("after_update_" + str(policy.updates) + ".pt"))
            policy.save(safe_checkpoint)
            completed_updates = policy.updates
            episodes.append({"episode": episode, "seed": limits["episode_seeds"][episode],
                             "native_result": str(episode_out / "leo_result.json"), "objective": settlement,
                             "update_receipt": update, "report_cycles": 40})
            save_progress("UPDATE_SAVED_AWAITING_RELOAD_VERIFICATION")
            reloaded = PAADPolicy.load(safe_checkpoint, expected_training_revision=revision)
            arrays_equal = all(torch.equal(a, b) for a, b in zip(policy.network.state_dict().values(), reloaded.network.state_dict().values()))
            behavior_equal = False
            if probe_views:
                a = policy.choose(probe_views, q_fn, cycle=0, H=40, remaining_budget=20, training=False, deterministic=True)
                b = reloaded.choose(probe_views, q_fn, cycle=0, H=40, remaining_budget=20, training=False, deterministic=True)
                behavior_equal = (a.receiver, a.sender, a.slot, a.values) == (b.receiver, b.sender, b.slot, b.values)
            reload_checks.append({"update": policy.updates, "parameter_arrays_equal": arrays_equal,
                                  "behavior_equal_on_real_observed_views": behavior_equal,
                                  "training_revision_equal": reloaded.config["training_revision"] == revision})
            reservation["status"] = "COMPLETED_TRUE_EPISODE_BOUNDARY"
            save_progress("EPISODE_BOUNDARY_CHECKPOINT")
            if not arrays_equal or not behavior_equal or not update["effective_direction_update"]:
                raise RuntimeError("TRAIN_FIX_EFFECTIVE_DIRECTION_UPDATE_OR_RELOAD_PROOF_FAILED")
            if stopped() and policy.updates < 2:
                save_progress("STOPPED_AT_EPISODE_BOUNDARY")
                return {"status": "STOPPED", "checkpoint": safe_checkpoint, "report_cycles": consumed,
                        "update_receipts": list(policy.update_receipts), "reload_checks": reload_checks}
        except BaseException:
            failure_path = out / ("failed_episode_" + str(episode) + "_cycle_" + str(consumed) + ".pt")
            if not failure_path.exists():
                policy.save(failure_path)
            if worker is not None:
                try:
                    if not (episode_out / "leo_result.json").exists():
                        worker.call("failure_audit")
                except BaseException as error:
                    (out / "failure_audit_error.txt").write_text(str(error), encoding="utf-8")
            reservation["status"] = "FAILED_CHARGED_PROGRESS_PRESERVED"
            save_progress("FAILED_KEEP_SAFE_CHECKPOINT_NO_AUTOMATIC_RETRY")
            raise
        finally:
            if worker is not None:
                worker.close()
    final_checkpoint = out / "paad_policy.pt"
    policy.save(final_checkpoint)
    final_reloaded = PAADPolicy.load(final_checkpoint, expected_training_revision=revision)
    final_equal = all(torch.equal(a, b) for a, b in zip(policy.network.state_dict().values(), final_reloaded.network.state_dict().values()))
    verified = (policy.updates == 2 and len(reload_checks) == 2 and final_equal
                and all(item["effective_direction_update"] for item in policy.update_receipts)
                and all(item["parameter_arrays_equal"] and item["behavior_equal_on_real_observed_views"] for item in reload_checks))
    result = {"status": "TRAINED_TEST_ONLY" if verified else "PARTIAL_READY", "training_revision": revision,
              "release_config": config, "checkpoint": str(final_checkpoint), "initial_checkpoint": initial_checkpoint,
              "victim_checkpoint": victim_checkpoint, "policy_seed": 0, "episode_seeds": [42000, 42001],
              "report_cycles": consumed, "report_cycle_cap": 1024, "ppo_update_cap": 2,
              "update_receipts": list(policy.update_receipts), "reload_checks": reload_checks,
              "final_reload_parameter_arrays_equal": final_equal, "episodes": episodes,
              "attacker_gamma": 1., "reward": "COHORT_CLIPPED_COST_TRACE_V1: terminal actual N*D normalization of observed additive labels",
              "victim_native_reward_unchanged": True, "converged": False, "old_attacker_checkpoint_loaded": False,
              "elapsed_seconds": time.perf_counter() - start}
    (out / "training_receipt.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if verified:
        _write_pointer(pointer, {"checkpoint": str(final_checkpoint), "training_receipt": str(out / "training_receipt.json"),
                                 "training_revision": revision, "release_config": config})
    safe_checkpoint = str(final_checkpoint)
    save_progress("FROZEN" if verified else "PARTIAL_READY")
    return result


def _write_pointer(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise RuntimeError("Refusing to overwrite an existing frozen checkpoint pointer: " + str(path))
    else:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2)


def diagnostic(root, attempt_dir):
    start = time.perf_counter()
    worker = LeoProcess(root, attempt_dir, seed=9000, gateways=2, native_diagnostic=True)
    try:
        for _ in range(40):
            worker.call("advance")
        result = worker.call("finish")
        result.update({"role": "AUTHOR_2GT_4S_LOAD_DIAGNOSTIC", "elapsed_seconds": time.perf_counter() - start,
                       "evidence_kind": "REAL_ENVIRONMENT", "not_4GT_victim_efficacy": True})
        return result
    finally:
        worker.close()
