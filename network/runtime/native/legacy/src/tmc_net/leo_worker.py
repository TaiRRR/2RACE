from __future__ import annotations

import contextlib
import json
import os
import sys
import traceback

from .leo_passive import PassiveNativeEvidence, absolute_deadline, remaining_seconds, NativeRPCNeedsReview


def arm_parent_death():
    if sys.platform != 'linux':
        return
    import ctypes
    import signal
    expected = int(os.environ['TMC_LEO_PARENT_PID'])
    library = ctypes.CDLL(None, use_errno=True)
    if library.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'Cannot bind private TF worker lifetime')
    if os.getppid() != expected:
        raise RuntimeError('Owning backend exited before native worker handshake')


def peak_memory_receipt():
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        value = Counters()
        value.cb = ctypes.sizeof(value)
        ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), wintypes.DWORD]
        if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(value), value.cb):
            return {"available": False, "error": "GetProcessMemoryInfo failed"}
        return {"available": True, "pid": os.getpid(), "peak_working_set_bytes": value.PeakWorkingSetSize,
                "working_set_bytes_at_boundary": value.WorkingSetSize, "peak_pagefile_bytes": value.PeakPagefileUsage,
                "scope": "native child lifetime; sampled once at finish"}
    import resource
    return {"available": True, "pid": os.getpid(), "peak_working_set_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "scope": "native child lifetime Linux ru_maxrss; sampled once at finish"}


def main():
    arm_parent_death()
    native = None
    model_cache = {}
    episode_finished = False
    failed = False
    profile_first_period = False
    evidence = None
    deadline = absolute_deadline()
    if os.environ.get('TMC_LEO_EVIDENCE_OUTPUT'):
        evidence = PassiveNativeEvidence(os.environ['TMC_LEO_EVIDENCE_OUTPUT'],deadline=deadline)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                op = request.pop("op")
                supplied=request.pop('_deadline_monotonic',None)
                if supplied is not None:
                    supplied=absolute_deadline(supplied)
                    deadline=min(deadline,supplied) if deadline is not None else supplied
                remaining_seconds(deadline)
                if op in ('init','reset'):
                    if evidence is not None:evidence.close()
                    evidence=PassiveNativeEvidence(request['output'],deadline=deadline)
                if evidence is not None:
                    evidence.deadline=deadline; evidence.operation(op)
                if op == "hello":
                    result = {"worker_pid": os.getpid(), "initialized": native is not None,
                              "scope": "stdlib private-pipe identity handshake; no simulator initialization"}
                elif op in ("init", "reset"):
                    if op == "init" and native is not None:
                        raise RuntimeError("Use explicit reset after a completed compact episode")
                    if op == "reset" and (native is None or not native.compact or not episode_finished or failed):
                        raise RuntimeError("Reset requires a complete compact episode boundary")
                    if op == "reset":


                        import gc
                        native = None
                        sys.modules.pop('tmc_frozen_satellite_source', None)
                        gc.collect()
                    from .leo_gpu import configure_tensorflow
                    configure_tensorflow(request['root'])
                    from .leo_native import NativeLeo
                    profile_first_period = bool(request.pop("profile_native_first_period", False))
                    native = NativeLeo(model_cache=model_cache, passive=evidence, **request)
                    episode_finished = False
                    result = {"receipt": native.receipt, "snapshot": native.snapshot()}
                elif native is None:
                    raise RuntimeError("Initialize the native simulator first")
                elif op == "snapshot":
                    result = native.snapshot()
                elif op == "advance":
                    if profile_first_period and native.cycle == 0:
                        import cProfile
                        import pstats
                        profile = cProfile.Profile()
                        result = profile.runcall(native.advance)
                        profile.dump_stats(str(native.output / "native_first_period.prof"))
                        with (native.output / "native_first_period_profile.txt").open("w", encoding="utf-8") as stream:
                            stream.write("Actual first planned period only; no extra trajectory. Profiling changes wall-clock cost, not event time.\n")
                            pstats.Stats(profile, stream=stream).sort_stats("cumulative").print_stats(60)
                    else:
                        result = native.advance()
                    with (native.output / "completed_cycles.jsonl").open("a", encoding="utf-8") as log:
                        log.write(json.dumps({"cycle": native.cycle, "time": float(native.env.now),
                                              "routing_decisions": native.decisions, "generated": len(native.generated),
                                              "optimizer_updates": native.optimizer_updates,
                                              "context_counts": result.get("context_counts", {})}) + "\n")
                elif op == "write":
                    result = native.write(**request)
                elif op == "q":
                    result = native.q(**request)
                elif op == "vjp":
                    result = native.vjp(**request)
                elif op == "finish":
                    result = native.finish()
                    episode_finished = result["status"] == "COMPLETE"
                    result["resource_receipt"] = peak_memory_receipt()
                    if evidence is not None:result['passive_evidence_status']=evidence.status()
                    (native.output / "native_resource_receipt.json").write_text(json.dumps(result["resource_receipt"], indent=2), encoding="utf-8")
                elif op == "failure_audit":
                    result = native.failure_audit()
                elif op == "save_checkpoint":
                    result = native.save_checkpoint(**request)
                elif op == "rebind_model_checkpoint":
                    result = native.rebind_model_checkpoint(**request)
                elif op == "close":
                    result = {"closed": True}
                else:
                    raise ValueError("Unknown native worker command")
                remaining_seconds(deadline)
                if evidence is not None:evidence.finish_operation(status='COMPLETE')
            response = {"ok": True, "result": result, "worker_pid": os.getpid()}
        except BaseException as exc:
            failed = True
            response = {"ok": False, "error": type(exc).__name__ + ": " + str(exc), "traceback": traceback.format_exc(), "worker_pid": os.getpid()}
            response['needs_review']=isinstance(exc,TimeoutError) or bool(getattr(exc,'needs_review',False))
            if evidence is not None:evidence.finish_operation(status='ERROR',error=type(exc).__name__+': '+str(exc))
            if evidence is not None:response['passive_evidence_status']=evidence.status()
            if native is not None:
                response["consumed_progress"] = {"routing_decisions": native.decisions,
                                                "optimizer_updates": native.optimizer_updates,
                                                "report_cycles": native.cycle,
                                                "time": float(native.env.now)}
                if native.training and not response['needs_review']:
                    try:
                        remaining_seconds(deadline,maximum=None,reserve=15.)
                        with contextlib.redirect_stdout(sys.stderr):
                            response["failure_checkpoint"] = native.save_checkpoint(native.output / "failure_checkpoint")
                    except BaseException as save_error:
                        response["checkpoint_error"] = str(save_error)
        if native is not None:
            response['observed_costs'] = {
                'F': sum(b.forward_count for b in native.bridges.values()),
                'B': sum(b.backward_count for b in native.bridges.values()),
                'environment_steps': native.cycle, 'routing_decisions': native.decisions,
                'optimizer_updates': native.optimizer_updates,
                'unobserved_tail': None if response['ok'] else 'UNKNOWN_NOT_ZERO'}
        sys.stdout.write(json.dumps(response, allow_nan=False) + "\n")
        sys.stdout.flush()
        if response["ok"] and op == "close":
            break
        if response.get('needs_review'):
            break
    if evidence is not None:evidence.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
