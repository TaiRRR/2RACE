from __future__ import annotations

import argparse
from collections import Counter, OrderedDict
import fcntl
import gzip
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import zipfile
import tempfile
import time
import traceback

from ablation.common import atomic, read, utc

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "RIAL_TJ_ABLATION_B050_5SEED_R1"
REVISION = "2RACE_RIAL_TJ_ABLATION_B050_R1"
ACTIVE_STATUSES = {"STARTING", "RUNNING", "STOP_REQUESTED", "EXPORTING"}


def get_tasks():
    from ablation.plan import tasks
    ts = tasks()
    ids = [t["task_id"] for t in ts]
    if len(ids) != len(set(ids)):
        raise ValueError("The registered task plan contains duplicate task IDs.")
    return ts


def get_spec():
    from ablation.plan import spec
    return spec()


def proc_identity(pid):
    try:
        pid = int(pid)
        if pid <= 0:
            return None
        text = (Path("/proc") / str(pid) / "stat").read_text()
        fields = text[text.rfind(")") + 2:].split()
        return {"pid": pid, "start_ticks": fields[19], "state": fields[0],
                "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip()}
    except (OSError, ValueError, IndexError, TypeError):
        return None


def identity_live(identity):
    if not isinstance(identity, dict):
        return False
    current = proc_identity(identity.get("pid"))
    return bool(current and current["state"] not in ("Z", "X") and
                all(current.get(k) == identity.get(k) for k in ("pid", "start_ticks", "boot_id")))


def read_optional(path, default=None):
    try:
        return read(path)
    except (OSError, json.JSONDecodeError):
        return {} if default is None else default


def alive():
    owner = read_optional(RUN / "owner.json")
    launch = read_optional(RUN / "launch.json")
    return (identity_live(owner.get("coordinator")) or identity_live(owner.get("child"))
            or identity_live(launch.get("coordinator")))


def update_progress(**fields):
    if fields.get("status") == "RUNNING" and (RUN / "STOP.json").exists():
        fields["status"] = "STOP_REQUESTED"
    progress = read_optional(RUN / "progress.json")
    progress.update(fields)
    progress["updated_utc"] = utc()
    atomic(RUN / "progress.json", progress)
    return progress


def checkpoint(progress):
    directory = RUN / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    atomic(directory / ("progress_%020d.json" % time.time_ns()),
           {"revision": REVISION, "created_utc": utc(), "progress": progress,
            "authority": "run/results/*.json; unfinished episode restarts from its registered seed"})
    checkpoints = sorted(directory.glob("progress_*.json"))
    for old in checkpoints[:-3]:
        old.unlink()


def validate_commit(result, task):
    if result.get("status") != "COMPLETE" or result.get("task") != task:
        raise ValueError("Saved result identity differs from the registered task: " + task["task_id"])
    relative = result.get("trajectory")
    if not isinstance(relative, str):
        raise ValueError("Saved result has no committed trajectory: " + task["task_id"])
    trace = (RUN / relative).resolve()
    try:
        trace.relative_to(RUN.resolve())
    except ValueError:
        raise ValueError("Saved trajectory is outside this run: " + task["task_id"])
    if not trace.is_file():
        raise FileNotFoundError("Saved trajectory is missing: " + str(trace))
    if not isinstance(result.get("steps_count"), int) or result["steps_count"] <= 0:
        raise ValueError("Saved episode is incomplete: " + task["task_id"])


def done_tasks(ts):
    done = set()
    for task in ts:
        path = RUN / "results" / (task["task_id"] + ".json")
        if path.exists():
            validate_commit(read(path), task)
            done.add(task["task_id"])
    return done


def gpu_binding():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=20)
    rows = [line.split(",", 2) for line in result.stdout.splitlines() if line.strip()]
    row = next((x for x in rows if len(x) == 3 and x[0].strip() == "1"), None)
    if row is None or not row[1].strip().startswith("GPU-"):
        raise RuntimeError("找不到物理 GPU1；本任务不会回退到 GPU0 或 CPU。")
    return {"physical_index": 1, "physical_uuid": row[1].strip(),
            "name": row[2].strip(), "process_device": "cuda:0", "recorded_utc": utc(),
            "shared_gpu_allowed": True}


def bind_plan(ts):
    RUN.mkdir(parents=True, exist_ok=True)
    spec = {"controller_revision": REVISION, "scientific_plan": get_spec(), "total_tasks": len(ts)}
    path = RUN / "run_spec.json"
    if path.exists():
        if read(path) != spec:
            raise ValueError("运行配置与已有结果不同；请保留原运行目录，不要覆盖其配置。")
    else:
        atomic(path, spec)
    manifest = RUN / "TASKS.jsonl.gz"
    if not manifest.exists():
        tmp = manifest.with_name(manifest.name + ".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=3) as stream:
            for task in ts:
                stream.write(json.dumps(task, ensure_ascii=False, allow_nan=False,
                                        separators=(",", ":")) + "\n")
        with tmp.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(tmp, manifest)


def export_results(ts=None):
    from ablation.exporter import export_results as export
    ts = get_tasks() if ts is None else ts
    return export(ROOT, RUN, ts)


def record_error(exc, scope, **context):
    record = {"scope": scope, "type": type(exc).__name__, "message": str(exc),
              "traceback": traceback.format_exc(), "utc": utc(), **context}
    atomic(RUN / "last_error.json", record)
    progress = update_progress(status="FAILED", error=record)
    checkpoint(progress)
    return record


def group_key(task):
    return "__".join(str(task[k]) for k in ("alias", "model_id", "variant"))


def coordinator(inherited_fd):
    if inherited_fd is None:
        raise ValueError("The coordinator must be started through START.sh / RESUME.sh.")
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    def request_stop(*_):
        atomic(RUN / "STOP.json", {"requested_utc": utc(), "reason": "coordinator_signal"})

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        ts = get_tasks()
        done = done_tasks(ts)
        per_benchmark = Counter(t["alias"] for t in ts if t["task_id"] in done)
        atomic(RUN / "owner.json", {"coordinator": proc_identity(os.getpid()), "child": None})
        update_progress(status="STARTING", completed=len(done), total=len(ts),
                        by_benchmark=dict(per_benchmark), current=None, step=0, error=None)
        if len(done) == len(ts):
            update_progress(status="EXPORTING")
            export_results(ts)
            checkpoint(update_progress(status="COMPLETE", current=None))
            make_report()
            return 0
        device = gpu_binding()
        atomic(RUN / "device.json", device)
        environment = dict(os.environ)
        environment.update(CUDA_VISIBLE_DEVICES=device["physical_uuid"],
                           RACE_EXPECTED_GPU_UUID=device["physical_uuid"],
                           OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                           CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONUNBUFFERED="1",
                           PYTHONDONTWRITEBYTECODE="1", PYTHONPATH="")
        groups = OrderedDict()
        for task in ts:
            groups.setdefault(group_key(task), []).append(task)
        for key, group in groups.items():
            if (RUN / "STOP.json").exists():
                checkpoint(update_progress(status="STOPPED", current=None))
                export_results(ts)
                make_report()
                return 0
            pending = [t for t in group if t["task_id"] not in done]
            if not pending:
                continue
            payload = {"key": key, "tasks": pending, "completed": len(done), "total": len(ts),
                       "by_benchmark": dict(per_benchmark), "device": device}
            group_path = RUN / "groups" / (key + ".json")
            atomic(group_path, payload)
            update_progress(status="RUNNING", current=pending[0], step=0,
                            completed=len(done), total=len(ts), phase="loading_runtime", error=None)
            started = utc()
            child = subprocess.Popen(
                [sys.executable, "-B", str(ROOT / "control.py"), "_worker",
                 "--group", str(group_path), "--lock-fd", str(inherited_fd)],
                cwd=ROOT, env=environment, stdin=subprocess.DEVNULL, pass_fds=(inherited_fd,))
            atomic(RUN / "owner.json", {"coordinator": proc_identity(os.getpid()),
                                        "child": proc_identity(child.pid)})
            return_code = child.wait()
            atomic(RUN / "owner.json", {"coordinator": proc_identity(os.getpid()), "child": None})
            for task in pending:
                path = RUN / "results" / (task["task_id"] + ".json")
                if path.exists():
                    validate_commit(read(path), task)
                    if task["task_id"] not in done:
                        done.add(task["task_id"])
                        per_benchmark[task["alias"]] += 1
            progress = update_progress(completed=len(done), by_benchmark=dict(per_benchmark))
            checkpoint(progress)
            if return_code:
                error = read_optional(RUN / "last_error.json")
                if error.get("utc", "") < started or error.get("group") != key:
                    error = {"scope": "worker_exit", "message": "工作进程退出，退出码 %s；请查看 launcher.log。" % return_code,
                             "exit_code": return_code, "group": key, "utc": utc()}
                    atomic(RUN / "last_error.json", error)
                checkpoint(update_progress(status="FAILED", error=error))
                try:
                    export_results(ts)
                except Exception:
                    traceback.print_exc()
                make_report()
                return return_code if return_code > 0 else 2
        update_progress(status="EXPORTING", completed=len(done), current=None)
        export_results(ts)
        status = "COMPLETE" if len(done) == len(ts) else "STOPPED"
        checkpoint(update_progress(status=status, completed=len(done), current=None, step=0))
        make_report()
        return 0
    except BaseException as exc:
        traceback.print_exc()
        record_error(exc, "coordinator")
        try:
            export_results()
        except Exception:
            traceback.print_exc()
        try:
            make_report()
        except Exception:
            traceback.print_exc()
        return 2
    finally:
        try:
            os.close(inherited_fd)
        except OSError:
            pass


def worker(group_file, inherited_fd):
    if not group_file or inherited_fd is None:
        raise ValueError("A worker needs its registered group and inherited lock.")

    os.fstat(inherited_fd)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    def request_stop(*_):
        atomic(RUN / "STOP.json", {"requested_utc": utc(), "reason": "worker_signal"})

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    group = read(group_file)
    ts = group["tasks"]
    completed = int(group["completed"])
    per_benchmark = Counter(group["by_benchmark"])
    current = ts[0]
    try:
        from ablation.runtime import load_runtime, evaluate
        runtime = load_runtime(ROOT, current["alias"], current["model_id"], current["variant"], device="cuda:0")
        last_update = 0.0

        def progress_callback(payload):
            nonlocal last_update
            now = time.monotonic()
            if now - last_update >= 1.0 or payload.get("step", 0) == 0 or payload.get("phase") == "committed":
                update_progress(status="RUNNING", current=current, completed=completed,
                                total=group["total"], by_benchmark=dict(per_benchmark),
                                step=payload.get("step", 0), phase=payload.get("phase"),
                                episode_seconds=payload.get("elapsed_seconds"), error=None)
                last_update = now

        for task in ts:
            if (RUN / "STOP.json").exists():
                break
            current = task
            update_progress(status="RUNNING", current=task, completed=completed,
                            total=group["total"], step=0, phase="starting_episode", error=None)
            result = evaluate(runtime, task, RUN, progress_callback=progress_callback)
            validate_commit(result, task)
            completed += 1
            per_benchmark[task["alias"]] += 1
            checkpoint(update_progress(status="RUNNING", current=task, completed=completed,
                                       total=group["total"], by_benchmark=dict(per_benchmark),
                                       step=result["steps_count"], phase="episode_committed"))
        return 0
    except BaseException as exc:
        traceback.print_exc()
        record_error(exc, "worker", group=group["key"], task_id=current.get("task_id"))
        return 2
    finally:
        try:
            os.close(inherited_fd)
        except OSError:
            pass


def start():
    RUN.mkdir(parents=True, exist_ok=True)
    fd = os.open(RUN / "worker.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        print("本次实验进程仍持有运行锁；接回监控，不重复启动。", flush=True)
        return False
    try:
        ts = get_tasks()
        bind_plan(ts)
        if (RUN / "STOP.json").exists():
            history = RUN / "stop_history"
            history.mkdir(exist_ok=True)
            os.replace(RUN / "STOP.json", history / (str(time.time_ns()) + ".json"))
        update_progress(status="STARTING", total=len(ts), error=None)
        with (RUN / "launcher.log").open("ab", buffering=0) as log:
            child = subprocess.Popen(
                [sys.executable, "-B", str(ROOT / "control.py"), "_coordinator", "--lock-fd", str(fd)],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                start_new_session=True, pass_fds=(fd,))


        atomic(RUN / "launch.json", {"coordinator": proc_identity(child.pid), "utc": utc()})
        print("已启动/恢复补充实验。协调器 PID=%s；仅使用物理 GPU1。" % child.pid, flush=True)
        print("已完成回合自动跳过；中断回合使用原种子重新开始。", flush=True)
        print("日志：" + str(RUN / "launcher.log"), flush=True)
        return True
    finally:
        os.close(fd)


def crop(text, width):
    import unicodedata
    used = 0
    output = []
    for character in str(text):
        size = 2 if unicodedata.east_asian_width(character) in ("F", "W") else 1
        if used + size > max(width - 1, 1):
            break
        output.append(character)
        used += size
    return "".join(output)


def monitor(once=False):
    interactive = sys.stdout.isatty() and not once
    if interactive:
        sys.stdout.write("\033[?1049h\033[?25l")
        sys.stdout.flush()
    try:
        while True:
            progress = read_optional(RUN / "progress.json")
            current = progress.get("current") or {}
            completed = progress.get("completed", 0)
            total = progress.get("total", 3000)
            status = progress.get("status", "尚未启动")
            if status in ACTIVE_STATUSES and not alive():
                status = "进程已结束；请查看报告后续跑"
            status_text = {"STARTING": "正在加载", "RUNNING": "运行中", "STOPPED": "已停止，可续跑",
                           "COMPLETE": "全部完成", "FAILED": "运行失败", "EXPORTING": "正在汇总",
                           "STOP_REQUESTED": "等待当前回合保存"}.get(status, status)
            constructing = bool(current) and progress.get("phase") != "episode_committed"
            episode = min(completed + int(constructing and completed < total), total)
            lines = ["2RACE RIAL TJ 消融｜箱值 0.5｜物理 GPU1｜" + status_text,
                     "当前回合：%s/%s　已完成：%s" % (episode, total, completed),
                     "当前步骤：%s/%s" % (progress.get("step", 0), current.get("horizon", "—"))]
            if current:
                lines.append("%s｜%s｜%s｜评估 seed %s｜本组回合 %s/50" % (
                    current.get("alias", "—"), current.get("variant", "—"), current.get("model_id", "—"),
                    current.get("eval_seed", "—"), int(current.get("episode_index", -1)) + 1))
            if progress.get("error"):
                error = progress["error"]
                lines.append("错误：" + str(error.get("message", error)))
                lines.append("执行 bash REPORT.sh 生成可上传的诊断 TXT。")
            lines.append("每 5 秒原地刷新；Ctrl+C 仅退出监控，实验继续。")
            dimensions = shutil.get_terminal_size((110, 24))
            content = "\n".join(crop(line, dimensions.columns) for line in lines[:max(dimensions.lines-1, 1)]) + "\n"
            if interactive:
                sys.stdout.write("\033[2J\033[H" + content)
                sys.stdout.flush()
            else:
                print(content, end="")
            if once or not interactive:
                return
            time.sleep(5)
    except KeyboardInterrupt:
        return
    finally:
        if interactive:
            sys.stdout.write("\033[?25h\033[?1049l")
            sys.stdout.flush()


def stop():
    if not RUN.exists():
        print("本次实验尚未启动。")
        return
    atomic(RUN / "STOP.json", {"requested_utc": utc(), "reason": "user_boundary_stop"})
    if alive():
        update_progress(status="STOP_REQUESTED")
    print("已请求在当前回合完整保存后停止；不会终止其他实验。")


def make_report():
    directory = ROOT / "reports"
    directory.mkdir(exist_ok=True)
    path = directory / ("RIAL_TJ_ABLATION_DIAGNOSTIC_%s.txt" % time.strftime("%Y%m%d_%H%M%S", time.gmtime()))
    progress = read_optional(RUN / "progress.json")
    lines = ["2RACE RIAL TJ 补充实验诊断报告", "生成时间 UTC：" + utc(), "程序目录：" + str(ROOT),
             "结果目录：" + str(RUN), "当前 Python：" + sys.executable,
             "Python 版本：" + sys.version.replace("\n", " "),
             "现存结果文件数：" + str(sum(1 for _ in (RUN / "results").glob("*.json"))),
             "进程存活：" + str(alive()), ""]
    for title, data in [("运行状态", progress), ("进程身份", read_optional(RUN / "owner.json")),
                        ("启动记录", read_optional(RUN / "launch.json")),
                        ("GPU 绑定", read_optional(RUN / "device.json")),
                        ("最近错误", read_optional(RUN / "last_error.json")),
                        ("运行配置", read_optional(RUN / "run_spec.json"))]:
        lines.extend([title, json.dumps(data, ensure_ascii=False, indent=2), ""])
    lines.append("当前解释器依赖可发现性（无训练、无模型加载）：")
    for name in ("numpy", "torch", "gymnasium", "pettingzoo", "pygame"):
        try:
            found = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            found = False
        lines.append("%s: %s" % (name, found))
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.total", "--format=csv,noheader"],
                             text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=15)
        lines.extend(["", "GPU 信息（只读）：", gpu.stdout.strip()])
    except (OSError, subprocess.SubprocessError) as exc:
        lines.extend(["", "GPU 信息读取失败：" + repr(exc)])
    log = RUN / "launcher.log"
    if log.exists():

        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 48 * 1024))
            tail = stream.read().decode("utf-8", errors="replace")
        lines.extend(["", "launcher.log 最近 160 行：", "\n".join(tail.splitlines()[-160:])])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("诊断报告：" + str(path), flush=True)
    return path


def pack_results():
    if not RUN.is_dir():
        raise FileNotFoundError("尚未创建本次运行目录；请先启动实验。")

    export_results()
    report = make_report()
    destination = ROOT / "packages"
    destination.mkdir(exist_ok=True)
    name = "2RACE_RIAL_TJ_ABLATION_B050_RESULTS.zip"
    final = destination / name
    tmp = destination / (name + ".tmp")
    snapshot = {"created_utc": utc(), "run_active_at_pack_start": alive(), "run": str(RUN),
                "scope": "committed results and their referenced trajectories; logs and configuration",
                "source_models_included": False}
    atomic(RUN / "PACK_SNAPSHOT.json", snapshot)
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:

        committed = []
        for path in sorted((RUN / "results").glob("*.json")):
            result = read(path)
            task = result.get("task")
            if not isinstance(task, dict):
                raise ValueError("Result is missing its task: " + str(path))
            validate_commit(result, task)
            committed.append((path, result))
        retained_attempts = set()
        for path, result in committed:
            archive.write(path, arcname=str(path.relative_to(ROOT)))
            trajectory = RUN / result["trajectory"]
            attempt = trajectory.parent
            if attempt in retained_attempts:
                continue
            retained_attempts.add(attempt)
            for child in sorted(attempt.rglob("*")):
                if child.is_file() and not child.name.endswith(".tmp"):
                    archive.write(child, arcname=str(child.relative_to(ROOT)),
                                  compress_type=zipfile.ZIP_STORED if child.suffix == ".gz" else zipfile.ZIP_DEFLATED)
        for path in sorted(RUN.rglob("*")):
            if not path.is_file() or path.name.endswith(".tmp") or path.name == "worker.lock":
                continue
            relative = path.relative_to(RUN)
            if relative.parts[0] in ("results", "attempts"):
                continue
            try:
                archive.write(path, arcname=str(path.relative_to(ROOT)))
            except FileNotFoundError:

                if relative.parts[0] != "checkpoints":
                    raise
        archive.write(report, arcname=str(report.relative_to(ROOT)))
        for name in ("README_CN.md", "EXPERIMENT_PLAN.json", "VALIDATION_REPORT.json", "ENVIRONMENT_LOCK.json"):
            path = ROOT / name
            if path.is_file():
                archive.write(path, arcname=name)
        for path in [ROOT / "control.py", *(ROOT / "ablation").glob("*.py")]:
            if path.is_file():
                archive.write(path, arcname=str(path.relative_to(ROOT)))
    os.replace(tmp, final)
    print("结果压缩包：" + str(final), flush=True)
    return final


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("start", "resume", "monitor", "stop", "export", "pack", "report", "_coordinator", "_worker"))
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--no-monitor", action="store_true")
    parser.add_argument("--lock-fd", type=int)
    parser.add_argument("--group")
    args = parser.parse_args(argv)
    if args.command in ("start", "resume"):
        start()
        if not args.no_monitor:
            monitor(args.once)
    elif args.command == "monitor":
        monitor(args.once)
    elif args.command == "stop":
        stop()
    elif args.command == "export":
        export_results()
    elif args.command == "pack":
        pack_results()
    elif args.command == "report":
        make_report()
    elif args.command == "_coordinator":
        return coordinator(args.lock_fd)
    elif args.command == "_worker":
        return worker(args.group, args.lock_fd)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("%s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        try:
            record_error(exc, "command")
            make_report()
        except Exception:
            traceback.print_exc()
        raise SystemExit(2)
