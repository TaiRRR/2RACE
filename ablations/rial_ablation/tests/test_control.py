import contextlib
import fcntl
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
import control
from ablation.common import atomic, read


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.run = self.root / "runs" / "test"
        self.run.mkdir(parents=True)
        self.root_patch = mock.patch.object(control, "ROOT", self.root)
        self.run_patch = mock.patch.object(control, "RUN", self.run)
        self.root_patch.start()
        self.run_patch.start()

    def tearDown(self):
        self.run_patch.stop()
        self.root_patch.stop()
        self.temp.cleanup()

    def task(self, index=0):
        return {"task_id": "task_%d" % index, "alias": "TJ-S", "model_id": "model_0",
                "variant": "FULL", "eval_seed": 0, "episode_index": index, "horizon": 20}

    def commit(self, task):
        trace = self.run / "attempts" / task["task_id"] / "attempt_001" / "steps.jsonl.gz"
        trace.parent.mkdir(parents=True, exist_ok=True)
        trace.write_bytes(b"opaque test trajectory")
        result = {"status": "COMPLETE", "task": task, "steps_count": 20,
                  "trajectory": str(trace.relative_to(self.run)), "team_return": 0.5}
        atomic(self.run / "results" / (task["task_id"] + ".json"), result)
        return result

    def test_atomic_failure_preserves_previous_commit(self):
        path = self.run / "data.json"
        atomic(path, {"old": 1})
        with mock.patch("ablation.common.os.replace", side_effect=OSError("simulated interrupted rename")):
            with self.assertRaises(OSError):
                atomic(path, {"new": 2})
        self.assertEqual(read(path), {"old": 1})
        self.assertFalse(list(self.run.glob("*.tmp")))

    def test_resume_skips_only_exact_complete_commits(self):
        first, second = self.task(), self.task(1)
        result = self.commit(first)
        self.assertEqual(control.done_tasks([first, second]), {first["task_id"]})
        modified = dict(first, eval_seed=1)
        with self.assertRaises(ValueError):
            control.validate_commit(result, modified)
        (self.run / result["trajectory"]).unlink()
        with self.assertRaises(FileNotFoundError):
            control.done_tasks([first, second])

    def test_checkpoints_keep_three_without_pruning_results(self):
        first = self.task()
        self.commit(first)
        for count in range(7):
            control.checkpoint({"completed": count})
        paths = sorted((self.run / "checkpoints").glob("*.json"))
        self.assertEqual(len(paths), 3)
        self.assertEqual([read(p)["progress"]["completed"] for p in paths], [4, 5, 6])
        self.assertEqual(control.done_tasks([first]), {first["task_id"]})

    def test_gpu_binding_always_selects_physical_one(self):
        completed = subprocess.CompletedProcess([], 0, "0, GPU-zero, GPU0\n1, GPU-one, GPU1\n", "")
        with mock.patch.object(control.subprocess, "run", return_value=completed), mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):
            binding = control.gpu_binding()
            self.assertEqual(binding["physical_index"], 1)
            self.assertEqual(binding["physical_uuid"], "GPU-one")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0")

    def test_duplicate_start_does_not_spawn_second_coordinator(self):
        fd = os.open(self.run / "worker.lock", os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with mock.patch.object(control.subprocess, "Popen") as popen, contextlib.redirect_stdout(io.StringIO()):
                self.assertFalse(control.start())
            popen.assert_not_called()
        finally:
            os.close(fd)

    def test_inherited_lock_survives_parent_descriptor_close(self):
        path = self.run / "worker.lock"
        lock_fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pipe_read, pipe_write = os.pipe()
        child = subprocess.Popen(
            [sys.executable, "-c", "import os,sys; os.read(int(sys.argv[1]),1)", str(pipe_read)],
            pass_fds=(lock_fd, pipe_read))
        os.close(pipe_read)
        os.close(lock_fd)
        contender = os.open(path, os.O_RDWR)
        try:
            with self.assertRaises(BlockingIOError):
                fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.write(pipe_write, b"x")
            child.wait(timeout=10)
            fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(pipe_write)
            os.close(contender)
            if child.poll() is None:
                child.kill()
                child.wait()

    def test_worker_stop_commits_current_episode_and_leaves_next_pending(self):
        ts = [self.task(), self.task(1)]
        group_path = self.run / "group.json"
        atomic(group_path, {"key": "TJ-S__model_0__FULL", "tasks": ts,
                            "completed": 0, "total": 2, "by_benchmark": {}})
        runtime = types.ModuleType("ablation.runtime")
        runtime.load_runtime = lambda *args, **kwargs: object()
        evaluated = []

        def evaluate(runtime_obj, task, output_dir, progress_callback=None):
            evaluated.append(task["task_id"])
            progress_callback({"step": 0, "phase": "constructing"})
            result = self.commit(task)
            atomic(self.run / "STOP.json", {"reason": "test boundary stop"})
            return result

        runtime.evaluate = evaluate
        fd = os.open(self.run / "worker.lock", os.O_CREAT | os.O_RDWR, 0o600)
        with mock.patch.dict(sys.modules, {"ablation.runtime": runtime}), mock.patch.object(control.signal, "signal"):
            rc = control.worker(group_path, fd)
        self.assertEqual(rc, 0)
        self.assertEqual(evaluated, [ts[0]["task_id"]])
        self.assertEqual(control.done_tasks(ts), {ts[0]["task_id"]})
        self.assertEqual(read(self.run / "progress.json")["completed"], 1)

    def test_worker_failure_does_not_claim_completion(self):
        task = self.task()
        gp = self.run / "group.json"
        atomic(gp, {"key": "TJ-S__model_0__FULL", "tasks": [task],
                    "completed": 0, "total": 1, "by_benchmark": {}})
        runtime = types.ModuleType("ablation.runtime")
        runtime.load_runtime = lambda *args, **kwargs: object()
        runtime.evaluate = mock.Mock(side_effect=RuntimeError("intentional test failure"))
        fd = os.open(self.run / "worker.lock", os.O_CREAT | os.O_RDWR, 0o600)
        with mock.patch.dict(sys.modules, {"ablation.runtime": runtime}), mock.patch.object(control.signal, "signal"), contextlib.redirect_stderr(io.StringIO()):
            rc = control.worker(gp, fd)
        self.assertEqual(rc, 2)
        self.assertEqual(read(self.run / "progress.json")["status"], "FAILED")
        self.assertFalse((self.run / "results" / "task_0.json").exists())

    def test_partial_resume_runs_only_uncommitted_original_task(self):
        first, second = self.task(), self.task(1)
        second["random_plan"] = {"environment_seed": 714325}
        self.commit(first)
        runtime = types.ModuleType("ablation.runtime")
        runtime.load_runtime = lambda *args, **kwargs: object()
        evaluated = []

        def evaluate(runtime_obj, task, output_dir, progress_callback=None):
            evaluated.append(task)
            return self.commit(task)

        runtime.evaluate = evaluate
        fd = os.open(self.run / "worker.lock", os.O_CREAT | os.O_RDWR, 0o600)
        captured = []

        def spawn(args, **kwargs):
            captured.append(kwargs)
            group_path = args[args.index("--group") + 1]
            worker_fd = os.dup(fd)
            return types.SimpleNamespace(pid=os.getpid(), wait=lambda: control.worker(group_path, worker_fd))

        with mock.patch.dict(sys.modules, {"ablation.runtime": runtime}),\
             mock.patch.object(control, "get_tasks", return_value=[first, second]),\
             mock.patch.object(control, "gpu_binding", return_value={"physical_uuid": "GPU-one"}),\
             mock.patch.object(control, "export_results") as export,\
             mock.patch.object(control, "make_report"),\
             mock.patch.object(control.subprocess, "Popen", side_effect=spawn),\
             mock.patch.object(control.signal, "signal"):
            self.assertEqual(control.coordinator(fd), 0)
        self.assertEqual(evaluated, [second])
        self.assertEqual(captured[0]["env"]["CUDA_VISIBLE_DEVICES"], "GPU-one")
        self.assertEqual(control.done_tasks([first, second]), {"task_0", "task_1"})
        self.assertEqual(read(self.run / "progress.json")["status"], "COMPLETE")
        export.assert_called_once()

    def test_complete_resume_exports_without_model_load_or_gpu_probe(self):
        task = self.task()
        self.commit(task)
        fd = os.open(self.run / "worker.lock", os.O_CREAT | os.O_RDWR, 0o600)
        with mock.patch.object(control, "get_tasks", return_value=[task]),\
             mock.patch.object(control, "export_results") as export,\
             mock.patch.object(control, "gpu_binding") as gpu,\
             mock.patch.object(control, "make_report"),\
             mock.patch.object(control.signal, "signal"):
            self.assertEqual(control.coordinator(fd), 0)
        export.assert_called_once()
        gpu.assert_not_called()
        self.assertEqual(read(self.run / "progress.json")["status"], "COMPLETE")

    def test_result_zip_contains_commits_and_excludes_partial_attempts(self):
        import zipfile
        first = self.task()
        result = self.commit(first)
        partial = self.run / "attempts" / "unfinished" / "attempt_001" / "steps.jsonl.gz"
        partial.parent.mkdir(parents=True)
        partial.write_bytes(b"unfinished")
        exports = self.run / "exports"
        exports.mkdir()
        (exports / "PERFORMANCE_B050.csv").write_text("environment,variant,mean\n")
        report = self.root / "report.txt"
        report.write_text("technical report")
        with mock.patch.object(control, "export_results"), mock.patch.object(control, "make_report", return_value=report):
            archive = control.pack_results()
        with zipfile.ZipFile(archive) as z:
            self.assertIsNone(z.testzip())
            names = z.namelist()
            self.assertIn(str((self.run / "results" / (first["task_id"] + ".json")).relative_to(self.root)), names)
            self.assertIn(str((self.run / result["trajectory"]).relative_to(self.root)), names)
            self.assertIn(str((exports / "PERFORMANCE_B050.csv").relative_to(self.root)), names)
            self.assertNotIn(str(partial.relative_to(self.root)), names)

    def test_monitor_alt_screen_restored_on_ctrl_c(self):
        class Terminal(io.StringIO):
            def isatty(self):
                return True
        terminal = Terminal()
        with mock.patch.object(control.sys, "stdout", terminal),\
             mock.patch.object(control.time, "sleep", side_effect=KeyboardInterrupt):
            control.monitor()
        self.assertTrue(terminal.getvalue().startswith("\x1b[?1049h\x1b[?25l"))
        self.assertTrue(terminal.getvalue().endswith("\x1b[?25h\x1b[?1049l"))
        self.assertEqual(terminal.getvalue().count("2RACE RIAL TJ"), 1)


if __name__ == "__main__":
    unittest.main()
