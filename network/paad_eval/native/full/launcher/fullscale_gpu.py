from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform

INSTALL_RELATIVE = "provenance/FULLSCALE_R7_INSTALL.json"
QUALIFICATION_RELATIVE = "provenance/FULLSCALE_R8_GPU_QUALIFICATION.json"
SCHEMA = "TMC_FULLSCALE_GPU_QUALIFICATION_R8"
ENGINEERING_REVISION = "RTX3090_SERVER_FULLSCALE_HANDOFF_R8"
PROTOCOL_REVISION = "RTX3090_SERVER_ORIGINAL_FULLSCALE_R7"
GPU_REVISION = "RTX3090_SERVER_LEO_GPU_FIX3_R1"
GPU_EXECUTION = "KERAS213_CACHED_NATIVE_TRAIN_STEP_GPU1_FIX3_R1"
GPU_UUID = "GPU-aa3761de-1751-2b49-3b23-51e13de1268d"
CORE_SOURCES = ("handoff_full_runtime.py", "boundary_handoff.py", "launcher/fullscale_coordinator.py", "launcher/fullscale_gpu.py", "launcher/engineering.py", "tools/qualify_fullscale_gpu.py",
                "src/tmc_net/leo_gpu.py", "src/tmc_net/leo_train_fast.py", "src/tmc_net/leo_tf.py",
                "src/tmc_net/paad.py", "src/tmc_net/attacks.py", "tools/setup_leo_gpu.py",
                "tools/gpu_wheel_pins.json")
REQUIRED_CHECKS = {
    "tensorflow": {"actual_gpu_placement", "fp32_tf32_off", "growth_enabled", "isolated_cuda118_cudnn86",
                   "actual_train_step", "forty_updates", "optimizer_slots", "actions_exact", "q_values", "input_vjp",
                   "own_synthetic_h5_cpu_to_gpu", "reload_next_update", "first_global_generator_checkpoint_api"},
    "torch": {"actual_gpu_placement", "fp32_tf32_off", "actual_paad_director", "fixed_data_adam_updates",
              "optimizer_slots", "distributions", "actions_exact", "empty_state", "forced_wait", "encoder_input_vjp",
              "in_memory_cpu_state_to_gpu", "restored_next_update"},
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path, limit=8 * 1024 * 1024):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError("Expected bounded regular metadata: " + str(path))
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Expected JSON object: " + str(path))
    return value


def _path(root, relative):
    root = Path(root).resolve(strict=True)
    if (not isinstance(relative, str) or not relative or "\\" in relative or ":" in relative
            or Path(relative).is_absolute() or any(part in ("", ".", "..") for part in relative.split("/"))):
        raise ValueError("Expected safe root-relative source path")
    candidate = root
    for part in relative.split("/"):
        candidate = candidate / part
        if candidate.is_symlink():
            raise ValueError("Source/receipt symlink is not accepted: " + str(candidate))
    candidate.resolve().relative_to(root)
    return candidate


def is_fullscale(root):
    return (Path(root) / INSTALL_RELATIVE).exists()


def installation(root):
    root = Path(root).resolve(strict=True)
    record = _read(_path(root, INSTALL_RELATIVE))
    required = dict(schema="FULLSCALE_R8_INSTALL_V1", status="INSTALLED", full_root=str(root),
                    protocol_revision=PROTOCOL_REVISION, engineering_revision=ENGINEERING_REVISION)
    if any(record.get(key) != value for key, value in required.items()):
        raise RuntimeError("FULLSCALE_INSTALL_IDENTITY_MISMATCH")
    legacy = record.get("legacy_root")
    if not isinstance(legacy, str) or not Path(legacy).is_absolute() or Path(legacy).resolve(strict=True) == root:
        raise RuntimeError("Independent fullscale root and explicit legacy environment root required")
    if str(Path(legacy).resolve(strict=True)) != legacy:
        raise RuntimeError("Legacy environment root must be an explicit canonical path")
    run_id = record.get("legacy_run_id")
    if not isinstance(run_id, str) or Path(run_id).name != run_id or run_id in ("", ".", ".."):
        raise RuntimeError("Frozen legacy run identity required")
    digest = record.get("payload_manifest_sha256")
    if not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise RuntimeError("Fullscale payload digest missing")
    return record


def source_binding(root):
    root = Path(root).resolve(strict=True)
    record = installation(root)
    rows = record.get("source_files")
    if not isinstance(rows, list) or not 1 <= len(rows) <= 4096:
        raise RuntimeError("Complete finite installed source manifest required")
    files = {}
    for row in rows:
        if not isinstance(row, dict):
            raise RuntimeError("Malformed source manifest row")
        name = row.get("path")
        top_level_code = (isinstance(name, str) and "/" not in name
                          and Path(name).suffix in (".py", ".sh", ".json", ".toml", ".ini", ".cfg"))
        if (not isinstance(name, str) or name in files
                or not (top_level_code or name.startswith(("src/", "launcher/", "suites/", "tools/", "scripts/", "vendor/", "deploy/", "tests/", "patch_tools/", "configs/")))):
            raise RuntimeError("Invalid or duplicate code/configuration source path")
        path = _path(root, name)
        expected = {"bytes": row.get("bytes"), "sha256": row.get("sha256")}
        if (not path.is_file() or path.stat().st_size > 16 * 1024 * 1024
                or type(expected["bytes"]) is not int or expected["bytes"] < 0
                or path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]):
            raise RuntimeError("FULLSCALE_SOURCE_CHANGED: " + name)
        files[name] = expected
    if any(name not in files for name in CORE_SOURCES):
        raise RuntimeError("GPU numerical kernels/tools are absent from the fullscale source manifest")
    from handoff_full_runtime import require_handoff
    handoff = require_handoff(root)
    return dict(stopped_boundary_handoff=handoff, install_receipt=INSTALL_RELATIVE, install_receipt_sha256=sha256(root / INSTALL_RELATIVE),
                payload_manifest_sha256=record["payload_manifest_sha256"], files=files,
                full_root=str(root), legacy_root=record["legacy_root"], engineering_revision=ENGINEERING_REVISION)


def environment_root(root):
    return Path(installation(root)["legacy_root"])


def runtime_python(root, framework="torch"):
    if framework not in ("torch", "tensorflow", "cpu_reader"):
        raise ValueError("Expected torch, tensorflow or cpu_reader framework")
    name = {"torch": "edge", "tensorflow": "leo_gpu", "cpu_reader": "leo"}[framework]
    return environment_root(root) / ".venvs" / name / "bin/python"


def runtime_environment(root, framework="torch", base_env=None, runtime_dir=None,
                        require_gpu_qualification=True):
    root = Path(root).resolve(strict=True)
    if require_gpu_qualification:
        require_qualification(root)
    from tools.setup_leo_gpu import build_runtime_environment
    legacy = environment_root(root)


    env = build_runtime_environment(legacy, framework=framework, base_env=base_env)
    env.update(TMC_LEO_GPU_REVISION=GPU_REVISION, TMC_PROJECT_ROOT=str(root),
               TMC_FULLSCALE_ENGINEERING_REVISION=ENGINEERING_REVISION,
               TMC_FULLSCALE_ENVIRONMENT_ROOT=str(legacy),
               PYTHONPATH=str(root / "src") + os.pathsep + str(root))
    if runtime_dir is not None:
        directory = Path(runtime_dir).absolute()
        relative = directory.relative_to(root).as_posix()
        checked = _path(root, relative)
        if not checked.is_dir():
            raise ValueError("Existing fullscale runtime directory required")
        for name in ("keras", "tmp", "cuda_cache"):
            if not _path(root, relative + "/" + name).is_dir():
                raise ValueError("Existing fullscale runtime subdirectory required")
        env.update(KERAS_HOME=str(directory / "keras"), TMPDIR=str(directory / "tmp"),
                   TMP=str(directory / "tmp"), TEMP=str(directory / "tmp"), CUDA_CACHE_PATH=str(directory / "cuda_cache"))
    return env


def _check_worker(root, report, framework, expected_updates, binding, tolerances):
    worker = report.get("workers", {}).get(framework, {})
    prefix = environment_root(root) / ".venvs" / ("leo_gpu" if framework == "tensorflow" else "edge")
    checks = worker.get("checks", {})
    required = dict(schema=SCHEMA, status="PASS", framework=framework, installed_root=str(root),
                    environment_root=str(environment_root(root)), hostname=platform.node(), gpu_uuid=GPU_UUID,
                    python_prefix=str(prefix), python_executable=str(prefix / "bin/python"),
                    worker_returncode=0, worker_timeout=False, actual_synthetic_optimizer_updates=expected_updates,
                    predeclared_max_synthetic_optimizer_updates=expected_updates,
                    native_episodes=0, experiment_optimizer_updates=0,
                    source_install_sha256=binding["install_receipt_sha256"],
                    source_tool_sha256=binding["files"]["tools/qualify_fullscale_gpu.py"]["sha256"],
                    qualification_run_id=report.get("qualification_run_id"))
    if (any(worker.get(key) != value or type(worker.get(key)) is not type(value) for key, value in required.items())
            or worker.get("predeclared_tolerances") != tolerances
            or not REQUIRED_CHECKS[framework].issubset(checks) or not all(value is True for value in checks.values())
            or checks.get("actual_gpu_placement") is not True):
        raise RuntimeError("FULLSCALE_GPU_FRAMEWORK_EVIDENCE_INVALID: " + framework)
    output = _path(root, worker.get("output_path"))
    if not str(worker["output_path"]).startswith("setup_logs/") or sha256(output) != worker.get("worker_receipt_sha256"):
        raise RuntimeError("FULLSCALE_GPU_WORKER_RECEIPT_CHANGED: " + framework)
    raw = _read(output)
    if any(raw.get(key) != worker.get(key) for key in required if key not in ("worker_returncode", "worker_timeout")):
        raise RuntimeError("FULLSCALE_GPU_WORKER_REPORT_UNBOUND: " + framework)
    if raw.get("checks") != checks or raw.get("predeclared_tolerances") != tolerances:
        raise RuntimeError("FULLSCALE_GPU_WORKER_CHECKS_CHANGED: " + framework)
    from tools.qualify_fullscale_gpu import GPU_BINDING_FIELDS
    if any(worker.get("physical_gpu", {}).get(key) != report.get("physical_gpu", {}).get(key) for key in GPU_BINDING_FIELDS):
        raise RuntimeError("FULLSCALE_GPU_WORKER_HARDWARE_MISMATCH: " + framework)


def require_qualification(root):
    root = Path(root).resolve(strict=True)
    binding = source_binding(root)
    path = _path(root, QUALIFICATION_RELATIVE)
    if not path.is_file():
        raise RuntimeError("FULLSCALE_GPU_QUALIFICATION_REQUIRED")
    report = _read(path)
    required = dict(schema=SCHEMA, status="PASS", installed_root=str(root),
                    environment_root=str(environment_root(root)), hostname=platform.node(), gpu_uuid=GPU_UUID,
                    engineering_revision=ENGINEERING_REVISION, native_episodes=0, experiment_optimizer_updates=0,
                    actual_synthetic_optimizer_updates=116, source_rechecked_after_workers=True,
                    environment_rechecked_after_workers=True, handoff_rechecked_after_workers=True)
    if any(report.get(key) != value or type(report.get(key)) is not type(value) for key, value in required.items()):
        raise RuntimeError("FULLSCALE_GPU_QUALIFICATION_HOST_OR_STATUS_MISMATCH")
    run_id = report.get("qualification_run_id")
    if not isinstance(run_id, str) or not run_id.startswith("fullscale_r8_gpu_") or Path(run_id).name != run_id:
        raise RuntimeError("FULLSCALE_GPU_QUALIFICATION_RUN_ID_MISSING")
    if report.get("source_binding") != binding:
        raise RuntimeError("FULLSCALE_GPU_QUALIFICATION_SOURCE_MISMATCH")
    from tools.qualify_fullscale_gpu import TOLERANCES, gpu_identity, GPU_BINDING_FIELDS
    if report.get("predeclared_tolerances") != TOLERANCES:
        raise RuntimeError("FULLSCALE_GPU_TOLERANCES_CHANGED")
    environment_path = environment_root(root) / ".venvs/leo_gpu/LEO_GPU_ENVIRONMENT.json"
    if sha256(environment_path) != report.get("environment_receipt_sha256"):
        raise RuntimeError("FULLSCALE_GPU_ENVIRONMENT_CHANGED")
    for framework, updates in (("tensorflow", 82), ("torch", 34)):
        _check_worker(root, report, framework, updates, binding, TOLERANCES)
    from tools.setup_leo_gpu import validate_runtime_receipt
    validate_runtime_receipt(environment_root(root), receipt=_read(environment_path))
    gpu = gpu_identity()
    if (gpu.get("status") != "VERIFIED" or any(gpu.get(key) != report.get("physical_gpu", {}).get(key) for key in GPU_BINDING_FIELDS)):
        raise RuntimeError("FULLSCALE_GPU_HARDWARE_OR_DRIVER_CHANGED")
    digest = hashlib.sha256(json.dumps(binding, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return dict(report, execution_revision=GPU_REVISION, execution_version=GPU_EXECUTION,
                source_files=binding["files"], platform=dict(system=platform.system(), machine=platform.machine(), node=platform.node()),
                qualification_path=QUALIFICATION_RELATIVE, qualification_sha256=sha256(path),
                source_amendment=dict(revision=ENGINEERING_REVISION, installed_root=str(root)),
                execution_manifest_digest=digest)


def parent_environment(root, base_env=None):
    return runtime_environment(root, "torch", base_env=base_env)


def native_environment(root, base_env=None):
    return runtime_environment(root, "tensorflow", base_env=base_env)
