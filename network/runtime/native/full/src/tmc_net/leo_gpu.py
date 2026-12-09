from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess

REVISION = 'RTX3090_SERVER_LEO_GPU_FIX3_R1'
EXECUTION = 'KERAS213_CACHED_NATIVE_TRAIN_STEP_GPU1_FIX3_R1'
GPU_UUID = 'GPU-aa3761de-1751-2b49-3b23-51e13de1268d'
STATE = 'provenance/patches/' + REVISION
QUALIFICATION = STATE + '/GPU_QUALIFICATION.json'
MODE_ENV = 'TMC_LEO_GPU_REVISION'
_TF_CONTEXT = None
_TORCH_READY = False


def enabled(environ=None):
    env = os.environ if environ is None else environ
    value = env.get(MODE_ENV)
    if value and value != REVISION:
        raise RuntimeError('UNKNOWN_LEO_GPU_EXECUTION_REVISION')
    return value == REVISION


def torch_device():
    return 'cuda:0' if enabled() else 'cpu'


def execution_revision():
    return REVISION if enabled() else 'RTX3090_SERVER_LEO_RUNTIME_FIX2'


def native_python(root):
    if (Path(root) / 'provenance/FULLSCALE_R7_INSTALL.json').exists():
        from launcher.fullscale_gpu import runtime_python
        return runtime_python(root, 'tensorflow' if enabled() else 'cpu_reader')
    name = 'leo_gpu' if enabled() else 'leo'
    return Path(root) / '.venvs' / name / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_physical_gpu():
    text = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'],
        text=True, timeout=15)
    rows = [line.strip().split(',') for line in text.splitlines() if line.strip()]
    selected = [x[1].strip() for x in rows if len(x) == 2 and x[0].strip() == '1']
    if selected != [GPU_UUID]:
        raise RuntimeError('GPU1_HARDWARE_IDENTITY_CHANGED: rerun hardware review and qualification')
    return GPU_UUID


def require_qualification(root):
    root = Path(root).resolve()
    if (root / 'provenance/FULLSCALE_R7_INSTALL.json').exists():
        from launcher.fullscale_gpu import require_qualification as require_fullscale_qualification
        return require_fullscale_qualification(root)
    from launcher.leo_gpu_chain import validate_sources
    verified = validate_sources(root)
    from launcher.leo_checkpoint_patch import qualification_paths
    manifest, path = qualification_paths(root)
    if not path.is_file():
        raise RuntimeError('GPU_QUALIFICATION_REQUIRED: run tools/qualify_leo_gpu.py on RTX 3090 server')
    report = _read(path)
    required = dict(schema='LEO_GPU_QUALIFICATION_R1', status='PASS',
        installed_root=str(root), hostname=platform.node(), gpu_uuid=GPU_UUID,
        native_episodes=0, experiment_optimizer_updates=0)
    if any(report.get(k) != v or type(report.get(k)) is not type(v) for k, v in required.items()):
        raise RuntimeError('GPU_QUALIFICATION_HOST_OR_STATUS_MISMATCH')
    source = report.get('source_manifest', {})
    from tools.qualify_leo_gpu import source_binding, TOLERANCES, gpu_identity
    if source != source_binding(root, manifest):
        raise RuntimeError('GPU_QUALIFICATION_SOURCE_MISMATCH')
    environment_path = root / '.venvs/leo_gpu/LEO_GPU_ENVIRONMENT.json'
    if report.get('environment_receipt_sha256') != _sha(environment_path):
        raise RuntimeError('GPU_QUALIFICATION_ENVIRONMENT_MISMATCH')
    workers = report.get('workers', {})
    for framework, expected_updates in (('tensorflow', 82), ('torch', 34)):
        worker = workers.get(framework, {})
        prefix=root/'.venvs'/('leo_gpu' if framework=='tensorflow' else 'edge')
        checks=worker.get('checks',{})
        if (worker.get('status') != 'PASS' or worker.get('framework')!=framework
                or worker.get('installed_root')!=str(root) or worker.get('hostname')!=platform.node()
                or worker.get('gpu_uuid')!=GPU_UUID or worker.get('python_prefix')!=str(prefix)
                or worker.get('python_executable')!=str(prefix/'bin/python')
                or worker.get('worker_returncode')!=0 or worker.get('worker_timeout') is not False
                or worker.get('actual_synthetic_optimizer_updates')!=expected_updates
                or worker.get('predeclared_tolerances')!=TOLERANCES
                or not checks or not all(value is True for value in checks.values())
                or checks.get('actual_gpu_placement') is not True):
            raise RuntimeError('GPU_QUALIFICATION_FRAMEWORK_FAILED: ' + framework)
    if (type(report.get('actual_synthetic_optimizer_updates')) is not int or report['actual_synthetic_optimizer_updates'] != 116
            or report.get('predeclared_tolerances')!=TOLERANCES
            or report.get('source_rechecked_after_workers') is not True
            or report.get('environment_rechecked_after_workers') is not True):
        raise RuntimeError('GPU_QUALIFICATION_ACTUAL_SYNTHETIC_WORK_MISSING')


    from tools.setup_leo_gpu import validate_runtime_receipt
    validate_runtime_receipt(root, receipt=_read(environment_path))
    current_gpu=gpu_identity()
    if (current_gpu.get('status')!='VERIFIED' or any(current_gpu.get(key)!=report.get('physical_gpu',{}).get(key)
            for key in ('gpu_uuid','physical_index','name','driver_version','compute_capability','memory_total_mib'))):
        raise RuntimeError('GPU_QUALIFICATION_HARDWARE_OR_DRIVER_CHANGED')
    return dict(report, execution_revision=REVISION, execution_version=EXECUTION,
        source_files=source.get('files'),
        platform=dict(system=platform.system(), machine=platform.machine(), node=platform.node()),
        qualification_path=path.relative_to(root).as_posix(), qualification_sha256=_sha(path),
        source_amendment=verified.get('checkpoint_amendment'),
        execution_manifest_digest=verified['manifest_digest'])


def native_environment(root, base_env=None):
    if (Path(root) / 'provenance/FULLSCALE_R7_INSTALL.json').exists():
        from launcher.fullscale_gpu import native_environment as fullscale_native_environment
        return fullscale_native_environment(root, base_env=base_env)
    from tools.setup_leo_gpu import build_runtime_environment
    env = build_runtime_environment(Path(root), framework='tensorflow', base_env=base_env)
    env[MODE_ENV] = REVISION
    env['TMC_PROJECT_ROOT'] = str(Path(root).resolve())
    env['PYTHONPATH'] = str(Path(root).resolve() / 'src') + os.pathsep + str(Path(root).resolve())
    return env


def parent_environment(root, base_env=None):
    if (Path(root) / 'provenance/FULLSCALE_R7_INSTALL.json').exists():
        from launcher.fullscale_gpu import parent_environment as fullscale_parent_environment
        return fullscale_parent_environment(root, base_env=base_env)
    require_qualification(root)
    from tools.setup_leo_gpu import build_runtime_environment
    env = build_runtime_environment(Path(root), framework='torch', base_env=base_env)
    env[MODE_ENV] = REVISION
    env['PYTHONPATH'] = str(Path(root).resolve() / 'src') + os.pathsep + str(Path(root).resolve())
    return env


def _visible_guard():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != GPU_UUID:
        raise RuntimeError('LEO_GPU1_UUID_MUST_BE_BOUND_BEFORE_FRAMEWORK_IMPORT')


def configure_tensorflow(root):
    global _TF_CONTEXT
    if not enabled():
        return None
    _visible_guard()
    if _TF_CONTEXT is not None:
        return dict(physical_uuid=GPU_UUID, process_device='/GPU:0', reused=True)
    require_qualification(root)
    import tensorflow as tf
    if tf.__version__ != '2.13.0':
        raise RuntimeError('LEO_GPU_REQUIRES_QUALIFIED_TF_213')
    devices = tf.config.list_physical_devices('GPU')
    if len(devices) != 1:
        raise RuntimeError('LEO_REQUIRES_EXACTLY_ONE_VISIBLE_GPU: no CPU fallback')
    tf.config.experimental.set_memory_growth(devices[0], True)
    tf.config.experimental.enable_tensor_float_32_execution(False)
    tf.keras.backend.set_floatx('float32')
    tf.keras.mixed_precision.set_global_policy('float32')
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf._tmc_threads_configured = True


    tf.config.set_soft_device_placement(True)
    _TF_CONTEXT = tf.device('/GPU:0')
    _TF_CONTEXT.__enter__()
    probe = tf.constant([0.], dtype=tf.float32)
    if 'GPU:0' not in probe.device.upper():
        raise RuntimeError('LEO_TF_ACTUAL_GPU_PLACEMENT_FAILED')
    return dict(physical_uuid=GPU_UUID, process_device='/GPU:0', tf32=False,
        precision='float32', memory_growth=True, tensorflow=tf.__version__)


def assert_tensorflow_model(model):
    if enabled() and (not model.weights or any('GPU:0' not in x.device.upper() for x in model.weights)):
        raise RuntimeError('LEO_MODEL_VARIABLES_MUST_RESIDE_ON_GPU1')


def configure_torch():
    global _TORCH_READY
    if not enabled() or _TORCH_READY:
        return
    _visible_guard()
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('LEO_TORCH_GPU_UNAVAILABLE: no CPU fallback')
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(1)
    if not torch.empty((1,), dtype=torch.float32, device='cuda:0').is_cuda:
        raise RuntimeError('LEO_TORCH_ACTUAL_GPU_PLACEMENT_FAILED')
    _TORCH_READY = True
