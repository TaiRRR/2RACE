from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess

REVISION = 'RTX3090_SERVER_LEO_GPU_FIX3_R1'
EXECUTION = 'KERAS213_CACHED_NATIVE_TRAIN_STEP_GPU1_FIX3_R1'
GPU_UUID = os.environ.get('TMC_GPU_UUID', 'UNBOUND')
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
    if not enabled():
        raise RuntimeError('APPLICATION_LEO_GPU1_REQUIRED_NO_CPU_FALLBACK')
    return Path(os.environ.get('LEO_PYTHON', str(Path(root) / '.venvs/leo_gpu/bin/python'))).absolute()


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_physical_gpu():
    _visible_guard()
    return GPU_UUID


def require_qualification(root):
    if not enabled():
        raise RuntimeError('APPLICATION_LEO_GPU1_REQUIRED_NO_CPU_FALLBACK')
    _visible_guard()
    verify_physical_gpu()
    python = native_python(root)
    if not python.is_file():
        raise RuntimeError('Existing GPU TF interpreter is missing: ' + str(python))
    receipt = {'scope': 'APPLICATION_NORMAL_RESOURCE_BINDING_NOT_NUMERICAL_QUALIFICATION',
            'installed_root': str(Path(root).resolve()), 'gpu_uuid': GPU_UUID}
    if os.environ.get('TMC_NETWORK_SUPPLEMENT') == '2RACE_NETWORK_SUPPLEMENT_R1':
        source = Path(__file__).resolve().parent
        receipt.update(execution_revision=REVISION, execution_version=EXECUTION,
            qualification_path=None,
            source_files={name: str(source / name) for name in
                ('leo_train_fast.py', 'leo_native.py', 'leo_h5_optimizer.py')},
            platform=dict(system=platform.system(), machine=platform.machine(), node=platform.node()),
            supplemental_training_binding='original cached native train_step and full checkpoint state',
            numerical_qualification_rerun=False)
    return receipt


def native_environment(root, base_env=None):
    env = dict(os.environ if base_env is None else base_env)
    env[MODE_ENV] = REVISION
    env['CUDA_VISIBLE_DEVICES'] = GPU_UUID

    venv = native_python(root).parent.parent
    libraries = sorted(venv.glob('lib/python*/site-packages/nvidia/*/lib'))
    prior = env.get('LD_LIBRARY_PATH', '')
    env['LD_LIBRARY_PATH'] = os.pathsep.join([str(p) for p in libraries] + ([prior] if prior else []))
    return env


def parent_environment(root, base_env=None):
    return native_environment(root, base_env)


def _visible_guard():
    requested = os.environ.get('TMC_GPU_UUID')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if (not isinstance(requested, str) or not requested.startswith('GPU-')
            or ',' in requested or requested != requested.strip()
            or GPU_UUID != requested or visible != requested):
        raise RuntimeError('LEO_COORDINATOR_GPU_BINDING_REQUIRED')


def configure_tensorflow(root):
    global _TF_CONTEXT
    if not enabled():
        return None
    _visible_guard()
    if _TF_CONTEXT is not None:
        return dict(physical_uuid=GPU_UUID, process_device='/GPU:0', reused=True)
    require_qualification(root)
    import tensorflow as tf
    import keras
    if tf.__version__ != '2.13.0':
        raise RuntimeError('LEO_GPU_REQUIRES_QUALIFIED_TF_213')
    if keras.__version__ != '2.13.1':
        raise RuntimeError('LEO_GPU_REQUIRES_EXISTING_KERAS_2131')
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
