from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
from types import SimpleNamespace

REVISION = 'RTX3090_SERVER_LEO_RUNTIME_FIX2'
SCHEMA = 'LEO_SINGLE_BATCH_PARITY_FIX2_V1'
EXECUTION = 'KERAS213_CACHED_NATIVE_TRAIN_STEP_FIX2_V1'
RECEIPT = 'provenance/patches/' + REVISION + '/TRAIN_PARITY.json'
SOURCE_PATHS = ('src/tmc_net/leo_train_fast.py', 'tools/verify_leo_train_parity.py')
TOLERANCES = {'atol': 1e-7, 'rtol': 1e-6, 'actions': 'exact', 'iterations': 'exact'}
REQUIRED_CHECKS = ('single_update', 'several_updates', 'continuous_updates',
                   'optimizer_slots', 'loss', 'q_values', 'actions', 'save_reload',
                   'reload_next_update', 'nonfinite_rejected', 'argument_guard',
                   'rng_unchanged', 'finite_check_equivalent')


def source_binding(root):
    root = Path(root).resolve()
    return {name: {'sha256': hashlib.sha256((root/name).read_bytes()).hexdigest(),
                   'bytes': (root/name).stat().st_size} for name in SOURCE_PATHS}


def host_binding(root):
    return dict(installed_root=str(Path(root).resolve()),


                python_executable=os.path.abspath(sys.executable),
                python_prefix=os.path.abspath(sys.prefix),
                python_version=platform.python_version(),
                platform=dict(system=platform.system(), machine=platform.machine(), node=platform.node()))


def require_parity(root):
    from .leo_gpu import enabled, require_qualification
    if enabled():
        return require_qualification(root)
    root = Path(root).resolve()
    path = root/RECEIPT
    if not path.is_file():
        raise RuntimeError('TRAIN_PARITY_REQUIRED: run --verify-train-parity in the existing target LEO interpreter')
    receipt = json.loads(path.read_text(encoding='utf-8'))
    required = dict(schema=SCHEMA, status='PASS', engineering_revision=REVISION,
                    execution_version=EXECUTION, tensorflow='2.13.0', keras='2.13.1',
                    native_episodes=0, experiment_optimizer_updates=0)
    if any(receipt.get(k) != v or type(receipt.get(k)) is not type(v) for k,v in required.items()):
        raise RuntimeError('TRAIN_PARITY_INVALID: exact successful target-host receipt required')
    host=host_binding(root)
    expected_python=root/'.venvs/leo'/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    if (any(receipt.get(k) != host[k] for k in ('installed_root','platform'))
            or not expected_python.is_file()
            or os.path.abspath(receipt.get('python_executable',''))!=str(expected_python.absolute())
            or os.path.abspath(receipt.get('python_prefix',''))!=str((root/'.venvs/leo').absolute())):
        raise RuntimeError('TRAIN_PARITY_HOST_MISMATCH: root/interpreter/platform must be tested in place')
    if receipt.get('source_files') != source_binding(root) or receipt.get('predeclared_tolerances') != TOLERANCES:
        raise RuntimeError('TRAIN_PARITY_SOURCE_MISMATCH: reverify the installed fast path')
    if not all(receipt.get('checks', {}).get(key) is True for key in REQUIRED_CHECKS):
        raise RuntimeError('TRAIN_PARITY_CHECKS_INCOMPLETE')
    if type(receipt.get('actual_optimizer_updates')) is not int or receipt['actual_optimizer_updates'] <= 0:
        raise RuntimeError('TRAIN_PARITY_UPDATES_MISSING')
    return receipt


class SingleBatchTrainer:
    def __init__(self, model, *, batch_size=16):
        import tensorflow as tf
        import keras
        if tf.__version__ != '2.13.0' or keras.__version__ != '2.13.1':
            raise RuntimeError('Unsupported TensorFlow/Keras version; target parity required')
        self.tf, self.model, self.batch_size = tf, model, batch_size
        self.completed_calls = 0
        self._validate_model()

        @tf.function(input_signature=[tf.TensorSpec((batch_size,28),tf.float32),
                                      tf.TensorSpec((batch_size,4),tf.float32)], autograph=False)
        def step(x, y):
            outputs = model.train_step((x,y))


            with tf.control_dependencies(list(outputs.values())):
                tick = model._train_counter.assign_add(1)
            with tf.control_dependencies([tick]):
                finite = tf.reduce_all(tf.stack([tf.reduce_all(tf.math.is_finite(w)) for w in model.weights]))
            return outputs['loss'], finite
        self.step = step
        self.check_finite = tf.function(lambda: tf.reduce_all(tf.stack(
            [tf.reduce_all(tf.math.is_finite(w)) for w in model.weights])), autograph=False)

    def _validate_model(self):
        tf, model = self.tf, self.model
        if type(model) is not tf.keras.Sequential or model.input_shape != (None,28) or model.output_shape != (None,4):
            raise RuntimeError('Fast training requires the native Sequential 28-32-32-4 network')
        if len(model.layers) != 3 or self.batch_size != 16:
            raise RuntimeError('Unqualified layer/batch contract')
        for layer, units, activation in zip(model.layers,(32,32,4),('relu','relu','linear')):
            cfg = layer.get_config()
            if (type(layer) is not tf.keras.layers.Dense or cfg['units'] != units
                    or cfg['activation'] != activation or not cfg['use_bias'] or cfg['dtype'] != 'float32'
                    or not layer.trainable or any(cfg.get(k) is not None for k in
                    ('kernel_regularizer','bias_regularizer','activity_regularizer','kernel_constraint','bias_constraint'))):
                raise RuntimeError('Unqualified native Dense contract')


        loss=model.loss
        native_mse=(loss in ('mse','mean_squared_error') if isinstance(loss,str)
                    else loss is tf.keras.losses.mean_squared_error)
        loss_weights=model.compiled_loss._loss_weights
        no_loss_weight=(loss_weights is None or
            isinstance(loss_weights,(tuple,list)) and len(loss_weights)==1 and loss_weights[0] is None)
        if (not native_mse or model.run_eagerly or model.jit_compile
                or int(model._steps_per_execution.numpy()) != 1
                or model.distribute_strategy.num_replicas_in_sync != 1
                or model.compiled_metrics._user_metrics or model.compiled_metrics._user_weighted_metrics
                or not no_loss_weight):
            raise RuntimeError('Unqualified loss/metrics/strategy execution contract')
        if model.train_step.__func__ is not tf.keras.Model.train_step:
            raise RuntimeError('Custom train_step is not qualified')
        if not isinstance(model.optimizer,tf.keras.optimizers.legacy.Adam):
            raise RuntimeError('Only the pinned native legacy Adam optimizer is qualified')
        cfg=model.optimizer.get_config()
        expected={'learning_rate':.001, 'decay':0., 'beta_1':.9, 'beta_2':.999, 'epsilon':1e-7}
        if (any(not math.isclose(float(cfg[k]),v,rel_tol=1e-7,abs_tol=1e-12) for k,v in expected.items())
                or cfg.get('amsgrad') or any(cfg.get(k) is not None for k in ('clipnorm','clipvalue','global_clipnorm'))):
            raise RuntimeError('Unqualified optimizer learning-rate/clipping/slot contract')

    def fit(self, *args, **kwargs):

        allowed = {'batch_size':self.batch_size,'epochs':1,'verbose':0,'shuffle':False}
        if (len(args) != 2 or set(kwargs)-set(allowed)
                or any(kwargs.get(key) != value for key,value in allowed.items() if key != 'shuffle')
                or kwargs.get('shuffle',False) is not False):
            raise RuntimeError('UNQUALIFIED_FIT_ARGUMENTS: no fallback or extra optimizer update')
        tf = self.tf
        x, y = (tf.convert_to_tensor(value) for value in args)
        if (x.shape != (self.batch_size,28) or y.shape != (self.batch_size,4)
                or x.dtype not in (tf.float32,tf.float64) or y.dtype not in (tf.float32,tf.float64)):
            raise RuntimeError('UNQUALIFIED_FIT_BATCH: dense native one-batch arrays required')

        x, y = tf.cast(x,tf.float32), tf.cast(y,tf.float32)
        self.model.reset_metrics()
        self.model._train_counter.assign(0)
        loss, finite = self.step(x,y)
        self.completed_calls += 1


        if not bool(finite.numpy()):
            raise RuntimeError('Nonfinite victim weights after native optimizer update')
        value=float(loss.numpy())
        if not math.isfinite(value):
            raise RuntimeError('Nonfinite native victim training loss')
        return SimpleNamespace(history={'loss':[value]})

    def assert_finite(self):
        if not bool(self.check_finite().numpy()):
            raise RuntimeError('Nonfinite victim weights')


def install(model, *, batch_size=16):
    trainer = SingleBatchTrainer(model,batch_size=batch_size)
    model.fit = trainer.fit
    model._tmc_single_batch_trainer = trainer
    return trainer
