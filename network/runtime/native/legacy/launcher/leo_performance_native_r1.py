from __future__ import annotations

from functools import wraps
import math
from pathlib import Path
import sys

REVISION = 'RTX3090_SERVER_LEO_PERFORMANCE_R1'


def _closure(function):
    return {name: cell.cell_contents for name, cell in zip(
        function.__code__.co_freevars, function.__closure__ or ())}


def make_train_wrapper(owner, original_train, update_allowed):
    module = owner.m


    counters = {}
    metrics = dict(native_train_returns=0, native_train_raises=0,
                   real_iteration_reads=0, skipped_iteration_reads=0)
    owner._performance_r1_counters = metrics

    def iteration(variable):
        metrics['real_iteration_reads'] += 1
        return int(variable.numpy())

    @wraps(original_train)
    def train(agent, sat, earth):
        if not update_allowed(owner.training, owner.decisions, owner.optimizer_updates,
                              owner.routing_limit, owner.update_limit):
            return -1
        model = agent.qNetwork
        optimizer = model.optimizer
        trainer = model._tmc_single_batch_trainer
        sid = str(sat.ID)
        saved = counters.get(sid)


        if (saved is None or saved['model'] is not model
                or saved['optimizer'] is not optimizer
                or saved['trainer'] is not trainer):
            saved = dict(model=model, optimizer=optimizer, trainer=trainer,
                         offset=iteration(optimizer.iterations) - trainer.completed_calls)
            counters[sid] = saved
            first_read = 1
        else:
            first_read = 0
        before_calls = trainer.completed_calls
        before = saved['offset'] + before_calls
        if owner.compact:
            model._tmc_passive = owner.passive
        if owner.passive:
            owner.passive.phase('native_train', satellite=sid)
        returned = False
        try:
            value = original_train(agent, sat, earth)
            returned = True
        finally:
            if returned:


                after = saved['offset'] + trainer.completed_calls
                metrics['native_train_returns'] += 1
                metrics['skipped_iteration_reads'] += 2 - first_read
            else:


                after = iteration(optimizer.iterations)
                saved['offset'] = after - trainer.completed_calls
                metrics['native_train_raises'] += 1
                metrics['skipped_iteration_reads'] += 1 - first_read
            delta = max(0, after - before)
            owner.optimizer_updates += delta
            owner.per_agent_updates[sid] = owner.per_agent_updates.get(sid, 0) + delta
        if after < before:
            raise RuntimeError('Nonmonotonic native optimizer state')
        if owner.compact:
            if owner.passive:
                owner.passive.phase('finite_check', satellite=sid)
            if after == before:
                trainer.assert_finite()
        if owner.compact and after > before:
            loss = float(earth.loss[-1][0])
            if not math.isfinite(loss):
                raise RuntimeError('Nonfinite native victim training loss')
            owner.training_loss_count += 1
            owner.training_loss_sum += loss
        if owner.update_limit is not None and owner.optimizer_updates >= owner.update_limit:
            module.Train = module.TrainThis = False
        return value

    return train


def _write_runtime_note(native):


    from .common import atomic_json
    value = dict(
        revision=REVISION, status='ENGINEERING_EXTENSION_ACTIVE',
        scope='successful_update_accounting_only',
        original_train_fit_step_unchanged=True,
        original_finite_and_loss_sync_unchanged=True,
        new_numerical_qualification_run=False,
        inherited_gpu_qualification_receipt_unmodified=True,
        counters=dict(native._performance_r1_counters),
        native_episodes_added=0, optimizer_updates_added=0)
    atomic_json(Path(native.output) / 'engineering_performance_r1.json', value)


def install_native_hooks():
    from tmc_net.leo_native import NativeLeo
    from tmc_net.leo_compact import update_allowed
    if getattr(NativeLeo, '_performance_r1_installed', False):
        return
    original_install = NativeLeo._install_hooks
    original_finish = NativeLeo.finish

    @wraps(original_install)
    def install(native):
        result = original_install(native)
        if not (native.compact and native.training):
            return result
        current = native.m.DDQNAgent.train
        values = _closure(current)


        if (values.get('owner') is not native or values.get('m') is not native.m
                or not callable(values.get('original_train'))):
            raise RuntimeError('Performance R1: native training wrapper context changed')
        native.m.DDQNAgent.train = make_train_wrapper(
            native, values['original_train'], update_allowed)
        return result

    @wraps(original_finish)
    def finish(native, *args, **kwargs):
        result = original_finish(native, *args, **kwargs)
        if hasattr(native, '_performance_r1_counters'):
            try:
                _write_runtime_note(native)
            except OSError as error:


                print('Performance R1 boundary note was not saved: ' + str(error),
                      file=sys.stderr, flush=True)
        return result

    NativeLeo._install_hooks = install
    NativeLeo.finish = finish
    NativeLeo._performance_r1_installed = True
