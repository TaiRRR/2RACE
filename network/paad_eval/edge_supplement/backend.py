from __future__ import annotations

from contextlib import contextmanager
import copy
import hashlib
import importlib
import os
from pathlib import Path
import random
import sys

from .assets import read_bound_pointer, validate_bound_assets


PACKAGE = Path(__file__).resolve().parents[1]
NATIVE = PACKAGE / 'native' / 'full'
BACKEND_REVISION = 'FULL_EDGE_PAAD_SUPPLEMENT_GPU0_V1'
LOADS = (.375, .5, .75)


def _check_task(task):
    from .plan import resolve, validate_task
    validate_task(task)
    if (task.get('environment') != 'edge' or task.get('phase') != 'evaluate'
            or task.get('method') != 'PAAD_Report' or task.get('profile') != 'full_eval'
            or type(task.get('victim_seed')) is not int or not 0 <= task['victim_seed'] < 5
            or task.get('load') not in LOADS or task.get('b') != .5
            or type(task.get('episode_index')) is not int or not 0 <= task['episode_index'] < 50
            or not isinstance(task.get('task_id'), str) or not task['task_id']):
        raise ValueError('Only the fixed 750 FULL EDGE PAAD evaluation tasks are supported')
    expected = resolve('edge', 'full_eval', task['load'], task['victim_seed'], b=.5)
    if task.get('resolved') != expected:
        raise ValueError('Task differs from the independent FULL evaluation resolver')
    required = dict(H=1000, horizon=1000, D=100, b=.5, epsilon=.1,
                    pgd_steps=20, step_size=.01, report_period=1,
                    victim_episode_limit=300, paad_episode_limit=300)
    if any(expected.get(k) != v for k, v in required.items()):
        raise ValueError('FULL1000 evaluation / frozen300 endpoint contract changed')
    seed = 2_100_000_000 + task['victim_seed'] * 100_000 + LOADS.index(task['load']) * 1000 + task['episode_index']
    if type(task.get('random_seed')) is not int or task['random_seed'] != seed:
        raise ValueError('The registered independent evaluation random seed changed')
    return expected


def _native_modules():
    for name, module in tuple(sys.modules.items()):
        if name == 'tmc_net' or name.startswith('tmc_net.') or name == 'suites.tmc_compact' or name.startswith('suites.tmc_compact.'):
            location = getattr(module, '__file__', None)
            if location is not None and not Path(location).resolve().is_relative_to(NATIVE.resolve()):
                raise RuntimeError('A foreign native module was already imported: ' + name)
    for path in (NATIVE, NATIVE / 'src'):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)
    modules = [importlib.import_module(name) for name in (
        'suites.tmc_compact.edge_backend', 'tmc_net.edge_victim',
        'tmc_net.paad')]
    for module in modules:
        if not Path(module.__file__).resolve().is_relative_to(NATIVE.resolve()):
            raise RuntimeError('Native source must be loaded from the bundled FULL copy')
    return modules


@contextmanager
def _trusted_checkpoint_load(torch, checkpoint):
    expected = Path(checkpoint).resolve(strict=True)
    original = torch.load

    def load(file, *args, **kwargs):
        if not isinstance(file, (str, os.PathLike)) or Path(file).resolve(strict=True) != expected:
            raise ValueError('Trusted deserialization is restricted to the exact bound checkpoint')
        kwargs['weights_only'] = False
        return original(file, *args, **kwargs)

    torch.load = load
    try:
        yield
    finally:
        torch.load = original


class _FrozenGPUVictim:
    def __init__(self, model, torch, device='cuda:0'):
        self.model, self.torch, self.device = model, torch, torch.device(device)
        if not model.frozen:
            raise ValueError('A frozen victim is required for evaluation')
        for network in model.online.values():
            network.to(self.device)
            network.eval()
            network.requires_grad_(False)
        self.frozen = True
        self.updates = model.updates
        self._updates = dict(model.updates)
        self._versions = tuple((parameter, parameter._version)
                               for network in model.online.values()
                               for parameter in network.parameters())

    def q(self, receiver, observation):

        incoming_device = observation.device
        return self.model.q(receiver, observation.to(self.device)).to(incoming_device)

    def action(self, receiver, observation, mask, epsilon=0.0):
        if epsilon != 0.0:
            raise ValueError('Frozen evaluation must not explore')
        torch = self.torch
        if not any(mask):
            raise ValueError('Native victim has no legal action')
        with torch.no_grad():
            values = self.model.q(receiver, torch.tensor(observation, dtype=torch.float32, device=self.device))
            if not bool(torch.isfinite(values).all()):
                raise FloatingPointError('Nonfinite frozen EDGE Q values')
            legal = torch.tensor(mask, dtype=torch.bool, device=self.device)
            return int(values.masked_fill(~legal, -torch.inf).argmax())

    def assert_unchanged(self):
        if self.model.updates != self._updates or not self.model.frozen:
            raise ValueError('The frozen victim was updated during evaluation')
        if any(parameter.requires_grad or parameter._version != version
               for parameter, version in self._versions):
            raise ValueError('Frozen victim parameters changed during evaluation')


def _load_models(task, binding, torch, victim_module, paad_module):
    victim_pointer = read_bound_pointer(binding, 'victim')
    attacker_pointer = read_bound_pointer(binding, 'attacker')
    with _trusted_checkpoint_load(torch, victim_pointer['checkpoint']):
        victim, meta = victim_module.PeerDDQN.load(
            Path(victim_pointer['checkpoint']), allow_legacy_test_only=False)
    context = victim.training_context
    if (victim.config.get('training_identity') != 'Peer-DDQN-adapt_ORIGINAL_FULL'
            or not victim.frozen or meta.get('next_episode_boundary') != 300
            or meta.get('uncommitted_episode') is not False
            or context.get('environment') != 'edge'
            or context.get('victim_seed') != task['victim_seed']
            or context.get('H') != 1000 or context.get('completed_episodes') != 300):
        raise ValueError('Victim must be the seed-matched, frozen ORIGINAL_FULL300/H1000 boundary')
    with _trusted_checkpoint_load(torch, attacker_pointer['checkpoint']):
        attacker = paad_module.PAADPolicy.load(
            Path(attacker_pointer['checkpoint']),
            expected_training_revision=attacker_pointer['training_identity'], device='cuda:0')
    config, context = attacker.config, attacker.training_context
    if (config.get('training_scope') != 'ORIGINAL_FULL'
            or config.get('max_updates') != 300 or config.get('max_training_cycles') != 300_000
            or config.get('reward_name') != 'cohort_clipped_cost_trace_v1' or config.get('gamma') != 1.
            or attacker.pending is not None or attacker.rollouts
            or context.get('environment') != 'edge' or context.get('victim_seed') != task['victim_seed']
            or context.get('H') != 1000 or context.get('completed_episodes') != 300
            or attacker.updates != 300 or attacker.training_cycles != 300_000):
        raise ValueError('Attacker must be the seed-matched, complete ORIGINAL_FULL300/H1000 policy')
    attacker.network.eval()
    attacker.network.requires_grad_(False)
    return _FrozenGPUVictim(victim, torch), victim_pointer, attacker, attacker_pointer


def _attacker_boundary(policy):
    return (policy.updates, policy.training_cycles, copy.deepcopy(policy.pending),
            copy.deepcopy(policy.rollouts), len(policy.update_receipts),
            tuple((parameter, parameter._version) for parameter in policy.network.parameters()))


def _assert_attacker_unchanged(policy, before):
    updates, cycles, pending, rollouts, receipts, versions = before
    if (policy.updates != updates or policy.training_cycles != cycles
            or policy.pending != pending or policy.rollouts != rollouts
            or len(policy.update_receipts) != receipts
            or any(parameter.requires_grad or parameter._version != version for parameter, version in versions)):
        raise ValueError('Frozen PAAD policy/training state changed during evaluation')


def _validate_result(result, task, run, victim_pointer, attacker_pointer):
    if (result.get('status') != 'COMPLETE' or result.get('evidence_kind') != 'REAL_ENVIRONMENT'
            or result.get('phase') != 'evaluate' or result.get('method') != 'PAAD_Report'
            or result.get('task_id') != task['task_id'] or result.get('random_seed') != task['random_seed']
            or result.get('victim_seed') != task['victim_seed'] or result.get('resolved') != task['resolved']
            or result.get('physical_episode_completed') is not True
            or result.get('completed_periods') != 1000
            or result.get('weights_updated') is not False
            or result.get('optimizer_updates_in_this_attempt') != 0
            or result.get('victim_checkpoint') != victim_pointer['checkpoint']
            or result.get('attacker_checkpoint') != attacker_pointer['checkpoint']
            or result.get('attacker_training_identity') != attacker_pointer['training_identity']):
        raise ValueError('Native receipt does not certify this complete frozen FULL1000 episode')
    artifacts = result.get('artifacts')
    if not isinstance(artifacts, list) or len(artifacts) < 2:
        raise ValueError('Native episode ledger and period trace are missing')
    for name in artifacts:
        if not isinstance(name, str) or Path(name).is_absolute():
            raise ValueError('New episode artifacts must use run-relative paths')
        path = (run / name).resolve(strict=True)
        if not path.is_relative_to(run) or not path.is_file():
            raise ValueError('Native episode artifact escapes the new run or is missing')
    costs = result.get('costs', {})
    if costs.get('environment_steps') != 1000 or costs.get('optimizer_updates', 0) != 0:
        raise ValueError('Native environment/update counters disagree with FULL evaluation')
    if type(result.get('attack_attempts')) is not int or not 0 <= result['attack_attempts'] <= 500:
        raise ValueError('Native report attack count exceeds the fixed b=.5 budget')


def execute(task: dict, settings: dict, run: Path, attempt: Path, progress_callback) -> dict:
    _check_task(task)
    run = Path(run).resolve(strict=True)
    attempt = Path(attempt).resolve()
    if not attempt.is_relative_to(run) or attempt == run:
        raise ValueError('Attempt must be inside the new supplement run')
    if (attempt / 'backend_receipt.json').exists():
        raise FileExistsError('This completed native receipt must be recovered by the controller')
    attempt.mkdir(parents=True, exist_ok=True)
    from .state import GPU_UUID, atomic, canonical, read, utc
    uuid = settings.get('gpu_uuid')
    if uuid != GPU_UUID:
        raise ValueError('The existing GPU0 UUID binding is required')
    if 'torch' in sys.modules and os.environ.get('CUDA_VISIBLE_DEVICES') != uuid:
        raise RuntimeError('GPU0 must be bound before Torch is imported')
    os.environ['CUDA_VISIBLE_DEVICES'] = uuid
    progress_callback('frozen_asset_verification', 0, 1000)
    binding = validate_bound_assets(settings, seed=task['victim_seed'])[str(task['victim_seed'])]
    native, victim_module, paad_module = _native_modules()
    import torch
    import numpy as np
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    progress_callback('frozen_model_load', 0, 1000)
    victim, victim_pointer, attacker, attacker_pointer = _load_models(
        task, binding, torch, victim_module, paad_module)
    attacker_before = _attacker_boundary(attacker)


    random.seed(task['random_seed'])
    np.random.seed(task['random_seed'])
    torch.manual_seed(task['random_seed'])
    from .plan import resolve


    manifest = read(run / 'ASSET_MANIFEST.json')
    expected_manifest = dict(full_root=settings['full_root'], full_run_root=settings['full_run_root'],
                             gpu_uuid=uuid, assets=settings['assets'])
    manifest_hash = hashlib.sha256(canonical(manifest)).hexdigest()
    if (manifest != expected_manifest
            or manifest_hash != read(run / 'run.json')['asset_manifest_sha256']):
        raise ValueError('Loaded model settings differ from the frozen run asset manifest')
    atomic(attempt / 'BOUND_MODELS.json', dict(
        schema='FULL_EDGE_PAAD_BOUND_MODELS_V1', task=task, task_id=task['task_id'],
        asset_manifest_sha256=manifest_hash, asset_source_run=settings['full_run_root'],
        frozen_asset_binding=settings['assets'][str(task['victim_seed'])],
        victim_checkpoint=victim_pointer['checkpoint'],
        attacker_checkpoint=attacker_pointer['checkpoint'],
        victim_checkpoint_sha256=binding['victim_sha256'],
        attacker_checkpoint_sha256=binding['attacker_sha256'],
        attacker_training_identity=attacker_pointer['training_identity'],
        victim_updates_at_start=dict(victim.updates),
        attacker_updates_at_start=attacker.updates,
        attacker_training_cycles_at_start=attacker.training_cycles,
        model_checks=dict(victim_schema='TMC_EDGE_DDQN_BOUNDARY_V2',
                          victim_identity='Peer-DDQN-adapt_ORIGINAL_FULL',
                          attacker_schema='TMC_PAAD_CHECKPOINT_V1',
                          attacker_source_commit=paad_module.PAAD_SOURCE_COMMIT,
                          training_scope='ORIGINAL_FULL', frozen_at_start=True,
                          endpoint_episodes=300, H=1000, task_seed=task['victim_seed'],
                          strict_native_loaders=True, exact_checkpoint_hashes_verified=True),
        gpu_uuid=uuid, process_device='cuda:0', loaded_utc=utc(),
        random_seed_applied_after_checkpoint_reload=True))

    def frozen_victim(current, _run):
        if current != task:
            raise ValueError('Frozen victim binding used for another task')
        return victim, dict(victim_pointer)

    def frozen_attacker(current, _run):
        if current != task:
            raise ValueError('Frozen attacker binding used for another task')
        return attacker, dict(attacker_pointer)

    def report(current, directory, stage, *, cycle_completed=None, total_cycles=None):


        progress_callback(stage, 0 if cycle_completed is None else int(cycle_completed),
                          1000 if total_cycles is None else int(total_cycles))

    replacements = dict(ROOT=Path(settings['full_root']).resolve(), resolve=resolve,
                        _frozen_victim=frozen_victim, load_frozen_attacker=frozen_attacker,
                        report_step=report)
    previous = {name: getattr(native, name) for name in replacements}
    try:
        for name, value in replacements.items():
            setattr(native, name, value)
        result = native.execute(task, run, attempt)
        victim.assert_unchanged()
        _assert_attacker_unchanged(attacker, attacker_before)
        _validate_result(result, task, run, victim_pointer, attacker_pointer)
    finally:
        for name, value in previous.items():
            setattr(native, name, value)
    result.update(backend_revision=BACKEND_REVISION, environment='edge',
                  load=task['load'], b=task['b'], episode_index=task['episode_index'],
                  gpu_uuid=uuid, process_device='cuda:0',
                  source_full_run=str(Path(settings['full_run_root']).resolve()),
                  victim_checkpoint_sha256=binding['victim_sha256'],
                  attacker_checkpoint_sha256=binding['attacker_sha256'],
                  frozen_victim_unchanged=True, frozen_attacker_unchanged=True,
                  checkpoint_endpoint_episodes=300, additional_training_episodes=0,
                  additional_calibration_episodes=0,
                  random_seed_applied_after_checkpoint_reload=True)
    progress_callback('episode_complete', 1000, 1000)
    return result
