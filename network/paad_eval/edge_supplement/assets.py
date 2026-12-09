from __future__ import annotations

import hashlib
import json
from pathlib import Path


FULL_RUN_ID = 'ORIGINAL_FULLV1_R8_AFTER_R2_FIX1_2026-10-16T08-46-12.504156_00-00'
ASSET_SCHEMA = 'FULL_EDGE_PAAD_FIXED_ENDPOINT_BINDING_V1'
SEEDS = tuple(range(5))
EPISODES = 300
HORIZON = 1000


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def stat_signature(path):
    stat = Path(path).stat()
    return dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                device=stat.st_dev, inode=stat.st_ino)


def _roots(full_root, full_run_root):
    root = Path(full_root).expanduser().resolve(strict=True)
    run = Path(full_run_root).expanduser().resolve(strict=True)
    if not root.is_dir() or not run.is_dir():
        raise ValueError('The bound FULL release and original run must be directories')
    expected = (root / 'runs' / FULL_RUN_ID).resolve(strict=True)
    if run != expected or not run.is_relative_to(root):
        raise ValueError('Only the identified ORIGINAL_FULL fixed run is supported')
    return root, run


def _read_pointer(run, seed, kind):
    path = run / 'checkpoints' / 'tmc' / 'edge' / f'seed_{seed}' / f'{kind}.json'
    path = path.resolve(strict=True)
    if not path.is_relative_to(run) or not path.is_file():
        raise ValueError(f'{kind} pointer must be a file inside the original run')
    raw = path.read_bytes()
    pointer = json.loads(raw.decode('utf-8-sig'))
    if not isinstance(pointer, dict):
        raise ValueError(f'{kind} pointer must be a JSON object')
    if (pointer.get('status') != 'FIXED_ENDPOINT_FROZEN'
            or type(pointer.get('completed_episodes')) is not int
            or pointer['completed_episodes'] != EPISODES
            or pointer.get('environment') != 'edge'
            or type(pointer.get('victim_seed')) is not int
            or pointer['victim_seed'] != seed
            or pointer.get('profile') != 'full_train'):
        raise ValueError(f'{kind} seed {seed}: ORIGINAL_FULL frozen 300-episode endpoint required')
    name = pointer.get('checkpoint')
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f'{kind} seed {seed}: checkpoint path is missing')
    checkpoint = (run / name).resolve(strict=True)
    if not checkpoint.is_relative_to(run) or not checkpoint.is_file():
        raise ValueError(f'{kind} seed {seed}: checkpoint must remain in the original run')
    if checkpoint.stat().st_size == 0:
        raise ValueError(f'{kind} seed {seed}: checkpoint is empty')
    if kind == 'attacker':
        identity = pointer.get('training_identity')
        if (not isinstance(identity, str)
                or not identity.endswith(f'__edge__PAAD__victim{seed}')):
            raise ValueError(f'Attacker seed {seed}: original PAAD training identity is missing/mismatched')
    return path, pointer, checkpoint, hashlib.sha256(raw).hexdigest()


def _bind_seed(run, seed):
    result = dict(schema=ASSET_SCHEMA, environment='edge', victim_seed=seed,
                  endpoint_episodes=EPISODES, H=HORIZON,
                  original_run_id=FULL_RUN_ID, training_scope='ORIGINAL_FULL')
    for kind in ('victim', 'attacker'):
        path, pointer, checkpoint, pointer_hash = _read_pointer(run, seed, kind)
        before = stat_signature(checkpoint)
        digest = sha256_file(checkpoint)
        after = stat_signature(checkpoint)
        if before != after:
            raise RuntimeError(f'{kind} checkpoint changed while it was being bound')
        result.update({
            kind + '_pointer': str(path), kind + '_checkpoint': str(checkpoint),
            kind + '_sha256': digest, kind + '_stat': after,
            kind + '_pointer_sha256': pointer_hash,
            kind + '_pointer_stat': stat_signature(path),
            kind + '_metadata': pointer,
        })
    return result


def bind_assets(full_root, full_run_root):
    _, run = _roots(full_root, full_run_root)
    return {str(seed): _bind_seed(run, seed) for seed in SEEDS}


def validate_bound_assets(settings, seed=None):
    _, run = _roots(settings['full_root'], settings['full_run_root'])
    bound = settings.get('assets')
    if not isinstance(bound, dict) or set(bound) != {str(s) for s in SEEDS}:
        raise ValueError('Exactly the five original FULL EDGE model pairs must be bound')
    if seed is not None and (type(seed) is not int or seed not in SEEDS):
        raise ValueError('A registered FULL victim seed from 0 through 4 is required')
    selected = SEEDS if seed is None else (seed,)
    checked = {}
    for current in selected:
        previous = bound[str(current)]
        actual = _bind_seed(run, current)
        fixed = ('schema', 'environment', 'victim_seed', 'endpoint_episodes',
                 'H', 'original_run_id', 'training_scope')
        if not isinstance(previous, dict) or any(previous.get(k) != actual[k] for k in fixed):
            raise ValueError(f'Frozen asset metadata differs for victim seed {current}')
        for kind in ('victim', 'attacker'):
            for suffix in ('_pointer', '_checkpoint', '_sha256', '_pointer_sha256', '_metadata'):
                key = kind + suffix
                if previous.get(key) != actual[key]:
                    raise ValueError(f'Frozen source changed: seed {current}, {key}')
            if not isinstance(previous.get(kind + '_stat'), dict):
                raise ValueError(f'Missing source stat signature for seed {current}, {kind}')
        checked[str(current)] = actual
    return checked


def read_bound_pointer(binding, kind):
    if kind not in ('victim', 'attacker'):
        raise ValueError('Unknown frozen asset kind')
    row = dict(binding[kind + '_metadata'])
    row['checkpoint'] = binding[kind + '_checkpoint']
    return row
