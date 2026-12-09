from __future__ import annotations

import hashlib
import types
import json
from pathlib import Path, PurePosixPath
import stat

REVISION = 'RTX3090_SERVER_LEO_CHECKPOINT_READBACK_R1'
REV = REVISION
FIX3 = 'RTX3090_SERVER_LEO_GPU_FIX3_R1'
FIX3_STATE = 'provenance/patches/' + FIX3
AMEND = FIX3_STATE + '/checkpoint_readback_r1'
STATE = AMEND
FIX3_DIGEST = '3eb499de4feab4de4b13e6cc05ba51da29c8f1b72829bc86de883a1e922d27fd'
SCHEMA = 'LEO_CHECKPOINT_READBACK_PATCH_V1'
TRANSACTION_SCHEMA = 'LEO_CHECKPOINT_READBACK_TRANSACTION_V1'
EFFECTIVE_SCHEMA = 'LEO_EFFECTIVE_SOURCE_MANIFEST_V1'
VERIFICATION_SCHEMA = 'LEO_CHECKPOINT_READBACK_VERIFICATION_V1'
MAX_FILES = 64
MAX_SOURCE_BYTES = 8 * 1024 * 1024
OPTIMIZER_STATE = AMEND + '/optimizer_readback_r3'
_OPTIMIZER_HELPER = None
REQUIRED_FILES = {
    'launcher/launch_guard.py',
    'launcher/leo_checkpoint_patch.py', 'launcher/leo_checkpoint_recovery.py',
    'launcher/leo_gpu_chain.py', 'launcher/leo_gpu_trial.py',
    'src/tmc_net/leo_checkpoint.py', 'src/tmc_net/leo_gpu.py',
    'src/tmc_net/leo_h5_weights.py', 'tools/leo_checkpoint_recovery.py',
}


def inside(root, relative):
    if (not isinstance(relative, str) or any(c in relative for c in ('\\', ':', '\0'))
            or any(ord(c) < 32 for c in relative)):
        raise ValueError('Canonical relative source path required')
    parts = PurePosixPath(relative).parts
    if (not parts or relative != '/'.join(parts) or relative.startswith('/')
            or any(part in ('.', '..') for part in parts)):
        raise ValueError('Unsafe/noncanonical source path: ' + repr(relative))
    root = Path(root).resolve()
    path = root
    for part in parts:
        path = path / part
        if path.is_symlink():
            raise ValueError('Source/receipt paths cannot traverse symlinks: ' + relative)
    path.resolve().relative_to(root)
    return path


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key: ' + key)
        result[key] = value
    return result


def read(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_SOURCE_BYTES:
        raise ValueError('Bounded regular JSON required: ' + str(path))
    return json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=_unique)


def fingerprint(path):
    path = Path(path)
    if path.is_symlink():
        raise ValueError('Symlink source forbidden')
    before = path.stat()
    if not stat.S_ISREG(before.st_mode) or before.st_size > MAX_SOURCE_BYTES:
        raise ValueError('Bounded regular code/receipt required: ' + str(path))
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise RuntimeError('Source changed while hashing: ' + str(path))
    return {'bytes': before.st_size, 'sha256': digest.hexdigest()}


def _fingerprint_shape(value, *, nullable=False):
    if nullable and value is None:
        return
    if (not isinstance(value, dict) or set(value) != {'bytes', 'sha256'}
            or type(value['bytes']) is not int or not 0 <= value['bytes'] <= MAX_SOURCE_BYTES
            or not isinstance(value['sha256'], str) or len(value['sha256']) != 64
            or any(c not in '0123456789abcdef' for c in value['sha256'])):
        raise ValueError('Exact finite SHA256/byte fingerprint required')


def _exact(path, expected):
    path = Path(path)
    if expected is None:
        return not path.exists() and not path.is_symlink()
    return path.is_file() and not path.is_symlink() and fingerprint(path) == expected


def _required(value, expected, message):
    if (not isinstance(value, dict) or any(value.get(key) != item
            or type(value.get(key)) is not type(item) for key, item in expected.items())):
        raise RuntimeError(message)


def _present(root):


    directory = inside(root, AMEND)
    if directory.exists() and not directory.is_dir():
        raise RuntimeError('CHECKPOINT_AMENDMENT_STATE_IS_NOT_A_DIRECTORY')
    return directory.exists()


def _optimizer_helper():
    global _OPTIMIZER_HELPER
    if _OPTIMIZER_HELPER is None:
        path = Path(__file__).with_name('leo_optimizer_patch.py')
        module = types.ModuleType('_leo_optimizer_patch_contract')
        module.__file__ = str(path)
        exec(compile(path.read_bytes(), str(path), 'exec'), module.__dict__)
        _OPTIMIZER_HELPER = module
    return _OPTIMIZER_HELPER


def _optimizer_amendment(root, require_receipt):
    if not inside(root, OPTIMIZER_STATE).exists():
        return None
    return _optimizer_helper().validate_optimizer_amendment(root, require_receipt=require_receipt)


def validate_amendment(root, require_receipt=True):
    root = Path(root).resolve()
    if not _present(root):
        return None
    optimizer = _optimizer_amendment(root, require_receipt)

    def r1_source(relative):
        return (_optimizer_helper().project_r1_source(root, relative, _validated=optimizer)
                if optimizer is not None else inside(root, relative))

    manifest_path = inside(root, AMEND + '/CHANGED_FILES.json')
    manifest = read(manifest_path)
    digest = fingerprint(manifest_path)['sha256']
    _required(manifest, dict(schema=SCHEMA, engineering_revision=REVISION,
        base_fix3_manifest_digest=FIX3_DIGEST), 'CHECKPOINT_AMENDMENT_IDENTITY_MISMATCH')

    parent_path = inside(root, FIX3_STATE + '/CHANGED_FILES.json')
    if fingerprint(parent_path)['sha256'] != FIX3_DIGEST:
        raise RuntimeError('CHECKPOINT_AMENDMENT_ORIGINAL_FIX3_MANIFEST_CHANGED')
    parent = read(parent_path)
    _required(parent, dict(schema='LEO_GPU_INCREMENTAL_PATCH_V1', engineering_revision=FIX3),
              'CHECKPOINT_AMENDMENT_ORIGINAL_FIX3_IDENTITY_MISMATCH')
    parents = parent.get('files')
    if not isinstance(parents, list) or not 1 <= len(parents) <= 128:
        raise ValueError('Finite original FIX3 source inventory required')
    parent_files = {}
    for row in parents:
        if not isinstance(row, dict) or not {'path', 'after'} <= set(row):
            raise ValueError('Invalid original FIX3 file record')
        path = row['path']; inside(root, path)
        if path in parent_files:
            raise ValueError('Duplicate original FIX3 source')
        _fingerprint_shape(row['after'])
        parent_files[path] = row['after']
    protected = {row['path'] for key in ('source_anchors', 'immutable_evidence')
                 for row in parent.get(key, [])}

    rows = manifest.get('files')
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_FILES:
        raise ValueError('Finite nonempty checkpoint amendment source inventory required')
    changed = {}
    for row in rows:
        if (not isinstance(row, dict)
                or not {'path', 'before', 'after', 'payload', 'mode'} <= set(row)):
            raise ValueError('Incomplete checkpoint source transition')
        relative = row['path']; inside(root, relative)
        if (relative in changed or relative in protected
                or relative == 'launcher/fix2_chain.py'
                or not relative.startswith(('launcher/', 'src/tmc_net/', 'suites/tmc_compact/', 'tools/', 'tests/', 'deploy/'))):
            raise ValueError('Duplicate/protected/out-of-scope amendment target: ' + relative)
        if (row['payload'] != 'payload/' + relative or type(row['mode']) is not int
                or row['mode'] not in (0o644, 0o755)):
            raise ValueError('Exact ordinary payload path/mode required')
        _fingerprint_shape(row['before'], nullable=True)
        _fingerprint_shape(row['after'])
        if row['before'] == row['after']:
            raise ValueError('Unchanged source does not belong in amendment transitions')
        if relative in parent_files and row['before'] != parent_files[relative]:
            raise RuntimeError('CHECKPOINT_AMENDMENT_DOES_NOT_CONTINUE_FIX3: ' + relative)
        changed[relative] = row
    if not REQUIRED_FILES <= set(changed):
        raise ValueError('Checkpoint repair, recovery, source chain and GPU gate must be installed together')
    if sum(row['after']['bytes'] for row in changed.values()) > 16 * 1024 * 1024:
        raise ValueError('Checkpoint amendment payload exceeds bounded size')

    transaction = read(inside(root, AMEND + '/transaction.json'))
    _required(transaction, dict(schema=TRANSACTION_SCHEMA, engineering_revision=REVISION,
        manifest_digest=digest, status='APPLIED_COMPLETE'), 'CHECKPOINT_AMENDMENT_TRANSACTION_INCOMPLETE')
    installed = transaction.get('files')
    if not isinstance(installed, dict) or set(installed) != set(changed):
        raise RuntimeError('CHECKPOINT_AMENDMENT_TRANSACTION_FILE_SET_MISMATCH')
    protected_paths = {FIX3_STATE + '/' + name for name in
        ('CHANGED_FILES.json', 'transaction.json', 'ENGINEERING_VERIFICATION.json', 'GPU_QUALIFICATION.json')}
    preserved = transaction.get('preserved_predecessor_evidence')
    if not isinstance(preserved, dict) or set(preserved) != protected_paths:
        raise RuntimeError('CHECKPOINT_AMENDMENT_ORIGINAL_EVIDENCE_INVENTORY_MISMATCH')
    for relative, expected_file in preserved.items():
        _fingerprint_shape(expected_file)
        if not _exact(inside(root, relative), expected_file):
            raise RuntimeError('CHECKPOINT_AMENDMENT_ORIGINAL_EVIDENCE_CHANGED: ' + relative)
    for relative, row in changed.items():
        if not isinstance(installed[relative], dict) or set(installed[relative]) != {'backup_ready', 'installed'}:
            raise RuntimeError('CHECKPOINT_AMENDMENT_TRANSACTION_FILE_RECORD_MISMATCH: ' + relative)
        _required(installed[relative], dict(backup_ready=True, installed=True),
                  'CHECKPOINT_AMENDMENT_FILE_NOT_INSTALLED: ' + relative)
        if not _exact(r1_source(relative), row['after']):
            raise RuntimeError('CHECKPOINT_AMENDMENT_SOURCE_DRIFT: ' + relative)
        if not _exact(inside(root, AMEND + '/backups/' + relative), row['before']):
            raise RuntimeError('CHECKPOINT_AMENDMENT_BEFORE_BACKUP_DRIFT: ' + relative)

    effective_path = inside(root, AMEND + '/EFFECTIVE_SOURCE_MANIFEST.json')
    effective = read(effective_path)
    effective_digest = fingerprint(effective_path)['sha256']
    _required(effective, dict(schema=EFFECTIVE_SCHEMA, engineering_revision=REVISION,
        base_fix3_manifest_digest=FIX3_DIGEST, amendment_manifest_digest=digest),
        'CHECKPOINT_EFFECTIVE_MANIFEST_IDENTITY_MISMATCH')
    effective_rows = effective.get('files')
    if not isinstance(effective_rows, list) or not 1 <= len(effective_rows) <= 256:
        raise ValueError('Finite effective source union required')
    actual = {}
    for row in effective_rows:
        if not isinstance(row, dict) or set(row) != {'path', 'after'}:
            raise ValueError('Exact effective {path,after} source record required')
        relative = row['path']; inside(root, relative)
        if relative in actual:
            raise ValueError('Duplicate effective source')
        _fingerprint_shape(row['after'])
        actual[relative] = row['after']
    expected = dict(parent_files)
    expected.update({relative: row['after'] for relative, row in changed.items()})
    if actual != expected:
        raise RuntimeError('CHECKPOINT_EFFECTIVE_SOURCE_UNION_MISMATCH')
    for relative, expected_file in expected.items():
        if not _exact(r1_source(relative), expected_file):
            raise RuntimeError('CHECKPOINT_EFFECTIVE_SOURCE_DRIFT: ' + relative)

    result = dict(engineering_revision=REVISION, revision=REVISION, manifest_digest=digest,
        effective_manifest_digest=effective_digest, base_fix3_manifest_digest=FIX3_DIGEST,
        source_matches=True, native_episodes=0, optimizer_updates=0,
        manifest_path=AMEND + '/CHANGED_FILES.json',
        effective_manifest_path=AMEND + '/EFFECTIVE_SOURCE_MANIFEST.json',
        transaction_path=AMEND + '/transaction.json',
        changed_files={relative: dict(before=row['before'], after=row['after'])
                       for relative, row in changed.items()})
    if require_receipt or optimizer is not None:
        receipt = read(inside(root, AMEND + '/ENGINEERING_VERIFICATION.json'))
        _required(receipt, dict(schema=VERIFICATION_SCHEMA, engineering_revision=REVISION,
            manifest_digest=digest, effective_manifest_digest=effective_digest,
            status='VERIFIED_OFFLINE', patch_status='APPLIED_COMPLETE', source_matches=True,
            tests_passed=True, native_episodes=0, optimizer_updates=0),
            'CHECKPOINT_AMENDMENT_OFFLINE_VERIFICATION_REQUIRED')
        result.update(status='VERIFIED_OFFLINE', tests_passed=True,
            verification_path=AMEND + '/ENGINEERING_VERIFICATION.json')
    else:
        result.update(status='SOURCE_MATCHES', tests_passed=None)
    if optimizer is not None:
        predecessor = {key: result[key] for key in
                       ('revision', 'engineering_revision', 'manifest_digest', 'effective_manifest_digest')}
        if predecessor != optimizer['predecessor_r1']:
            raise RuntimeError('OPTIMIZER_PREDECESSOR_R1_BINDING_MISMATCH')


        result['predecessor_r1'] = predecessor
        result['optimizer_amendment'] = optimizer
        for key in ('revision', 'engineering_revision', 'manifest_digest', 'effective_manifest_digest',
                    'manifest_path', 'effective_manifest_path', 'transaction_path',
                    'status', 'tests_passed'):
            result[key] = optimizer[key]
        result.pop('verification_path', None)
        if 'verification_path' in optimizer:
            result['verification_path'] = optimizer['verification_path']
    qpath = optimizer.get('qpath_amendment') if optimizer is not None else None
    if qpath is not None:
        predecessor = {key: optimizer[key] for key in
                       ('revision', 'manifest_digest', 'effective_manifest_digest')}
        if predecessor != qpath['predecessor_r3']:
            raise RuntimeError('QPATH_PREDECESSOR_R3_BINDING_MISMATCH')


        result['predecessor_r3'] = predecessor
        result['qpath_amendment'] = qpath
        for key in ('revision', 'engineering_revision', 'manifest_digest', 'effective_manifest_digest',
                    'manifest_path', 'effective_manifest_path', 'transaction_path',
                    'status', 'tests_passed', 'predecessor_r3_manifest_path',
                    'predecessor_r3_effective_manifest_path', 'predecessor_r3_qualification_path'):
            result[key] = qpath[key]
        result.pop('verification_path', None)
        if 'verification_path' in qpath:
            result['verification_path'] = qpath['verification_path']
    return result


def project_fix3_source(root, relative, *, _validated=None):
    root = Path(root).resolve()
    path = inside(root, relative)
    amendment = validate_amendment(root, require_receipt=False) if _validated is None else _validated
    if amendment is None:
        return path
    optimizer = amendment.get('optimizer_amendment')
    if optimizer is not None:
        path = _optimizer_helper().project_r1_source(root, relative, _validated=optimizer)
    transition = amendment['changed_files'].get(relative)
    if transition is None:
        return path
    if transition['before'] is None:
        raise RuntimeError('AMENDMENT_NEW_SOURCE_HAS_NO_FIX3_PREDECESSOR: ' + relative)
    backup = inside(root, AMEND + '/backups/' + relative)
    if not _exact(path, transition['after']) or not _exact(backup, transition['before']):
        raise RuntimeError('CHECKPOINT_FIX3_PROJECTION_DRIFT: ' + relative)
    return backup


def qualification_paths(root):
    root = Path(root).resolve()
    amendment = validate_amendment(root, require_receipt=True)
    if amendment is None:
        return (inside(root, FIX3_STATE + '/CHANGED_FILES.json'),
                inside(root, FIX3_STATE + '/GPU_QUALIFICATION.json'))
    manifest = inside(root, amendment['effective_manifest_path'])
    return manifest, manifest.parent / 'GPU_QUALIFICATION.json'
