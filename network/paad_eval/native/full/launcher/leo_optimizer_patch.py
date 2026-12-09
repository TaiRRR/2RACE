from __future__ import annotations

import hashlib
import types
import json
from pathlib import Path, PurePosixPath
import re
import stat

REVISION = 'RTX3090_SERVER_LEO_OPTIMIZER_READBACK_R3'
REV = REVISION
FIX3 = 'RTX3090_SERVER_LEO_GPU_FIX3_R1'
FIX3_STATE = 'provenance/patches/' + FIX3
R1_REVISION = 'RTX3090_SERVER_LEO_CHECKPOINT_READBACK_R1'
R1_STATE = FIX3_STATE + '/checkpoint_readback_r1'
STATE = R1_STATE + '/optimizer_readback_r3'
AMEND = STATE
QPATH_STATE = 'provenance/patches/RTX3090_SERVER_LEO_QPATH_RESUME_R5'
_QPATH_HELPER = None
_QPATH_UNSET = object()
FIX3_DIGEST = '3eb499de4feab4de4b13e6cc05ba51da29c8f1b72829bc86de883a1e922d27fd'
R1_DIGEST = '64e05083d56f4c7f38dd82b55c87f9a4bf2f3b1e8439e9ad28e72cc38b091cb8'
R1_EFFECTIVE_DIGEST = '4082991c54898beebfef69d622c43d4d501df445cddbb000515af7cd0ce7cfaf'
SCHEMA = 'LEO_OPTIMIZER_READBACK_PATCH_V1'
TRANSACTION_SCHEMA = 'LEO_OPTIMIZER_READBACK_TRANSACTION_V1'
EFFECTIVE_SCHEMA = 'LEO_OPTIMIZER_EFFECTIVE_SOURCE_MANIFEST_V1'
VERIFICATION_SCHEMA = 'LEO_OPTIMIZER_READBACK_VERIFICATION_V1'
MAX_SOURCE_BYTES = 8 * 1024 * 1024
MAX_EFFECTIVE_FILES = 256
MAX_PRESERVED_FILES = 128
REQUIRED_FILES = {
    'launcher/launch_guard.py', 'launcher/leo_checkpoint_patch.py',
    'launcher/leo_optimizer_patch.py', 'launcher/leo_checkpoint_recovery.py',
    'src/tmc_net/leo_checkpoint.py', 'src/tmc_net/leo_h5_optimizer.py',
}
REQUIRED_PREDECESSOR_EVIDENCE = {
    FIX3_STATE + '/' + name for name in
    ('CHANGED_FILES.json', 'transaction.json', 'ENGINEERING_VERIFICATION.json', 'GPU_QUALIFICATION.json')
} | {
    R1_STATE + '/' + name for name in
    ('CHANGED_FILES.json', 'EFFECTIVE_SOURCE_MANIFEST.json', 'transaction.json',
     'ENGINEERING_VERIFICATION.json', 'GPU_QUALIFICATION.json')
}
RUNNER_FILES = {
    'RUNNER_EVIDENCE.json', 'original_67.command.json', 'original_67.stdout.log',
    'original_67.stderr.log', 'installed_h5.command.json',
    'installed_h5.stdout.log', 'installed_h5.stderr.log',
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
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError('Duplicate JSON key: ' + key)
        value[key] = item
    return value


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
    return dict(bytes=before.st_size, sha256=digest.hexdigest())


def _fingerprint_shape(value, *, nullable=False):
    if nullable and value is None:
        return
    if (not isinstance(value, dict) or set(value) != {'bytes', 'sha256'}
            or type(value['bytes']) is not int or not 0 <= value['bytes'] <= MAX_SOURCE_BYTES
            or not isinstance(value['sha256'], str)
            or re.fullmatch(r'[0-9a-f]{64}', value['sha256']) is None):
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


def _rows(root, rows):
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_EFFECTIVE_FILES:
        raise ValueError('Finite effective source inventory required')
    result = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {'path', 'after'}:
            raise ValueError('Exact effective {path,after} records required')
        relative = row['path']
        inside(root, relative)
        if relative in result:
            raise ValueError('Duplicate effective source')
        _fingerprint_shape(row['after'])
        result[relative] = row['after']
    return result


def _preserved_path(relative, parent_files):
    if relative in REQUIRED_PREDECESSOR_EVIDENCE:
        return True
    prefix = R1_STATE + '/'
    if not relative.startswith(prefix):
        return False
    remainder = relative[len(prefix):]
    if remainder.startswith('backups/'):
        return remainder[len('backups/'):] in parent_files
    if re.fullmatch(r'validation_[A-Za-z0-9_-]+\.json', remainder):
        return True
    parts = PurePosixPath(remainder).parts
    return (len(parts) == 3 and parts[0] == 'validation_runner_r2'
            and re.fullmatch(r'[A-Za-z0-9_.-]{1,120}', parts[1]) is not None
            and parts[2] in RUNNER_FILES)


def _parent_receipts(root):


    _required(read(inside(root, FIX3_STATE + '/ENGINEERING_VERIFICATION.json')),
        dict(engineering_revision=FIX3, manifest_digest=FIX3_DIGEST, status='VERIFIED_OFFLINE',
             patch_status='APPLIED_COMPLETE', source_matches=True, tests_passed=True,
             native_episodes=0, optimizer_updates=0,
             qualification='ENGINEERING_OFFLINE_ONLY_NOT_GPU_OR_SCIENTIFIC_TRIAL'),
        'OPTIMIZER_ORIGINAL_FIX3_VERIFICATION_REQUIRED')
    _required(read(inside(root, R1_STATE + '/transaction.json')),
        dict(schema='LEO_CHECKPOINT_READBACK_TRANSACTION_V1', engineering_revision=R1_REVISION,
             manifest_digest=R1_DIGEST, status='APPLIED_COMPLETE'),
        'OPTIMIZER_ORIGINAL_R1_TRANSACTION_REQUIRED')
    verification = read(inside(root, R1_STATE + '/ENGINEERING_VERIFICATION.json'))
    _required(verification,
        dict(schema='LEO_CHECKPOINT_READBACK_VERIFICATION_V1', engineering_revision=R1_REVISION,
             manifest_digest=R1_DIGEST, effective_manifest_digest=R1_EFFECTIVE_DIGEST,
             status='VERIFIED_OFFLINE', patch_status='APPLIED_COMPLETE',
             source_matches=True, tests_passed=True, native_episodes=0, optimizer_updates=0),
        'OPTIMIZER_ORIGINAL_R1_VERIFICATION_REQUIRED')
    independent = verification.get('independent_runner')
    if independent is not None:
        if not isinstance(independent, dict) or not isinstance(independent.get('evidence'), dict):
            raise ValueError('Original R2 runner evidence is malformed')
        evidence = independent['evidence']
        relative = evidence.get('path')
        if (not isinstance(relative, str) or not relative.startswith(R1_STATE + '/validation_runner_r2/')
                or not relative.endswith('/RUNNER_EVIDENCE.json')
                or not _preserved_path(relative, {})):
            raise ValueError('Original R2 runner evidence path is outside its finite scope')
        expected = {key: evidence.get(key) for key in ('bytes', 'sha256')}
        _fingerprint_shape(expected)
        if not _exact(inside(root, relative), expected):
            raise RuntimeError('OPTIMIZER_ORIGINAL_R2_RUNNER_EVIDENCE_CHANGED')
    qualification = read(inside(root, R1_STATE + '/GPU_QUALIFICATION.json'))
    _required(qualification,
        dict(schema='LEO_GPU_QUALIFICATION_R1', engineering_revision=FIX3, status='PASS',
             native_episodes=0, experiment_optimizer_updates=0, actual_synthetic_optimizer_updates=116),
        'OPTIMIZER_ORIGINAL_R1_GPU_EVIDENCE_REQUIRED')
    _required(qualification.get('source_manifest'),
        dict(path=R1_STATE + '/EFFECTIVE_SOURCE_MANIFEST.json', sha256=R1_EFFECTIVE_DIGEST),
        'OPTIMIZER_ORIGINAL_R1_GPU_SOURCE_CHANGED')


def _qpath_helper():
    global _QPATH_HELPER
    if _QPATH_HELPER is None:
        path = Path(__file__).with_name('leo_qpath_patch.py')
        module = types.ModuleType('_leo_qpath_patch_contract')
        module.__file__ = str(path)
        exec(compile(path.read_bytes(), str(path), 'exec'), module.__dict__)
        _QPATH_HELPER = module
    return _QPATH_HELPER


def _qpath_amendment(root, require_receipt):
    if not inside(root, QPATH_STATE).exists():
        return None
    return _qpath_helper().validate_amendment(root, require_receipt=require_receipt)


def validate_optimizer_amendment(root, require_receipt=True, *, _qpath=_QPATH_UNSET):
    root = Path(root).resolve()
    qpath = (_qpath_amendment(root, require_receipt) if _qpath is _QPATH_UNSET else _qpath)

    def r3_source(relative):
        return (_qpath_helper().project_r3_source(root, relative, _validated=qpath)
                if qpath is not None else inside(root, relative))
    directory = inside(root, STATE)
    if not directory.exists():
        return None
    if not directory.is_dir():
        raise RuntimeError('OPTIMIZER_AMENDMENT_STATE_IS_NOT_A_DIRECTORY')
    manifest_path = inside(root, STATE + '/CHANGED_FILES.json')
    manifest = read(manifest_path)
    digest = fingerprint(manifest_path)['sha256']
    bases = dict(base_fix3_manifest_digest=FIX3_DIGEST, base_checkpoint_manifest_digest=R1_DIGEST,
                 base_effective_manifest_digest=R1_EFFECTIVE_DIGEST)
    _required(manifest, dict(schema=SCHEMA, engineering_revision=REVISION, **bases),
              'OPTIMIZER_AMENDMENT_IDENTITY_MISMATCH')
    for relative, expected in (
            (FIX3_STATE + '/CHANGED_FILES.json', FIX3_DIGEST),
            (R1_STATE + '/CHANGED_FILES.json', R1_DIGEST),
            (R1_STATE + '/EFFECTIVE_SOURCE_MANIFEST.json', R1_EFFECTIVE_DIGEST)):
        if fingerprint(inside(root, relative))['sha256'] != expected:
            raise RuntimeError('OPTIMIZER_ORIGINAL_MANIFEST_CHANGED: ' + relative)
    parent = read(inside(root, R1_STATE + '/EFFECTIVE_SOURCE_MANIFEST.json'))
    _required(parent, dict(schema='LEO_EFFECTIVE_SOURCE_MANIFEST_V1',
        engineering_revision=R1_REVISION, base_fix3_manifest_digest=FIX3_DIGEST,
        amendment_manifest_digest=R1_DIGEST), 'OPTIMIZER_ORIGINAL_EFFECTIVE_IDENTITY_MISMATCH')
    parent_files = _rows(root, parent.get('files'))
    rows = manifest.get('files')
    if not isinstance(rows, list) or len(rows) != len(REQUIRED_FILES):
        raise ValueError('The six reviewed optimizer-reader targets are required together')
    changed = {}
    for row in rows:
        if not isinstance(row, dict) or not {'path', 'before', 'after', 'payload', 'mode'} <= set(row):
            raise ValueError('Incomplete optimizer source transition')
        relative = row['path']
        inside(root, relative)
        if relative in changed or relative not in REQUIRED_FILES:
            raise ValueError('Duplicate/out-of-scope optimizer source target')
        if (row['payload'] != 'payload/' + relative or type(row['mode']) is not int
                or row['mode'] != 0o644):
            raise ValueError('Exact ordinary source payload path/mode required')
        _fingerprint_shape(row['before'], nullable=True)
        _fingerprint_shape(row['after'])
        if row['before'] != parent_files.get(relative) or row['before'] == row['after']:
            raise RuntimeError('OPTIMIZER_SOURCE_DOES_NOT_CONTINUE_R1: ' + relative)
        changed[relative] = row
    if set(changed) != REQUIRED_FILES or sum(row['after']['bytes'] for row in changed.values()) > 16 * 1024 * 1024:
        raise ValueError('Incomplete/oversized optimizer source payload')
    transaction = read(inside(root, STATE + '/transaction.json'))
    _required(transaction, dict(schema=TRANSACTION_SCHEMA, engineering_revision=REVISION,
        manifest_digest=digest, status='APPLIED_COMPLETE'), 'OPTIMIZER_AMENDMENT_TRANSACTION_INCOMPLETE')
    installed = transaction.get('files')
    if not isinstance(installed, dict) or set(installed) != set(changed):
        raise RuntimeError('OPTIMIZER_AMENDMENT_TRANSACTION_FILE_SET_MISMATCH')
    preserved = transaction.get('preserved_predecessor_evidence')
    if (not isinstance(preserved, dict) or not REQUIRED_PREDECESSOR_EVIDENCE <= set(preserved)
            or len(preserved) > MAX_PRESERVED_FILES):
        raise RuntimeError('OPTIMIZER_ORIGINAL_EVIDENCE_INVENTORY_MISMATCH')
    for relative, expected in preserved.items():
        inside(root, relative)
        if not _preserved_path(relative, parent_files):
            raise ValueError('Unexpected predecessor evidence path: ' + relative)
        _fingerprint_shape(expected)
        if not _exact(inside(root, relative), expected):
            raise RuntimeError('OPTIMIZER_ORIGINAL_EVIDENCE_CHANGED: ' + relative)
    _parent_receipts(root)
    for relative, row in changed.items():
        record = installed[relative]
        if not isinstance(record, dict) or set(record) != {'backup_ready', 'installed'}:
            raise RuntimeError('OPTIMIZER_TRANSACTION_FILE_RECORD_MISMATCH: ' + relative)
        _required(record, dict(backup_ready=True, installed=True), 'OPTIMIZER_FILE_NOT_INSTALLED: ' + relative)
        if not _exact(r3_source(relative), row['after']):
            raise RuntimeError('OPTIMIZER_SOURCE_DRIFT: ' + relative)
        if not _exact(inside(root, STATE + '/backups/' + relative), row['before']):
            raise RuntimeError('OPTIMIZER_BEFORE_BACKUP_DRIFT: ' + relative)
    effective_path = inside(root, STATE + '/EFFECTIVE_SOURCE_MANIFEST.json')
    effective = read(effective_path)
    effective_digest = fingerprint(effective_path)['sha256']
    _required(effective, dict(schema=EFFECTIVE_SCHEMA, engineering_revision=REVISION,
        amendment_manifest_digest=digest, **bases), 'OPTIMIZER_EFFECTIVE_IDENTITY_MISMATCH')
    actual = _rows(root, effective.get('files'))
    expected = dict(parent_files)
    expected.update({relative: row['after'] for relative, row in changed.items()})
    if actual != expected:
        raise RuntimeError('OPTIMIZER_EFFECTIVE_SOURCE_UNION_MISMATCH')
    for relative, identity in expected.items():
        if not _exact(r3_source(relative), identity):
            raise RuntimeError('OPTIMIZER_EFFECTIVE_SOURCE_DRIFT: ' + relative)
    result = dict(revision=REVISION, engineering_revision=REVISION, manifest_digest=digest,
        effective_manifest_digest=effective_digest, source_matches=True,
        native_episodes=0, optimizer_updates=0,
        manifest_path=STATE + '/CHANGED_FILES.json',
        effective_manifest_path=STATE + '/EFFECTIVE_SOURCE_MANIFEST.json',
        transaction_path=STATE + '/transaction.json',
        predecessor_r1=dict(revision=R1_REVISION, engineering_revision=R1_REVISION,
            manifest_digest=R1_DIGEST, effective_manifest_digest=R1_EFFECTIVE_DIGEST),
        changed_files={relative: dict(before=row['before'], after=row['after'])
                       for relative, row in changed.items()})
    if require_receipt or qpath is not None:
        _required(read(inside(root, STATE + '/ENGINEERING_VERIFICATION.json')),
            dict(schema=VERIFICATION_SCHEMA, engineering_revision=REVISION,
                 manifest_digest=digest, effective_manifest_digest=effective_digest,
                 status='VERIFIED_OFFLINE', patch_status='APPLIED_COMPLETE',
                 source_matches=True, tests_passed=True, native_episodes=0, optimizer_updates=0),
            'OPTIMIZER_OFFLINE_VERIFICATION_REQUIRED')
        result.update(status='VERIFIED_OFFLINE', tests_passed=True,
                      verification_path=STATE + '/ENGINEERING_VERIFICATION.json')
    else:
        result.update(status='SOURCE_MATCHES', tests_passed=None)
    if qpath is not None:
        result['qpath_amendment'] = qpath
    return result


def project_r1_source(root, relative, *, _validated=None):
    root = Path(root).resolve()
    path = inside(root, relative)
    child = validate_optimizer_amendment(root, require_receipt=False) if _validated is None else _validated
    if child is None:
        return path
    qpath = child.get('qpath_amendment')
    if qpath is not None:
        path = _qpath_helper().project_r3_source(root, relative, _validated=qpath)
    transition = child['changed_files'].get(relative)
    if transition is None:
        return path
    if transition['before'] is None:
        raise RuntimeError('OPTIMIZER_NEW_SOURCE_HAS_NO_R1_PREDECESSOR: ' + relative)
    backup = inside(root, STATE + '/backups/' + relative)
    if not _exact(path, transition['after']) or not _exact(backup, transition['before']):
        raise RuntimeError('OPTIMIZER_R1_PROJECTION_DRIFT: ' + relative)
    return backup
