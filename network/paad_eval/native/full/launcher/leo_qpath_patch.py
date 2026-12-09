from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import stat
import types

REVISION = 'RTX3090_SERVER_LEO_QPATH_RESUME_R5'
REV = REVISION
STATE = 'provenance/patches/' + REVISION
AMEND = STATE
BASE_RELEASE = 'RTX3090_SERVER_TMC_OBS_RIAL_R04_R31_R2'
FIX3 = 'RTX3090_SERVER_LEO_GPU_FIX3_R1'
FIX3_STATE = 'provenance/patches/' + FIX3
FIX3_DIGEST = '3eb499de4feab4de4b13e6cc05ba51da29c8f1b72829bc86de883a1e922d27fd'
R3_REVISION = 'RTX3090_SERVER_LEO_OPTIMIZER_READBACK_R3'
R3_STATE = FIX3_STATE + '/checkpoint_readback_r1/optimizer_readback_r3'
R3_DIGEST = '8e0523f0d24ae7e0ab082ffe5dbce891bfdd9af050e9565fc4acc6b48cf08b93'
R3_EFFECTIVE_DIGEST = 'e4abb7358e1a2e2282fab137f19d4c8f3ba72b808fce09e436c42752891bf07f'
R4_REVISION = 'RTX3090_SERVER_LEO_RESOURCE_GATE_R4'
R4_STATE = 'provenance/patches/' + R4_REVISION
R4_DIGEST = '7a59a60507afd36c59d3a07d8e2fb0b4329f9d8d9baf8a6f7aca53b79fa48531'
SCHEMA = 'LEO_QPATH_RESUME_PATCH_V1'
TRANSACTION_SCHEMA = 'LEO_QPATH_RESUME_TRANSACTION_V1'
EFFECTIVE_SCHEMA = 'LEO_QPATH_EFFECTIVE_SOURCE_MANIFEST_V1'
VERIFICATION_SCHEMA = 'LEO_QPATH_RESUME_VERIFICATION_V1'
RETENTION_STATE = 'provenance/patches/RTX3090_SERVER_LEO_ROLLING_CHECKPOINTS_R6'
_RETENTION_HELPER = None
MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_FILE_BYTES = 256 * 1024 * 1024
MAX_EFFECTIVE_FILES = 256
VENDOR_TARGET = 'vendor/upstream/satellite_routing/SimulationRL.py'
REQUIRED_FILES = {
    VENDOR_TARGET, 'launcher/leo_qpath_patch.py', 'launcher/leo_gpu_chain.py',
    'launcher/leo_checkpoint_patch.py', 'launcher/leo_optimizer_patch.py',
    'launcher/store.py', 'launcher/leo_fix2.py', 'launcher/coordinator.py',
    'launcher/process_safety.py',
    'launcher/leo_checkpoint_recovery.py', 'tools/leo_qpath_recover.py',
    'launcher/leo_resource_validation.py', 'tools/qualify_leo_gpu.py',
}
R4_FILES = {'launcher/leo_resource_validation.py', 'launcher/resources.py',
            'tools/prepare_server_resources.py'}
REQUIRED_SOURCE_ANCHORS = {
    'RESOURCE_MANIFEST.json', 'RELEASE_MANIFEST.json', 'TASK_COUNTS.json',
    'manifests/OBS_RIAL_FORMAL250_PLAN.jsonl', 'manifests/TMC_KNOWN_PLAN.jsonl',
    'launcher/common.py',
    'runs/R2_FIX1_2026-10-16T08-46-12.504156_00-00/tasks.jsonl',
}
REQUIRED_PREDECESSOR_EVIDENCE = {
    R3_STATE + '/' + name for name in
    ('CHANGED_FILES.json', 'EFFECTIVE_SOURCE_MANIFEST.json', 'transaction.json',
     'ENGINEERING_VERIFICATION.json', 'GPU_QUALIFICATION.json')
} | {
    R4_STATE + '/' + name for name in
    ('CHANGED_FILES.json', 'transaction.json', 'VERIFICATION.json')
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
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_JSON_BYTES:
        raise ValueError('Bounded regular JSON required: ' + str(path))
    return json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=_unique)


def fingerprint(path):
    path = Path(path)
    if path.is_symlink():
        raise ValueError('Symlink source forbidden')
    before = path.stat()
    if not stat.S_ISREG(before.st_mode) or before.st_size > MAX_FILE_BYTES:
        raise ValueError('Bounded regular source/anchor required: ' + str(path))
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
            or type(value['bytes']) is not int or not 0 <= value['bytes'] <= MAX_FILE_BYTES
            or not isinstance(value['sha256'], str)
            or re.fullmatch(r'[0-9a-f]{64}', value['sha256']) is None):
        raise ValueError('Exact finite SHA256/byte fingerprint required')


def exact(path, expected):
    path = Path(path)
    if expected is None:
        return not path.exists() and not path.is_symlink()
    return path.is_file() and not path.is_symlink() and fingerprint(path) == expected


def _required(value, expected, message):
    if (not isinstance(value, dict) or any(value.get(key) != item
            or type(value.get(key)) is not type(item) for key, item in expected.items())):
        raise RuntimeError(message)


def _bases():
    return dict(base_r3_manifest_digest=R3_DIGEST,
                base_r3_effective_manifest_digest=R3_EFFECTIVE_DIGEST,
                base_r4_manifest_digest=R4_DIGEST)


def _rows(root, rows):
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_EFFECTIVE_FILES:
        raise ValueError('Finite effective source inventory required')
    result = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {'path', 'after'}:
            raise ValueError('Exact effective {path,after} records required')
        relative = row['path']; inside(root, relative)
        if relative in result:
            raise ValueError('Duplicate effective source')
        _fingerprint_shape(row['after'])
        result[relative] = row['after']
    return result


def _anchors(root, rows, label):
    if not isinstance(rows, list) or len(rows) > 256:
        raise ValueError('Explicit finite ' + label + ' required')
    result = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {'path', 'bytes', 'sha256'}:
            raise ValueError('Exact source/evidence/support fingerprint required')
        relative = row['path']; inside(root, relative)
        if relative in result:
            raise ValueError('Duplicate ' + label + ' path: ' + relative)
        identity = {key: row[key] for key in ('bytes', 'sha256')}
        _fingerprint_shape(identity)
        result[relative] = identity
    return result


def _parent_sources(root):

    for relative, digest in (
            (R3_STATE + '/CHANGED_FILES.json', R3_DIGEST),
            (R3_STATE + '/EFFECTIVE_SOURCE_MANIFEST.json', R3_EFFECTIVE_DIGEST),
            (R4_STATE + '/CHANGED_FILES.json', R4_DIGEST)):
        if fingerprint(inside(root, relative))['sha256'] != digest:
            raise RuntimeError('QPATH_ORIGINAL_MANIFEST_CHANGED: ' + relative)
    parent = read(inside(root, R3_STATE + '/EFFECTIVE_SOURCE_MANIFEST.json'))
    _required(parent, dict(schema='LEO_OPTIMIZER_EFFECTIVE_SOURCE_MANIFEST_V1',
        engineering_revision=R3_REVISION, amendment_manifest_digest=R3_DIGEST),
        'QPATH_ORIGINAL_R3_EFFECTIVE_IDENTITY_MISMATCH')
    sources = _rows(root, parent.get('files'))
    r4 = read(inside(root, R4_STATE + '/CHANGED_FILES.json'))
    _required(r4, dict(schema='LEO_RESOURCE_GATE_PATCH_V1', engineering_revision=R4_REVISION,
        base_r3_manifest_digest=R3_DIGEST, base_r3_effective_manifest_digest=R3_EFFECTIVE_DIGEST),
        'QPATH_ORIGINAL_R4_IDENTITY_MISMATCH')
    rows = r4.get('files')
    if (not isinstance(rows, list) or len(rows) != len(R4_FILES)
            or {row.get('path') for row in rows if isinstance(row, dict)} != R4_FILES):
        raise ValueError('Exact original R4 resource-checker inventory required')
    for row in rows:
        relative = row['path']; inside(root, relative)
        _fingerprint_shape(row.get('after'))
        if relative in sources and row.get('before') != sources[relative]:
            raise RuntimeError('QPATH_R4_DOES_NOT_CONTINUE_R3: ' + relative)
        sources[relative] = row['after']
    return sources


def validate_manifest(root, manifest):
    root = Path(root).resolve()
    _required(manifest, dict(schema=SCHEMA, engineering_revision=REVISION,
        base_release_id=BASE_RELEASE, **_bases()), 'QPATH_AMENDMENT_IDENTITY_MISMATCH')
    parent = _parent_sources(root)
    rows = manifest.get('files')
    if not isinstance(rows, list) or len(rows) != len(REQUIRED_FILES):
        raise ValueError('The thirteen reviewed QPath/resume targets are required together')
    changed = {}
    for row in rows:
        if not isinstance(row, dict) or not {'path', 'before', 'after', 'payload', 'mode'} <= set(row):
            raise ValueError('Incomplete QPath source transition')
        relative = row['path']; inside(root, relative)
        if relative in changed or relative not in REQUIRED_FILES:
            raise ValueError('Duplicate/out-of-scope QPath source target')
        if (row['payload'] != 'payload/' + relative or type(row['mode']) is not int
                or row['mode'] != 0o644):
            raise ValueError('Exact ordinary source payload path/mode required')
        _fingerprint_shape(row['before'], nullable=True); _fingerprint_shape(row['after'])
        if (row['before'] != parent.get(relative) or row['before'] == row['after']
                or row['after']['bytes'] > MAX_JSON_BYTES):
            raise RuntimeError('QPATH_SOURCE_DOES_NOT_CONTINUE_R3_R4: ' + relative)
        changed[relative] = row
    if set(changed) != REQUIRED_FILES or sum(row['after']['bytes'] for row in changed.values()) > 32 * 1024 * 1024:
        raise ValueError('Incomplete/oversized QPath source payload')
    for label, required in (('source_anchors', REQUIRED_SOURCE_ANCHORS),
                            ('immutable_evidence', REQUIRED_PREDECESSOR_EVIDENCE)):
        anchors = _anchors(root, manifest.get(label), label)
        if not required <= set(anchors) or set(anchors) & set(changed):
            raise ValueError('Required unchanged ' + label + ' omitted or overwritten')
        if label == 'immutable_evidence' and any(
                not relative.startswith((FIX3_STATE + '/', R4_STATE + '/'))
                or relative.startswith(STATE + '/') for relative in anchors):
            raise ValueError('Out-of-scope predecessor evidence')
    support = _anchors(root, manifest.get('package_support'), 'package_support')
    verification = manifest.get('verification', {})
    tests = verification.get('test_files')
    if (not isinstance(tests, list) or not 1 <= len(tests) <= 32 or len(set(tests)) != len(tests)
            or any(not isinstance(name, str) or not re.fullmatch(r'(?:tests/)?test_[A-Za-z0-9_]+\.py', name) for name in tests)
            or not set(tests) <= set(support)):
        raise ValueError('Finite explicit package-side validation tests required')
    _required(verification, dict(native_episodes=0, optimizer_updates=0),
              'QPATH_OFFLINE_TEST_SCOPE_REQUIRED')
    return changed


def effective_manifest(root, manifest):
    changed = validate_manifest(root, manifest)
    sources = _parent_sources(root)
    sources.update({relative: row['after'] for relative, row in changed.items()})
    return dict(schema=EFFECTIVE_SCHEMA, engineering_revision=REVISION, **_bases(),
        files=[dict(path=relative, after=identity) for relative, identity in sorted(sources.items())])


def _parent_receipts(root):
    _required(read(inside(root, R3_STATE + '/transaction.json')),
        dict(schema='LEO_OPTIMIZER_READBACK_TRANSACTION_V1', engineering_revision=R3_REVISION,
             manifest_digest=R3_DIGEST, status='APPLIED_COMPLETE'),
        'QPATH_ORIGINAL_R3_TRANSACTION_REQUIRED')
    _required(read(inside(root, R3_STATE + '/ENGINEERING_VERIFICATION.json')),
        dict(schema='LEO_OPTIMIZER_READBACK_VERIFICATION_V1', engineering_revision=R3_REVISION,
             manifest_digest=R3_DIGEST, effective_manifest_digest=R3_EFFECTIVE_DIGEST,
             status='VERIFIED_OFFLINE', patch_status='APPLIED_COMPLETE',
             source_matches=True, tests_passed=True, native_episodes=0, optimizer_updates=0),
        'QPATH_ORIGINAL_R3_VERIFICATION_REQUIRED')
    qualification = read(inside(root, R3_STATE + '/GPU_QUALIFICATION.json'))
    _required(qualification,
        dict(schema='LEO_GPU_QUALIFICATION_R1', engineering_revision=FIX3, status='PASS',
             native_episodes=0, experiment_optimizer_updates=0, actual_synthetic_optimizer_updates=116),
        'QPATH_ORIGINAL_R3_GPU_EVIDENCE_REQUIRED')
    _required(qualification.get('source_manifest'),
        dict(path=R3_STATE + '/EFFECTIVE_SOURCE_MANIFEST.json', sha256=R3_EFFECTIVE_DIGEST),
        'QPATH_ORIGINAL_R3_GPU_SOURCE_CHANGED')
    _required(read(inside(root, R4_STATE + '/transaction.json')),
        dict(schema='LEO_RESOURCE_GATE_TRANSACTION_V1', engineering_revision=R4_REVISION,
             manifest_digest=R4_DIGEST, status='APPLIED_COMPLETE'),
        'QPATH_ORIGINAL_R4_TRANSACTION_REQUIRED')
    _required(read(inside(root, R4_STATE + '/VERIFICATION.json')),
        dict(status='VERIFIED_OFFLINE', manifest_digest=R4_DIGEST, tests_passed=True,
             native_episodes=0, optimizer_updates=0), 'QPATH_ORIGINAL_R4_VERIFICATION_REQUIRED')


def _retention_helper():
    global _RETENTION_HELPER
    if _RETENTION_HELPER is None:
        path = Path(__file__).with_name('leo_retention_patch.py')
        module = types.ModuleType('_leo_retention_patch_contract')
        module.__file__ = str(path)
        exec(compile(path.read_bytes(), str(path), 'exec'), module.__dict__)
        _RETENTION_HELPER = module
    return _RETENTION_HELPER


def validate_amendment(root, require_receipt=True):
    root = Path(root).resolve()
    directory = inside(root, STATE)
    if not directory.exists():
        return None
    if not directory.is_dir():
        raise RuntimeError('QPATH_AMENDMENT_STATE_IS_NOT_A_DIRECTORY')
    retention = (_retention_helper().validate_amendment(root, require_receipt=require_receipt)
                 if inside(root, RETENTION_STATE).exists() else None)

    def r5_source(relative):
        return (_retention_helper().project_r5_source(root, relative, _validated=retention)
                if retention is not None else inside(root, relative))

    manifest_path = inside(root, STATE + '/CHANGED_FILES.json')
    manifest_fp = fingerprint(manifest_path)
    manifest = read(manifest_path)
    digest = manifest_fp['sha256']
    changed = validate_manifest(root, manifest)
    transaction_path = inside(root, STATE + '/transaction.json')
    transaction_fp = fingerprint(transaction_path)
    transaction = read(transaction_path)
    _required(transaction, dict(schema=TRANSACTION_SCHEMA, engineering_revision=REVISION,
        manifest_digest=digest, status='APPLIED_COMPLETE'), 'QPATH_AMENDMENT_TRANSACTION_INCOMPLETE')
    installed = transaction.get('files')
    if not isinstance(installed, dict) or set(installed) != set(changed):
        raise RuntimeError('QPATH_AMENDMENT_TRANSACTION_FILE_SET_MISMATCH')
    preserved = _anchors(root, manifest['immutable_evidence'], 'immutable_evidence')
    if transaction.get('preserved_predecessor_evidence') != preserved:
        raise RuntimeError('QPATH_PREDECESSOR_EVIDENCE_INVENTORY_MISMATCH')
    for relative, expected in preserved.items():
        if not exact(inside(root, relative), expected):
            raise RuntimeError('QPATH_ORIGINAL_EVIDENCE_CHANGED: ' + relative)
    _parent_receipts(root)
    source_anchors = _anchors(root, manifest['source_anchors'], 'source_anchors')
    for relative, identity in source_anchors.items():
        if not exact(inside(root, relative), identity):
            raise RuntimeError('QPATH_SCIENCE_SOURCE_ANCHOR_CHANGED: ' + relative)
    for relative, row in changed.items():
        record = installed[relative]
        if not isinstance(record, dict) or set(record) != {'backup_ready', 'installed'}:
            raise RuntimeError('QPATH_TRANSACTION_FILE_RECORD_MISMATCH: ' + relative)
        _required(record, dict(backup_ready=True, installed=True), 'QPATH_FILE_NOT_INSTALLED: ' + relative)
        if not exact(r5_source(relative), row['after']):
            raise RuntimeError('QPATH_SOURCE_DRIFT: ' + relative)
        if not exact(inside(root, STATE + '/backups/' + relative), row['before']):
            raise RuntimeError('QPATH_BEFORE_BACKUP_DRIFT: ' + relative)
    effective_path = inside(root, STATE + '/EFFECTIVE_SOURCE_MANIFEST.json')
    effective_fp = fingerprint(effective_path)
    effective = read(effective_path)
    _required(effective, dict(schema=EFFECTIVE_SCHEMA, engineering_revision=REVISION,
        amendment_manifest_digest=digest, **_bases()), 'QPATH_EFFECTIVE_IDENTITY_MISMATCH')
    actual = _rows(root, effective.get('files'))
    expected = _parent_sources(root)
    expected.update({relative: row['after'] for relative, row in changed.items()})
    if actual != expected:
        raise RuntimeError('QPATH_EFFECTIVE_SOURCE_UNION_MISMATCH')
    for relative, identity in expected.items():
        if not exact(r5_source(relative), identity):
            raise RuntimeError('QPATH_EFFECTIVE_SOURCE_DRIFT: ' + relative)
    result = dict(revision=REVISION, engineering_revision=REVISION,
        manifest_digest=digest, effective_manifest_digest=effective_fp['sha256'],
        source_matches=True, native_episodes=0, optimizer_updates=0,
        manifest_path=STATE + '/CHANGED_FILES.json',
        effective_manifest_path=STATE + '/EFFECTIVE_SOURCE_MANIFEST.json',
        transaction_path=STATE + '/transaction.json',
        predecessor_r3=dict(revision=R3_REVISION, manifest_digest=R3_DIGEST,
                            effective_manifest_digest=R3_EFFECTIVE_DIGEST),
        predecessor_r3_manifest_path=R3_STATE + '/CHANGED_FILES.json',
        predecessor_r3_effective_manifest_path=R3_STATE + '/EFFECTIVE_SOURCE_MANIFEST.json',
        predecessor_r3_qualification_path=R3_STATE + '/GPU_QUALIFICATION.json',
        predecessor_r4=dict(revision=R4_REVISION, manifest_digest=R4_DIGEST),
        changed_files={relative: dict(before=row['before'], after=row['after'])
                       for relative, row in changed.items()})
    if require_receipt or retention is not None:
        verification_path = inside(root, STATE + '/VERIFICATION.json')
        verification_fp = fingerprint(verification_path)
        _required(read(verification_path), dict(schema=VERIFICATION_SCHEMA,
            engineering_revision=REVISION, manifest_digest=digest,
            effective_manifest_digest=effective_fp['sha256'], status='VERIFIED_OFFLINE',
            patch_status='APPLIED_COMPLETE', source_matches=True, tests_passed=True,
            native_episodes=0, optimizer_updates=0), 'QPATH_OFFLINE_VERIFICATION_REQUIRED')
        result.update(status='VERIFIED_OFFLINE', tests_passed=True,
                      verification_path=STATE + '/VERIFICATION.json')
    else:
        result.update(status='SOURCE_MATCHES', tests_passed=None)

    for path, identity in ((manifest_path, manifest_fp), (transaction_path, transaction_fp),
                           (effective_path, effective_fp)):
        if not exact(path, identity):
            raise RuntimeError('QPATH_METADATA_CHANGED_DURING_VALIDATION: ' + str(path))
    if (require_receipt or retention is not None) and not exact(verification_path, verification_fp):
        raise RuntimeError('QPATH_VERIFICATION_CHANGED_DURING_VALIDATION')
    if retention is not None:
        predecessor = {key: result[key] for key in
                       ('revision', 'manifest_digest', 'effective_manifest_digest')}
        if predecessor != retention['predecessor_r5']:
            raise RuntimeError('RETENTION_PREDECESSOR_R5_BINDING_MISMATCH')


        result['retention_amendment'] = retention
        for key in ('revision', 'engineering_revision', 'manifest_digest', 'effective_manifest_digest',
                    'manifest_path', 'effective_manifest_path', 'transaction_path',
                    'status', 'tests_passed', 'predecessor_r5', 'predecessor_r5_manifest_path',
                    'predecessor_r5_effective_manifest_path', 'predecessor_r5_qualification_path',
                    'predecessor_r5_qualification_fingerprint', 'predecessor_r5_qualification_status'):
            result[key] = retention[key]
        result.pop('verification_path', None)
        if 'verification_path' in retention:
            result['verification_path'] = retention['verification_path']
    return result


def project_r3_source(root, relative, *, _validated=None):
    root = Path(root).resolve()
    path = inside(root, relative)
    child = validate_amendment(root, require_receipt=False) if _validated is None else _validated
    if child is None:
        return path
    retention = child.get('retention_amendment')
    if retention is not None:
        path = _retention_helper().project_r5_source(root, relative, _validated=retention)
    transition = child['changed_files'].get(relative)
    if transition is None:
        return path
    if transition['before'] is None:
        raise RuntimeError('QPATH_NEW_SOURCE_HAS_NO_R3_PREDECESSOR: ' + relative)
    backup = inside(root, STATE + '/backups/' + relative)
    if not exact(path, transition['after']) or not exact(backup, transition['before']):
        raise RuntimeError('QPATH_R3_PROJECTION_DRIFT: ' + relative)
    return backup
