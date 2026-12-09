from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import stat

REVISION = 'RTX3090_SERVER_LEO_ROLLING_CHECKPOINTS_R6'
REV = REVISION
STATE = 'provenance/patches/' + REVISION
AMEND = STATE
BASE_RELEASE = 'RTX3090_SERVER_TMC_OBS_RIAL_R04_R31_R2'
R5_REVISION = 'RTX3090_SERVER_LEO_QPATH_RESUME_R5'
R5_STATE = 'provenance/patches/' + R5_REVISION
R5_DIGEST = '1338bb059e2a967a021dacc9dd0791d74e32e5f89c16470c2f75f66bf7015334'
R5_EFFECTIVE_DIGEST = 'c7495f6c30d43eea981fc55dbe82acd0aca1d3ff31117ef46c74e0b9231db82c'
FIX3 = 'RTX3090_SERVER_LEO_GPU_FIX3_R1'
FIX3_STATE = 'provenance/patches/' + FIX3
R3_REVISION = 'RTX3090_SERVER_LEO_OPTIMIZER_READBACK_R3'
R3_STATE = FIX3_STATE + '/checkpoint_readback_r1/optimizer_readback_r3'
R3_DIGEST = '8e0523f0d24ae7e0ab082ffe5dbce891bfdd9af050e9565fc4acc6b48cf08b93'
R3_EFFECTIVE_DIGEST = 'e4abb7358e1a2e2282fab137f19d4c8f3ba72b808fce09e436c42752891bf07f'
R4_STATE = 'provenance/patches/RTX3090_SERVER_LEO_RESOURCE_GATE_R4'
SCHEMA = 'LEO_ROLLING_CHECKPOINTS_PATCH_V1'
TRANSACTION_SCHEMA = 'LEO_ROLLING_CHECKPOINTS_TRANSACTION_V1'
EFFECTIVE_SCHEMA = 'LEO_ROLLING_CHECKPOINTS_EFFECTIVE_SOURCE_MANIFEST_V1'
VERIFICATION_SCHEMA = 'LEO_ROLLING_CHECKPOINTS_VERIFICATION_V1'
MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_FILE_BYTES = 256 * 1024 * 1024
MAX_EFFECTIVE_FILES = 256
REQUIRED_FILES = {
    'launcher/leo_retention_patch.py', 'launcher/leo_qpath_patch.py',
    'launcher/checkpoint_retention.py', 'tools/checkpoint_retention.py',
    'launcher/coordinator.py', 'launcher/leo_checkpoint_recovery.py',
    'tools/leo_qpath_recover.py', 'tools/qualify_leo_gpu.py',
    'launcher/process_safety.py',
}
REQUIRED_SOURCE_ANCHORS = {
    'RESOURCE_MANIFEST.json', 'RELEASE_MANIFEST.json', 'TASK_COUNTS.json',
    'manifests/OBS_RIAL_FORMAL250_PLAN.jsonl', 'manifests/TMC_KNOWN_PLAN.jsonl',
    'launcher/common.py',
    'runs/R2_FIX1_2026-10-16T08-46-12.504156_00-00/tasks.jsonl',
}
REQUIRED_PREDECESSOR_EVIDENCE = {
    R5_STATE + '/CHANGED_FILES.json',
    R5_STATE + '/EFFECTIVE_SOURCE_MANIFEST.json',
}
DYNAMIC_PREDECESSOR_EVIDENCE = {
    R5_STATE + '/transaction.json', R5_STATE + '/VERIFICATION.json',
}
OPTIONAL_QUALIFICATION_PATH = R5_STATE + '/GPU_QUALIFICATION.json'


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
    return dict(base_r5_manifest_digest=R5_DIGEST,
                base_r5_effective_manifest_digest=R5_EFFECTIVE_DIGEST)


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
            (R5_STATE + '/CHANGED_FILES.json', R5_DIGEST),
            (R5_STATE + '/EFFECTIVE_SOURCE_MANIFEST.json', R5_EFFECTIVE_DIGEST)):
        if fingerprint(inside(root, relative))['sha256'] != digest:
            raise RuntimeError('RETENTION_ORIGINAL_R5_MANIFEST_CHANGED: ' + relative)
    manifest = read(inside(root, R5_STATE + '/CHANGED_FILES.json'))
    _required(manifest, dict(schema='LEO_QPATH_RESUME_PATCH_V1',
        engineering_revision=R5_REVISION, base_release_id=BASE_RELEASE),
        'RETENTION_ORIGINAL_R5_IDENTITY_MISMATCH')
    effective = read(inside(root, R5_STATE + '/EFFECTIVE_SOURCE_MANIFEST.json'))
    _required(effective, dict(schema='LEO_QPATH_EFFECTIVE_SOURCE_MANIFEST_V1',
        engineering_revision=R5_REVISION, amendment_manifest_digest=R5_DIGEST,
        base_r3_manifest_digest=R3_DIGEST,
        base_r3_effective_manifest_digest=R3_EFFECTIVE_DIGEST),
        'RETENTION_ORIGINAL_R5_EFFECTIVE_IDENTITY_MISMATCH')


    return _rows(root, effective.get('files'))


def validate_manifest(root, manifest):
    root = Path(root).resolve()
    _required(manifest, dict(schema=SCHEMA, engineering_revision=REVISION,
        base_release_id=BASE_RELEASE, **_bases()), 'RETENTION_AMENDMENT_IDENTITY_MISMATCH')
    parent = _parent_sources(root)
    rows = manifest.get('files')
    if not isinstance(rows, list) or len(rows) != len(REQUIRED_FILES):
        raise ValueError('The nine reviewed rolling-checkpoint targets are required together')
    changed = {}
    for row in rows:
        if not isinstance(row, dict) or not {'path', 'before', 'after', 'payload', 'mode'} <= set(row):
            raise ValueError('Incomplete retention source transition')
        relative = row['path']; inside(root, relative)
        if relative in changed or relative not in REQUIRED_FILES:
            raise ValueError('Duplicate/out-of-scope retention source target')
        if (row['payload'] != 'payload/' + relative or type(row['mode']) is not int
                or row['mode'] != 0o644):
            raise ValueError('Exact ordinary retention payload path/mode required')
        _fingerprint_shape(row['before'], nullable=True); _fingerprint_shape(row['after'])
        if (row['before'] != parent.get(relative) or row['before'] == row['after']
                or row['after']['bytes'] > MAX_JSON_BYTES):
            raise RuntimeError('RETENTION_SOURCE_DOES_NOT_CONTINUE_R5: ' + relative)
        changed[relative] = row
    if (set(changed) != REQUIRED_FILES
            or sum(row['after']['bytes'] for row in changed.values()) > 32 * 1024 * 1024):
        raise ValueError('Incomplete/oversized retention source payload')
    predecessor = read(inside(root, R5_STATE + '/CHANGED_FILES.json'))
    inherited = _anchors(root, predecessor.get('immutable_evidence'), 'R5 immutable_evidence')
    for label, required in (('source_anchors', REQUIRED_SOURCE_ANCHORS),
                            ('immutable_evidence', REQUIRED_PREDECESSOR_EVIDENCE | set(inherited))):
        anchors = _anchors(root, manifest.get(label), label)
        if not required <= set(anchors) or set(anchors) & set(changed):
            raise ValueError('Required unchanged retention ' + label + ' omitted or overwritten')
        if label == 'immutable_evidence':
            if any(not relative.startswith((FIX3_STATE + '/', R4_STATE + '/', R5_STATE + '/'))
                   or relative.startswith(STATE + '/') for relative in anchors):
                raise ValueError('Out-of-scope retention predecessor evidence')
            if any(anchors.get(relative) != identity for relative, identity in inherited.items()):
                raise RuntimeError('RETENTION_INHERITED_EVIDENCE_IDENTITY_CHANGED')
    support = _anchors(root, manifest.get('package_support'), 'package_support')
    verification = manifest.get('verification', {})
    tests = verification.get('test_files')
    if (not isinstance(tests, list) or not 1 <= len(tests) <= 32 or len(set(tests)) != len(tests)
            or any(not isinstance(name, str) or not re.fullmatch(r'(?:tests/)?test_[A-Za-z0-9_]+\.py', name) for name in tests)
            or not set(tests) <= set(support)):
        raise ValueError('Finite explicit retention validation tests required')
    _required(verification, dict(native_episodes=0, optimizer_updates=0),
              'RETENTION_OFFLINE_TEST_SCOPE_REQUIRED')
    return changed


def effective_manifest(root, manifest):
    changed = validate_manifest(root, manifest)
    sources = _parent_sources(root)
    sources.update({relative: row['after'] for relative, row in changed.items()})
    return dict(schema=EFFECTIVE_SCHEMA, engineering_revision=REVISION, **_bases(),
        files=[dict(path=relative, after=identity) for relative, identity in sorted(sources.items())])


def _parent_receipts(root, preserved):
    _required(read(inside(root, R5_STATE + '/transaction.json')),
        dict(schema='LEO_QPATH_RESUME_TRANSACTION_V1', engineering_revision=R5_REVISION,
             manifest_digest=R5_DIGEST, status='APPLIED_COMPLETE'),
        'RETENTION_ORIGINAL_R5_TRANSACTION_REQUIRED')
    _required(read(inside(root, R5_STATE + '/VERIFICATION.json')),
        dict(schema='LEO_QPATH_RESUME_VERIFICATION_V1', engineering_revision=R5_REVISION,
             manifest_digest=R5_DIGEST, effective_manifest_digest=R5_EFFECTIVE_DIGEST,
             status='VERIFIED_OFFLINE', patch_status='APPLIED_COMPLETE',
             source_matches=True, tests_passed=True, native_episodes=0, optimizer_updates=0),
        'RETENTION_ORIGINAL_R5_VERIFICATION_REQUIRED')
    old_qualification = inside(root, OPTIONAL_QUALIFICATION_PATH)
    frozen = preserved.get(OPTIONAL_QUALIFICATION_PATH)
    if frozen is None:
        if old_qualification.exists():
            raise RuntimeError('RETENTION_UNFROZEN_R5_QUALIFICATION_APPEARED')
        return None
    qualification = read(old_qualification)
    _required(qualification, dict(schema='LEO_GPU_QUALIFICATION_R1', engineering_revision=FIX3,
        native_episodes=0, experiment_optimizer_updates=0), 'RETENTION_ORIGINAL_R5_GPU_EVIDENCE_REQUIRED')
    _required(qualification.get('source_manifest'),
        dict(path=R5_STATE + '/EFFECTIVE_SOURCE_MANIFEST.json', sha256=R5_EFFECTIVE_DIGEST),
        'RETENTION_ORIGINAL_R5_GPU_SOURCE_CHANGED')
    status = qualification.get('status')
    updates = qualification.get('actual_synthetic_optimizer_updates')
    if (status not in ('PASS', 'FAIL', 'NOT_RUN', 'RUNNING')
            or type(updates) is not int or not 0 <= updates <= 116
            or (status == 'PASS' and updates != 116)):
        raise RuntimeError('RETENTION_ORIGINAL_R5_GPU_STATUS_INVALID')


    return status


def validate_amendment(root, require_receipt=True):
    root = Path(root).resolve()
    directory = inside(root, STATE)
    if not directory.exists():
        return None
    if not directory.is_dir():
        raise RuntimeError('RETENTION_AMENDMENT_STATE_IS_NOT_A_DIRECTORY')
    manifest_path = inside(root, STATE + '/CHANGED_FILES.json')
    manifest_fp = fingerprint(manifest_path)
    manifest = read(manifest_path)
    digest = manifest_fp['sha256']
    changed = validate_manifest(root, manifest)
    transaction_path = inside(root, STATE + '/transaction.json')
    transaction_fp = fingerprint(transaction_path)
    transaction = read(transaction_path)
    _required(transaction, dict(schema=TRANSACTION_SCHEMA, engineering_revision=REVISION,
        manifest_digest=digest, status='APPLIED_COMPLETE'), 'RETENTION_AMENDMENT_TRANSACTION_INCOMPLETE')
    installed = transaction.get('files')
    if not isinstance(installed, dict) or set(installed) != set(changed):
        raise RuntimeError('RETENTION_TRANSACTION_FILE_SET_MISMATCH')
    immutable = _anchors(root, manifest['immutable_evidence'], 'immutable_evidence')
    preserved = transaction.get('preserved_predecessor_evidence')
    required = set(immutable) | DYNAMIC_PREDECESSOR_EVIDENCE
    if (not isinstance(preserved, dict)
            or set(preserved) not in (required, required | {OPTIONAL_QUALIFICATION_PATH})):
        raise RuntimeError('RETENTION_PREDECESSOR_EVIDENCE_INVENTORY_MISMATCH')
    for relative, expected in preserved.items():
        _fingerprint_shape(expected)
        if relative in immutable and expected != immutable[relative]:
            raise RuntimeError('RETENTION_PREDECESSOR_EVIDENCE_BINDING_MISMATCH: ' + relative)
        if not exact(inside(root, relative), expected):
            raise RuntimeError('RETENTION_ORIGINAL_EVIDENCE_CHANGED: ' + relative)
    predecessor_qualification_status = _parent_receipts(root, preserved)
    for relative, identity in _anchors(root, manifest['source_anchors'], 'source_anchors').items():
        if not exact(inside(root, relative), identity):
            raise RuntimeError('RETENTION_SCIENCE_SOURCE_ANCHOR_CHANGED: ' + relative)
    for relative, row in changed.items():
        record = installed[relative]
        if not isinstance(record, dict) or set(record) != {'backup_ready', 'installed'}:
            raise RuntimeError('RETENTION_TRANSACTION_FILE_RECORD_MISMATCH: ' + relative)
        _required(record, dict(backup_ready=True, installed=True), 'RETENTION_FILE_NOT_INSTALLED: ' + relative)
        if not exact(inside(root, relative), row['after']):
            raise RuntimeError('RETENTION_SOURCE_DRIFT: ' + relative)
        if not exact(inside(root, STATE + '/backups/' + relative), row['before']):
            raise RuntimeError('RETENTION_BEFORE_BACKUP_DRIFT: ' + relative)
    effective_path = inside(root, STATE + '/EFFECTIVE_SOURCE_MANIFEST.json')
    effective_fp = fingerprint(effective_path)
    effective = read(effective_path)
    _required(effective, dict(schema=EFFECTIVE_SCHEMA, engineering_revision=REVISION,
        amendment_manifest_digest=digest, **_bases()), 'RETENTION_EFFECTIVE_IDENTITY_MISMATCH')
    actual = _rows(root, effective.get('files'))
    expected = _parent_sources(root)
    expected.update({relative: row['after'] for relative, row in changed.items()})
    if actual != expected:
        raise RuntimeError('RETENTION_EFFECTIVE_SOURCE_UNION_MISMATCH')
    for relative, identity in expected.items():
        if not exact(inside(root, relative), identity):
            raise RuntimeError('RETENTION_EFFECTIVE_SOURCE_DRIFT: ' + relative)
    result = dict(revision=REVISION, engineering_revision=REVISION,
        manifest_digest=digest, effective_manifest_digest=effective_fp['sha256'],
        source_matches=True, native_episodes=0, optimizer_updates=0,
        manifest_path=STATE + '/CHANGED_FILES.json',
        effective_manifest_path=STATE + '/EFFECTIVE_SOURCE_MANIFEST.json',
        transaction_path=STATE + '/transaction.json',
        predecessor_r5=dict(revision=R5_REVISION, manifest_digest=R5_DIGEST,
                            effective_manifest_digest=R5_EFFECTIVE_DIGEST),
        predecessor_r5_manifest_path=R5_STATE + '/CHANGED_FILES.json',
        predecessor_r5_effective_manifest_path=R5_STATE + '/EFFECTIVE_SOURCE_MANIFEST.json',
        predecessor_r5_qualification_path=OPTIONAL_QUALIFICATION_PATH,
        predecessor_r5_qualification_fingerprint=preserved.get(OPTIONAL_QUALIFICATION_PATH),
        predecessor_r5_qualification_status=predecessor_qualification_status,
        predecessor_r3=dict(revision=R3_REVISION, manifest_digest=R3_DIGEST,
                            effective_manifest_digest=R3_EFFECTIVE_DIGEST),
        predecessor_r3_manifest_path=R3_STATE + '/CHANGED_FILES.json',
        predecessor_r3_effective_manifest_path=R3_STATE + '/EFFECTIVE_SOURCE_MANIFEST.json',
        predecessor_r3_qualification_path=R3_STATE + '/GPU_QUALIFICATION.json',
        changed_files={relative: dict(before=row['before'], after=row['after'])
                       for relative, row in changed.items()})
    if require_receipt:
        verification_path = inside(root, STATE + '/VERIFICATION.json')
        verification_fp = fingerprint(verification_path)
        _required(read(verification_path), dict(schema=VERIFICATION_SCHEMA,
            engineering_revision=REVISION, manifest_digest=digest,
            effective_manifest_digest=effective_fp['sha256'], status='VERIFIED_OFFLINE',
            patch_status='APPLIED_COMPLETE', source_matches=True, tests_passed=True,
            native_episodes=0, optimizer_updates=0), 'RETENTION_OFFLINE_VERIFICATION_REQUIRED')
        result.update(status='VERIFIED_OFFLINE', tests_passed=True,
                      verification_path=STATE + '/VERIFICATION.json')
    else:
        result.update(status='SOURCE_MATCHES', tests_passed=None)
    for path, identity in ((manifest_path, manifest_fp), (transaction_path, transaction_fp),
                           (effective_path, effective_fp)):
        if not exact(path, identity):
            raise RuntimeError('RETENTION_METADATA_CHANGED_DURING_VALIDATION: ' + str(path))
    if require_receipt and not exact(verification_path, verification_fp):
        raise RuntimeError('RETENTION_VERIFICATION_CHANGED_DURING_VALIDATION')
    return result


def project_r5_source(root, relative, *, _validated=None):
    root = Path(root).resolve()
    path = inside(root, relative)
    child = validate_amendment(root, require_receipt=False) if _validated is None else _validated
    if child is None:
        return path
    transition = child['changed_files'].get(relative)
    if transition is None:
        return path
    if transition['before'] is None:
        raise RuntimeError('RETENTION_NEW_SOURCE_HAS_NO_R5_PREDECESSOR: ' + relative)
    backup = inside(root, STATE + '/backups/' + relative)
    if not exact(path, transition['after']) or not exact(backup, transition['before']):
        raise RuntimeError('RETENTION_R5_PROJECTION_DRIFT: ' + relative)
    return backup


