from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import sys
import types
import uuid

REVISION = 'RTX3090_SERVER_LEO_RESOURCE_GATE_R4'
STATE = 'provenance/patches/' + REVISION
FIX3 = 'RTX3090_SERVER_LEO_GPU_FIX3_R1'
FIX3_STATE = 'provenance/patches/' + FIX3
TARGET = 'vendor/upstream/satellite_routing/SimulationRL.py'
PINNED_ENTRY = {
    'repository': 'satellite_routing',
    'commit': '29b9325e3938d620ccd017dc1b475ce704fc6dd9',
    'path': 'SimulationRL.py',
    'bytes': 328945,
    'destination': TARGET,
    'required_by': ['leo'],
    'url': 'https://raw.githubusercontent.com/SatCom-TELMA/MA-DRL_Routing_Simulator/'
           '29b9325e3938d620ccd017dc1b475ce704fc6dd9/SimulationRL.py',
}
VENDOR_BEFORE = {'bytes': 328945, 'sha256':
    '1ef0ca87ed0a92189df986d199da714b9709addece2d43f934edc51c44ebb6b6'}
VENDOR_AFTER = {'bytes': 329011, 'sha256':
    '91f8ab0a46f85c18508d0680388727635d7502f6703f20f7595295d0cccc1df3'}
RESOURCE_MANIFEST_FINGERPRINT = {'bytes': 215296, 'sha256':
    '393fb7d75903cb92bbc7ab59dd72ad96c33082a1019db186caccafd55360c828'}
ORIGINAL_FILES = {
    'launcher/leo_resource_validation.py': None,
    'launcher/resources.py': {'bytes': 7241, 'sha256':
        'e292eb5eb2029d40ffe4c6df1e2bfd6eca1a833a9385ba881e7f48a3a3f5a6aa'},
    'tools/prepare_server_resources.py': {'bytes': 7933, 'sha256':
        '10e34448319758f94297d6df4844d9cbe0dc864e3372b07953df4ff504eca5d6'},
}
REQUIRED_FILES = frozenset(ORIGINAL_FILES)


CHAIN_IDENTITIES = (
    {'bytes': 18648, 'sha256':
     '385515529bddee9b44ce6c4f5f58f1fdda0d6f5a7efc151c12c1bbc9902ec422'},
    {'bytes': 20297, 'sha256':
     '74de7a61b8ed405835e5f8821023fb2de212fed6bd4f7a4e98f60a923b4e820a'},
)
LFS_POINTER = b'version https://git-lfs.github.com/spec'


class ResourceValidationError(RuntimeError):
    def __init__(self, reason, detail):
        self.reason = reason
        super().__init__(reason + ': ' + detail)


def _inside(root, relative):
    if (not isinstance(relative, str) or not relative
            or any(c in relative for c in ('\\', ':', '\0'))
            or any(ord(c) < 32 for c in relative)):
        raise ResourceValidationError('UNSAFE_RESOURCE_PATH', repr(relative))
    parts = PurePosixPath(relative).parts
    if relative != '/'.join(parts) or relative.startswith('/') or any(p in ('.', '..') for p in parts):
        raise ResourceValidationError('UNSAFE_RESOURCE_PATH', relative)
    path = Path(root).resolve()
    for part in parts:
        path = path / part
        if path.is_symlink():
            raise ResourceValidationError('LINKED_RESOURCE_OR_EVIDENCE', relative)
    return path


def _fingerprint(path, maximum=8 * 1024 * 1024):
    path = Path(path)
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_size > maximum:
        raise ResourceValidationError('NONREGULAR_OR_OVERSIZED_EVIDENCE', str(path))
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    after = path.lstat()
    identity = lambda value: (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)
    if identity(before) != identity(after):
        raise ResourceValidationError('RESOURCE_CHANGED_DURING_VALIDATION', str(path))
    return dict(bytes=before.st_size, sha256=digest.hexdigest())


def _read(path):
    original = _fingerprint(path)
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate JSON key: ' + key)
            result[key] = value
        return result
    def invalid(value):
        raise ValueError('Nonfinite JSON number: ' + value)
    value = json.loads(Path(path).read_text(encoding='utf-8-sig'),
                       object_pairs_hook=unique, parse_constant=invalid)
    if not isinstance(value, dict) or _fingerprint(path) != original:
        raise ResourceValidationError('INVALID_OR_CHANGED_EVIDENCE', str(path))
    return value, original


def _required(value, fields, reason):
    if not isinstance(value, dict) or any(value.get(key) != expected
            or type(value.get(key)) is not type(expected) for key, expected in fields.items()):
        raise ResourceValidationError(reason, 'Required fields do not match')


def _valid_fingerprint(value):
    return (isinstance(value, dict) and set(value) == {'bytes', 'sha256'}
        and type(value.get('bytes')) is int and value['bytes'] > 0
        and isinstance(value.get('sha256'), str) and len(value['sha256']) == 64
        and all(c in '0123456789abcdef' for c in value['sha256']))


def fix3_present(root):
    path = Path(root).resolve()
    for part in PurePosixPath(FIX3_STATE).parts:
        path = path / part
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            return True
    return path.exists()


def _qpath_amendment(root):
    state = _inside(root, 'provenance/patches/RTX3090_SERVER_LEO_QPATH_RESUME_R5')
    if not state.exists():
        return None, None
    path = _inside(root, 'launcher/leo_qpath_patch.py')
    module = types.ModuleType('_leo_resource_qpath_' + uuid.uuid4().hex)
    module.__file__ = str(path)
    before = _fingerprint(path)
    exec(compile(path.read_bytes(), str(path), 'exec'), module.__dict__)
    result = module.validate_amendment(root, require_receipt=True)
    if _fingerprint(path) != before:
        raise ResourceValidationError('SOURCE_CHAIN_CHANGED_DURING_VALIDATION', str(path))
    return module, result


def _r4_source(root, relative, successor):
    module, amendment = successor
    if amendment is None:
        return _inside(root, relative)
    return module.project_r3_source(root, relative, _validated=amendment)


def validate_installation(root):
    root = Path(root).resolve()
    try:
        successor = _qpath_amendment(root)
        manifest, manifest_fp = _read(_inside(root, STATE + '/CHANGED_FILES.json'))
        _required(manifest, dict(schema='LEO_RESOURCE_GATE_PATCH_V1', engineering_revision=REVISION),
                  'R4_MANIFEST_INVALID')
        rows = manifest.get('files')
        if (not isinstance(rows, list) or len(rows) != len(REQUIRED_FILES)
                or any(not isinstance(row, dict) for row in rows)
                or {row.get('path') for row in rows} != REQUIRED_FILES):
            raise ResourceValidationError('R4_MANIFEST_INVALID', 'Exactly three source transitions required')
        source_files = {}
        backups = {}
        for row in rows:
            if not {'path', 'before', 'after', 'payload', 'mode'} <= set(row):
                raise ResourceValidationError('R4_MANIFEST_INVALID', 'Incomplete source transition')
            relative = row['path']
            _required(row, dict(payload='payload/' + relative, mode=0o644), 'R4_MANIFEST_INVALID')
            if (row.get('before') != ORIGINAL_FILES[relative] or not _valid_fingerprint(row.get('after'))
                    or row.get('before') == row['after']):
                raise ResourceValidationError('R4_BEFORE_IDENTITY_MISMATCH', relative)
            path = _r4_source(root, relative, successor)
            source_files[relative] = _fingerprint(path)
            if source_files[relative] != row['after']:
                raise ResourceValidationError('R4_INSTALLED_SOURCE_CHANGED', relative)
            backup = _inside(root, STATE + '/backups/' + relative)
            if row['before'] is None:
                if backup.exists() or backup.is_symlink():
                    raise ResourceValidationError('R4_BACKUP_MISMATCH', relative)
            else:
                backups[relative] = _fingerprint(backup)
                if backups[relative] != row['before']:
                    raise ResourceValidationError('R4_BACKUP_MISMATCH', relative)
        transaction, transaction_fp = _read(_inside(root, STATE + '/transaction.json'))
        _required(transaction, dict(schema='LEO_RESOURCE_GATE_TRANSACTION_V1',
            engineering_revision=REVISION, manifest_digest=manifest_fp['sha256'],
            status='APPLIED_COMPLETE'), 'R4_INSTALLATION_INCOMPLETE')
        records = transaction.get('files')
        if not isinstance(records, dict) or set(records) != REQUIRED_FILES:
            raise ResourceValidationError('R4_INSTALLATION_INCOMPLETE', 'Source inventory differs')
        for relative, record in records.items():
            _required(record, dict(backup_ready=True, installed=True), 'R4_INSTALLATION_INCOMPLETE')
        verification, verification_fp = _read(_inside(root, STATE + '/VERIFICATION.json'))
        _required(verification, dict(status='VERIFIED_OFFLINE', manifest_digest=manifest_fp['sha256'],
            tests_passed=True, native_episodes=0, optimizer_updates=0), 'R4_VERIFICATION_REQUIRED')
        resource_manifest = _fingerprint(_inside(root, 'RESOURCE_MANIFEST.json'))
        if resource_manifest != RESOURCE_MANIFEST_FINGERPRINT:
            raise ResourceValidationError('PINNED_RESOURCE_MANIFEST_CHANGED', 'Original manifest must remain byte-identical')
        return dict(revision=REVISION, status='VERIFIED_OFFLINE', source_matches=True,
            manifest_digest=manifest_fp['sha256'], transaction_fingerprint=transaction_fp,
            verification_fingerprint=verification_fp, source_files=source_files,
            original_backups=backups, resource_manifest_fingerprint=resource_manifest)
    except ResourceValidationError:
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ResourceValidationError('R4_INSTALLATION_INCOMPLETE', str(exc)) from exc


def _load_source_chain(root):
    path = _inside(root, 'launcher/leo_gpu_chain.py')
    before = _fingerprint(path)
    successor = _qpath_amendment(root)
    projected = _r4_source(root, 'launcher/leo_gpu_chain.py', successor)
    if _fingerprint(projected) not in CHAIN_IDENTITIES:
        raise ResourceValidationError('SOURCE_CHAIN_IMPLEMENTATION_CHANGED', str(path))

    module = types.ModuleType('_leo_resource_chain_' + uuid.uuid4().hex)
    module.__file__ = str(path)
    exec(compile(path.read_bytes(), str(path), 'exec'), module.__dict__)
    if _fingerprint(path) != before:
        raise ResourceValidationError('SOURCE_CHAIN_CHANGED_DURING_VALIDATION', str(path))
    return module


def _patched_status(root, item):
    _required(item, PINNED_ENTRY, 'PINNED_RESOURCE_ENTRY_MISMATCH')
    installation = validate_installation(root)
    successor = _qpath_amendment(root)
    target = _inside(root, TARGET)
    projected_target = _r4_source(root, TARGET, successor)
    target_identity = _fingerprint(target)
    backup = _inside(root, FIX3_STATE + '/backups/' + TARGET)
    manifest_path = _inside(root, FIX3_STATE + '/CHANGED_FILES.json')
    manifest, manifest_fp = _read(manifest_path)
    if (manifest.get('schema') != 'LEO_GPU_INCREMENTAL_PATCH_V1'
            or manifest.get('engineering_revision') != FIX3):
        raise ResourceValidationError('FIX3_RESOURCE_TRANSITION_MISMATCH', 'Original FIX3 manifest required')
    rows = [row for row in manifest.get('files', []) if isinstance(row, dict) and row.get('path') == TARGET]
    if (len(rows) != 1 or rows[0].get('before') != VENDOR_BEFORE or rows[0].get('after') != VENDOR_AFTER
            or rows[0].get('payload') != 'payload/' + TARGET or rows[0].get('mode') != 0o644):
        raise ResourceValidationError('FIX3_RESOURCE_TRANSITION_MISMATCH', TARGET)
    if _fingerprint(projected_target) != VENDOR_AFTER:
        raise ResourceValidationError('FIX3_RESOURCE_AFTER_MISMATCH', TARGET)
    if _fingerprint(backup) != VENDOR_BEFORE or VENDOR_BEFORE['bytes'] != item['bytes']:
        raise ResourceValidationError('FIX3_RESOURCE_ORIGINAL_BACKUP_MISMATCH', TARGET)
    chain_path = _inside(root, 'launcher/leo_gpu_chain.py')
    chain_fp = _fingerprint(chain_path)


    old_bytecode = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        chain = _load_source_chain(root)
        result = chain.validate_sources(root, require_receipt=True)
    except Exception as exc:
        if isinstance(exc, ResourceValidationError):
            raise
        raise ResourceValidationError('SOURCE_CHAIN_REJECTED', str(exc)) from exc
    finally:
        sys.dont_write_bytecode = old_bytecode
    _required(result, dict(engineering_revision=FIX3, manifest_digest=manifest_fp['sha256'],
        status='VERIFIED_OFFLINE', patch_status='APPLIED_COMPLETE', source_matches=True,
        tests_passed=True, native_episodes=0, optimizer_updates=0), 'SOURCE_CHAIN_REJECTED')
    if (_fingerprint(target) != target_identity or _fingerprint(projected_target) != VENDOR_AFTER
            or _fingerprint(backup) != VENDOR_BEFORE
            or _fingerprint(manifest_path) != manifest_fp or _fingerprint(chain_path) != chain_fp
            or validate_installation(root) != installation):
        raise ResourceValidationError('RESOURCE_CHANGED_DURING_VALIDATION', TARGET)
    return dict(valid=True, reason=('VERIFIED_R5_QPATH_RESOURCE_TRANSITION' if successor[1]
        else 'VERIFIED_FIX3_RESOURCE_TRANSITION'), destination=TARGET,
        original=VENDOR_BEFORE, installed=target_identity, original_manifest_unchanged=True,
        fix3_manifest_digest=manifest_fp['sha256'], resource_gate_revision=REVISION,
        resource_gate_manifest_digest=installation['manifest_digest'])


def resource_file_status(root, item):
    root = Path(root).resolve()
    destination = item.get('destination') if isinstance(item, dict) else None
    try:
        if not isinstance(destination, str):
            raise ResourceValidationError('UNSAFE_RESOURCE_PATH', repr(destination))


        path = (root / destination).resolve()
        if not path.is_relative_to(root):
            raise ResourceValidationError('UNSAFE_RESOURCE_PATH', destination)
        special = destination == TARGET or path == root / TARGET
        if special and fix3_present(root):
            return _patched_status(root, item)
        if not path.is_file():
            return dict(valid=False, reason='FILE_MISSING', destination=destination)
        before = path.stat()
        if before.st_size != item['bytes']:
            return dict(valid=False, reason='BYTE_COUNT_MISMATCH', destination=destination,
                        expected_bytes=item['bytes'], actual_bytes=before.st_size)
        with path.open('rb') as stream:
            pointer = stream.read(128).startswith(LFS_POINTER)
        after = path.stat()
        identity = lambda value: (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)
        if identity(before) != identity(after):
            raise ResourceValidationError('RESOURCE_CHANGED_DURING_VALIDATION', destination)
        return dict(valid=not pointer, reason='GIT_LFS_POINTER' if pointer else 'ORIGINAL_RESOURCE_VALID',
                    destination=destination)
    except Exception as exc:
        return dict(valid=False, reason=getattr(exc, 'reason', 'RESOURCE_VALIDATION_ERROR'),
                    destination=destination, error=type(exc).__name__ + ': ' + str(exc))


def resource_file_valid(root, item):
    return resource_file_status(root, item)['valid'] is True
