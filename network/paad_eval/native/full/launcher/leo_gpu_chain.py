from __future__ import annotations
import hashlib
import types
import json
from pathlib import Path, PurePosixPath
import stat

REVISION = 'RTX3090_SERVER_LEO_GPU_FIX3_R1'
STATE = 'provenance/patches/' + REVISION
BASE_RELEASE = 'RTX3090_SERVER_TMC_OBS_RIAL_R04_R31_R2'
FIX1 = 'RTX3090_SERVER_R2_TMC_ORDER_FIX1'
FIX2 = 'RTX3090_SERVER_LEO_RUNTIME_FIX2'
FIX1_DIGEST = 'b0a47c92f3b354e4ff33fb1aaf343d11b6b946ec293a29f09412a95cc347b156'
FIX2_DIGEST = '4d88fb64befa0bc86bb6af2d23459da201eff3730558f9d9079071422bb2eab4'
SCHEMA = 'LEO_GPU_INCREMENTAL_PATCH_V1'
ANCHORS = {'RELEASE_MANIFEST.json', 'TASK_COUNTS.json',
           'manifests/OBS_RIAL_FORMAL250_PLAN.jsonl', 'manifests/TMC_KNOWN_PLAN.jsonl'}
REQUIRED_SOURCE_ANCHORS = ANCHORS | {'launcher/common.py',
    'runs/R2_FIX1_2026-10-16T08-46-12.504156_00-00/tasks.jsonl'}
REQUIRED_PAYLOAD = {'launcher/launch_guard.py', 'launcher/leo_gpu_chain.py', 'launcher/process_safety.py'}
VENDOR_TARGET = 'vendor/upstream/satellite_routing/SimulationRL.py'
REQUIRED_EVIDENCE = {'provenance/ENGINEERING_VERIFICATION.json',
    'provenance/patches/' + FIX1 + '/CHANGED_FILES.json',
    'provenance/patches/' + FIX1 + '/transaction.json',
    'provenance/patches/' + FIX2 + '/CHANGED_FILES.json',
    'provenance/patches/' + FIX2 + '/transaction.json',
    'provenance/patches/' + FIX2 + '/ENGINEERING_VERIFICATION.json',
    'provenance/patches/' + FIX2 + '/TRAIN_PARITY.json'}
MAX_FILES = 128
_CHECKPOINT_HELPER = None
_AMENDMENT_UNSET = object()


def _checkpoint_helper():
    global _CHECKPOINT_HELPER
    if _CHECKPOINT_HELPER is None:
        path = Path(__file__).with_name('leo_checkpoint_patch.py')
        module = types.ModuleType('_leo_checkpoint_patch_contract')
        module.__file__ = str(path)
        exec(compile(path.read_bytes(), str(path), 'exec'), module.__dict__)
        _CHECKPOINT_HELPER = module
    return _CHECKPOINT_HELPER


def _amendment_summary(amendment):
    if amendment is None:
        return None
    result = {key: amendment[key] for key in
              ('revision', 'manifest_digest', 'effective_manifest_digest')}
    if 'qpath_amendment' in amendment:
        result['predecessor_r3'] = dict(amendment['predecessor_r3'])
        for key in ('predecessor_r3_manifest_path', 'predecessor_r3_effective_manifest_path',
                    'predecessor_r3_qualification_path'):
            result[key] = amendment[key]
    return result


def inside(root, relative):
    if not isinstance(relative, str) or any(c in relative for c in ('\\', ':', '\0')):
        raise ValueError('Canonical relative POSIX path required')
    parts = PurePosixPath(relative).parts
    if (not parts or relative != '/'.join(parts) or relative.startswith('/')
            or any(p in ('.', '..') for p in parts) or any(ord(c) < 32 for c in relative)):
        raise ValueError('Unsafe/noncanonical source path: ' + repr(relative))
    root = Path(root).resolve(); path = root
    for part in parts:
        path = path / part
        if path.is_symlink():
            raise ValueError('Source paths cannot traverse symlinks: ' + relative)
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
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError('Bounded regular JSON file required: ' + str(path))
    return json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=_unique)


def fingerprint(path):
    path = Path(path)
    if path.is_symlink():
        raise ValueError('Symlink source forbidden')
    before = path.stat()
    if not stat.S_ISREG(before.st_mode) or before.st_size > 256 * 1024 * 1024:
        raise ValueError('Bounded regular source required: ' + str(path))
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise RuntimeError('Source changed while hashing: ' + str(path))
    return {'bytes': before.st_size, 'sha256': digest.hexdigest()}


def exact(path, expected):
    path = Path(path)
    if expected is None:
        return not path.exists() and not path.is_symlink()
    return path.is_file() and not path.is_symlink() and fingerprint(path) == expected


def valid_fingerprint(value, *, nullable=False):
    if value is None and nullable:
        return
    if (not isinstance(value, dict) or set(value) != {'bytes', 'sha256'}
            or type(value['bytes']) is not int or value['bytes'] < 0
            or not isinstance(value['sha256'], str) or len(value['sha256']) != 64
            or any(c not in '0123456789abcdef' for c in value['sha256'])):
        raise ValueError('Exact SHA256/byte fingerprint required')


def allowed_target(relative):
    return (relative.startswith(('launcher/', 'src/tmc_net/', 'suites/tmc_compact/', 'tools/', 'tests/', 'deploy/'))
            or relative == VENDOR_TARGET)


def validate_manifest(manifest, root):
    if (not isinstance(manifest, dict) or manifest.get('schema') != SCHEMA
            or manifest.get('engineering_revision') != REVISION or manifest.get('base_release_id') != BASE_RELEASE
            or manifest.get('base_fix1_manifest_digest') != FIX1_DIGEST
            or manifest.get('base_fix2_manifest_digest') != FIX2_DIGEST):
        raise RuntimeError('FIX3_MANIFEST_PARENT_OR_REVISION_MISMATCH')
    files = manifest.get('files')
    if not isinstance(files, list) or not 1 <= len(files) <= MAX_FILES:
        raise ValueError('Bounded nonempty FIX3 source inventory required')
    changed = {}
    for row in files:
        if not isinstance(row, dict) or not {'path', 'before', 'after', 'payload', 'mode'} <= set(row):
            raise ValueError('Incomplete source transition')
        relative = row['path']; inside(root, relative)
        if relative in changed or not allowed_target(relative) or relative == 'launcher/fix2_chain.py':
            raise ValueError('Duplicate or protected target: ' + str(relative))
        if row['payload'] != 'payload/' + relative or type(row['mode']) is not int or row['mode'] not in (0o644, 0o755):
            raise ValueError('Exact ordinary payload path/mode required')
        valid_fingerprint(row['before'], nullable=True); valid_fingerprint(row['after'])
        if row['before'] == row['after']:
            raise ValueError('Unchanged files belong in anchors, not transitions')
        changed[relative] = row
    if not REQUIRED_PAYLOAD <= set(changed):
        raise ValueError('FIX3 guard, chain and reviewed inspector must be installed together')
    if sum(row['after']['bytes'] for row in files) > 32 * 1024 * 1024:
        raise ValueError('FIX3 source payload exceeds bounded size')
    inventories = {}
    for key in ('source_anchors', 'immutable_evidence', 'package_support'):
        rows = manifest.get(key)
        if not isinstance(rows, list) or len(rows) > 256:
            raise ValueError('Explicit bounded ' + key + ' inventory required')
        seen = set()
        for row in rows:
            if not isinstance(row, dict) or set(row) != {'path', 'bytes', 'sha256'}:
                raise ValueError('Malformed anchor/support record')
            inside(root, row['path'])
            valid_fingerprint({k: row[k] for k in ('bytes', 'sha256')})
            if row['path'] in seen or (key != 'package_support' and row['path'] in changed):
                raise ValueError('Duplicate or modified immutable anchor')
            seen.add(row['path'])
        inventories[key] = seen
    if not REQUIRED_SOURCE_ANCHORS <= inventories['source_anchors'] or not REQUIRED_EVIDENCE <= inventories['immutable_evidence']:
        raise ValueError('Required predecessor/science evidence omitted')
    verification = manifest.get('verification', {})
    tests = verification.get('test_files')
    if (not isinstance(tests, list) or not 1 <= len(tests) <= 12 or len(set(tests)) != len(tests)
            or any(not isinstance(p, str) or not p.startswith('test_') or '/' in p or not p.endswith('.py') for p in tests)
            or not set(tests) <= inventories['package_support']):
        raise ValueError('Explicit bound package-side stdlib test files required')
    if any(verification.get(key) != value or type(verification.get(key)) is not type(value) for key, value in
           {'stdlib_only': True, 'native_episodes': 0, 'optimizer_updates': 0}.items()):
        raise ValueError('Offline verification scope must be explicit')
    return changed


def _required(value, expected, message):
    if not isinstance(value, dict) or any(value.get(k) != v or type(value.get(k)) is not type(v) for k, v in expected.items()):
        raise RuntimeError(message)


def validate_predecessors(root, changes=None, *, allow_partial=False, _amendment=_AMENDMENT_UNSET):
    root = Path(root).resolve()
    changed = validate_manifest(changes, root) if changes is not None else {}
    checkpoint_amendment = (_checkpoint_helper().validate_amendment(root, require_receipt=False)
                           if _amendment is _AMENDMENT_UNSET else _amendment)

    def old_source(relative):
        path = (_checkpoint_helper().project_fix3_source(root, relative, _validated=checkpoint_amendment)
                if checkpoint_amendment is not None else inside(root, relative))
        transition = changed.get(relative)
        if transition is None:
            return path
        if exact(path, transition['after']):
            backup = inside(root, STATE + '/backups/' + relative)
            if transition['before'] is None or not exact(backup, transition['before']):
                raise RuntimeError('FIX3_PREDECESSOR_BACKUP_MISSING: ' + relative)
            return backup
        if allow_partial and exact(path, transition['before']):
            return path
        raise RuntimeError('FIX3_UNRECOGNIZED_PREDECESSOR_TRANSITION: ' + relative)

    manifests, receipts = {}, {}
    for revision, expected_digest, receipt_path in (
            (FIX1, FIX1_DIGEST, 'provenance/ENGINEERING_VERIFICATION.json'),
            (FIX2, FIX2_DIGEST, 'provenance/patches/' + FIX2 + '/ENGINEERING_VERIFICATION.json')):
        state = 'provenance/patches/' + revision
        path = inside(root, state + '/CHANGED_FILES.json')
        if fingerprint(path)['sha256'] != expected_digest:
            raise RuntimeError(revision + '_IMMUTABLE_MANIFEST_MISMATCH')
        manifest = read(path)
        if (manifest.get('schema') != 'TMC_INCREMENTAL_PATCH_V1' or manifest.get('engineering_revision') != revision
                or not isinstance(manifest.get('files'), list) or not manifest['files']):
            raise RuntimeError(revision + '_MANIFEST_SCHEMA_INVALID')
        transaction = read(inside(root, state + '/transaction.json'))
        _required(transaction, {'engineering_revision': revision, 'manifest_digest': expected_digest,
                               'status': 'APPLIED_COMPLETE'}, revision + '_TRANSACTION_INVALID')
        receipt = read(inside(root, receipt_path))
        required = dict(engineering_revision=revision, manifest_digest=expected_digest, status='VERIFIED_OFFLINE',
                        patch_status='APPLIED_COMPLETE', source_matches=True, tests_passed=True, native_episodes=0, optimizer_updates=0,
                        manifest_path=state + '/CHANGED_FILES.json', transaction_path=state + '/transaction.json')
        if revision == FIX1:
            required['linux_power_loss_test'] = 'NOT_RUN'
        _required(receipt, required, revision + '_ORIGINAL_VERIFICATION_INVALID')
        manifests[revision], receipts[revision] = manifest, receipt
    if manifests[FIX2].get('base_fix1_manifest_digest') != FIX1_DIGEST:
        raise RuntimeError('FIX2_PARENT_MANIFEST_INVALID')
    fix2_rows = {row['path']: row for row in manifests[FIX2]['files']}
    if len(fix2_rows) != len(manifests[FIX2]['files']):
        raise RuntimeError('FIX2_DUPLICATE_SOURCE_INVENTORY')
    for row in manifests[FIX1]['files']:
        relative = row['path']; expected = row['after']; transition = fix2_rows.get(relative)
        if transition is not None:
            if transition['before'] != expected:
                raise RuntimeError('FIX2_DOES_NOT_CONTINUE_FIX1: ' + relative)
            path = inside(root, 'provenance/patches/' + FIX2 + '/backups/' + relative)
        else:
            path = old_source(relative)
        if not exact(path, expected):
            raise RuntimeError('FIX1_ORIGINAL_SOURCE_DRIFT: ' + relative)
    for row in manifests[FIX2]['files']:
        relative = row['path']
        if relative in changed and changed[relative]['before'] != row['after']:
            raise RuntimeError('FIX3_DOES_NOT_CONTINUE_FIX2: ' + relative)
        if not exact(old_source(relative), row['after']):
            raise RuntimeError('FIX2_ORIGINAL_SOURCE_DRIFT: ' + relative)
        if row['before'] is not None and not exact(inside(root, 'provenance/patches/' + FIX2 + '/backups/' + relative), row['before']):
            raise RuntimeError('FIX2_ORIGINAL_BACKUP_DRIFT: ' + relative)
    for row in manifests[FIX2].get('verification_support', []):
        if not row['path'].startswith('tests/') or not exact(old_source(row['path']), {k: row[k] for k in ('bytes', 'sha256')}):
            raise RuntimeError('FIX2_ORIGINAL_TEST_SUPPORT_DRIFT: ' + row['path'])
    for revision in (FIX1, FIX2):
        rows = manifests[revision].get('base_checks', [])
        if len(rows) != len(ANCHORS) or {row['path'] for row in rows} != ANCHORS:
            raise RuntimeError('ORIGINAL_SCIENCE_ANCHORS_INVALID')
        for row in rows:
            if not exact(inside(root, row['path']), {k: row[k] for k in ('bytes', 'sha256')}):
                raise RuntimeError('FROZEN_SCIENCE_SOURCE_DRIFT: ' + row['path'])
    obs = inside(root, 'provenance/patches/OBS_TRAFFIC_RESET_EVIDENCE_R1/amendment.json')
    if obs.exists():
        amendment, verification = read(obs), read(obs.parent / 'verification.json')
        target = 'suites/obs_rial/runner.py'
        expected = '94b4045b327225ca7b03b31e96cec51bbbaeaff0e4dc060c304d799d4667e33c'
        if (amendment.get('revision') != 'OBS_TRAFFIC_RESET_EVIDENCE_R1' or amendment.get('status') != 'APPLIED'
                or amendment.get('target') != target or amendment.get('after_sha256') != expected
                or verification.get('status') != 'VERIFIED_OFFLINE' or verification.get('runner_sha256') != expected
                or verification.get('result', {}).get('passed') is not True
                or fingerprint(inside(root, target))['sha256'] != expected):
            raise RuntimeError('ORIGINAL_OBS_AMENDMENT_DRIFT')
    harness = inside(root, 'provenance/patches/' + FIX2 + '/verification_harness_linux_r1/amendment.json')
    if harness.exists():
        amendment = read(harness)
        _required(amendment, dict(schema='FIX2_VERIFY_HARNESS_LINUX_R1_AMENDMENT_V1',
            repair_id='RTX3090_SERVER_FIX2_VERIFY_HARNESS_LINUX_R1', status='HARNESS_AMENDMENT_RECORDED',
            engineering_revision=FIX2, manifest_sha256=FIX2_DIGEST, guard_policy_modified=False,
            native_episodes=0, optimizer_updates=0), 'ORIGINAL_LINUX_HARNESS_AMENDMENT_INVALID')
        original = {'bytes': 5139, 'sha256': '9f2bc4b797d573fd0e42d97d4beccc0c96364910f2d6e114f5a6512a74b7414c'}
        repaired = {'bytes': 5158, 'sha256': 'b58e041b8a5cc6044c04b7f0bd8c02109627597da0558b51f45bb082b07fea22'}
        if (amendment.get('target') != 'incoming/RTX3090_SERVER_LEO_RUNTIME_FIX2_PATCH/verify_guard.py'
                or not exact(inside(root, amendment['target']), repaired)
                or not exact(inside(root, 'provenance/patches/' + FIX2 + '/verification_harness_linux_r1/verify_guard.original.py'), original)
                or fingerprint(inside(root, 'provenance/patches/' + FIX2 + '/verification_harness_linux_r1/pending.json'))['sha256'] != amendment.get('pending_sha256')):
            raise RuntimeError('ORIGINAL_LINUX_HARNESS_EVIDENCE_DRIFT')
    parity = read(inside(root, 'provenance/patches/' + FIX2 + '/TRAIN_PARITY.json'))
    _required(parity, dict(engineering_revision=FIX2, schema='LEO_SINGLE_BATCH_PARITY_FIX2_V1', status='PASS',
                          native_episodes=0, experiment_optimizer_updates=0), 'ORIGINAL_FIX2_PARITY_REQUIRED')
    if type(parity.get('actual_optimizer_updates')) is not int or parity['actual_optimizer_updates'] <= 0:
        raise RuntimeError('ORIGINAL_FIX2_PARITY_MUST_RETAIN_ACTUAL_UPDATES')
    for relative, expected in parity.get('source_files', {}).items():
        if not exact(old_source(relative), expected):
            raise RuntimeError('ORIGINAL_FIX2_PARITY_SOURCE_DRIFT: ' + relative)
    if changes is not None:
        for category in ('source_anchors', 'immutable_evidence'):
            for row in changes[category]:
                if not exact(inside(root, row['path']), {k: row[k] for k in ('bytes', 'sha256')}):
                    raise RuntimeError('FIX3_' + category.upper() + '_DRIFT: ' + row['path'])
    return dict(engineering_revision=FIX2, manifest_digest=FIX2_DIGEST, fix1_manifest_digest=FIX1_DIGEST,
                original_receipts_valid=True, original_parity_retained=True)


def validate_sources(root, *, require_receipt=True):
    root = Path(root).resolve()
    amendment = _checkpoint_helper().validate_amendment(root, require_receipt=require_receipt)
    manifest_path = inside(root, STATE + '/CHANGED_FILES.json')
    manifest, digest = read(manifest_path), fingerprint(manifest_path)['sha256']
    rows = validate_manifest(manifest, root)
    transaction = read(inside(root, STATE + '/transaction.json'))
    _required(transaction, dict(schema='LEO_GPU_PATCH_TRANSACTION_V1', engineering_revision=REVISION,
              manifest_digest=digest, status='APPLIED_COMPLETE'), 'FIX3_SOURCE_TRANSACTION_INCOMPLETE')
    if not isinstance(transaction.get('files'), dict) or set(transaction['files']) != set(rows):
        raise RuntimeError('FIX3_TRANSACTION_SOURCE_INVENTORY_MISMATCH')
    validate_predecessors(root, manifest, allow_partial=False, _amendment=amendment)
    for relative, row in rows.items():
        original = (_checkpoint_helper().project_fix3_source(root, relative, _validated=amendment)
                    if amendment is not None else inside(root, relative))
        if not exact(original, row['after']):
            raise RuntimeError('FIX3_SOURCE_DRIFT: ' + relative)
        if row['before'] is not None and not exact(inside(root, STATE + '/backups/' + relative), row['before']):
            raise RuntimeError('FIX3_BEFORE_BACKUP_DRIFT: ' + relative)
        record = transaction.get('files', {}).get(relative, {})
        if (not isinstance(record, dict) or set(record) != {'backup_ready', 'installed'}
                or record.get('backup_ready') is not True or record.get('installed') is not True):
            raise RuntimeError('FIX3_TRANSACTION_FILE_INCOMPLETE: ' + relative)
    if not require_receipt:
        result = dict(engineering_revision=REVISION, manifest_digest=digest, source_matches=True)
        if amendment is not None:
            result['checkpoint_amendment'] = _amendment_summary(amendment)
        return result
    receipt = read(inside(root, STATE + '/ENGINEERING_VERIFICATION.json'))
    _required(receipt, dict(engineering_revision=REVISION, manifest_digest=digest, status='VERIFIED_OFFLINE',
        patch_status='APPLIED_COMPLETE', source_matches=True, tests_passed=True, native_episodes=0, optimizer_updates=0,
        qualification='ENGINEERING_OFFLINE_ONLY_NOT_GPU_OR_SCIENTIFIC_TRIAL'), 'FIX3_OFFLINE_VERIFICATION_REQUIRED')
    if amendment is not None:
        return dict(receipt, checkpoint_amendment=_amendment_summary(amendment))
    return receipt
