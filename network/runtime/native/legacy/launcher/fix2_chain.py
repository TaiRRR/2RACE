import hashlib
import json
from pathlib import Path, PurePosixPath

BASE = 'RTX3090_SERVER_R2_TMC_ORDER_FIX1'
REVISION = 'RTX3090_SERVER_LEO_RUNTIME_FIX2'
BASE_DIGEST = 'b0a47c92f3b354e4ff33fb1aaf343d11b6b946ec293a29f09412a95cc347b156'
STATE = 'provenance/patches/' + REVISION
ANCHORS = {'RELEASE_MANIFEST.json', 'TASK_COUNTS.json',
           'manifests/OBS_RIAL_FORMAL250_PLAN.jsonl', 'manifests/TMC_KNOWN_PLAN.jsonl'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def inside(root, relative):
    if not isinstance(relative, str) or '\\' in relative or ':' in relative:
        raise ValueError('Relative POSIX source path required')
    parts = PurePosixPath(relative).parts
    if not parts or relative.startswith('/') or any(x in ('.', '..') for x in parts):
        raise ValueError('Unsafe source chain path')
    result = Path(root).resolve()
    for part in parts:
        result = result / part
        if result.is_symlink(): raise ValueError('Source chain symlink forbidden')
    result.resolve().relative_to(Path(root).resolve())
    return result


def fingerprint(path):
    path = Path(path)
    return dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def exact(path, value):
    return Path(path).is_file() and fingerprint(path) == value


def validate_base(root, changes=None, *, allow_partial=False):
    root = Path(root).resolve()
    old_state = root / ('provenance/patches/' + BASE)
    receipt = read(root / 'provenance/ENGINEERING_VERIFICATION.json')
    transaction = read(old_state / 'transaction.json')
    raw = (old_state / 'CHANGED_FILES.json').read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != BASE_DIGEST or receipt.get('manifest_digest') != digest or transaction.get('manifest_digest') != digest:
        raise RuntimeError('FIX1_IMMUTABLE_MANIFEST_MISMATCH')
    required = dict(engineering_revision=BASE, status='VERIFIED_OFFLINE', patch_status='APPLIED_COMPLETE',
                    source_matches=True, tests_passed=True, native_episodes=0, optimizer_updates=0,
                    linux_power_loss_test='NOT_RUN')
    if any(receipt.get(k) != v or type(receipt.get(k)) is not type(v) for k, v in required.items()):
        raise RuntimeError('FIX1_ORIGINAL_VERIFICATION_INVALID')
    if transaction.get('engineering_revision') != BASE or transaction.get('status') != 'APPLIED_COMPLETE':
        raise RuntimeError('FIX1_ORIGINAL_TRANSACTION_INVALID')
    if receipt.get('manifest_path') != 'provenance/patches/' + BASE + '/CHANGED_FILES.json' or receipt.get('transaction_path') != 'provenance/patches/' + BASE + '/transaction.json':
        raise RuntimeError('FIX1_ORIGINAL_RECEIPT_PATH_MISMATCH')
    manifest = json.loads(raw.decode('utf-8-sig'))
    if manifest.get('schema') != 'TMC_INCREMENTAL_PATCH_V1' or not manifest.get('files'):
        raise RuntimeError('FIX1_SOURCE_INVENTORY_INVALID')
    changed = {x['path']: x for x in (changes or {}).get('files', [])}
    if len(changed) != len((changes or {}).get('files', [])):
        raise RuntimeError('FIX2_DUPLICATE_SOURCE_TRANSITION')
    for row in manifest['files']:
        relative = row['path']; path = inside(root, relative); expected = row['after']
        transition = changed.get(relative)
        if transition is not None:
            if transition['before'] != expected:
                raise RuntimeError('FIX2_BEFORE_DOES_NOT_CONTINUE_FIX1: ' + relative)
            if exact(path, transition['after']):
                if not exact(inside(root, STATE + '/backups/' + relative), expected):
                    raise RuntimeError('FIX1_ORIGINAL_SOURCE_BACKUP_MISSING: ' + relative)
                continue
            if not allow_partial:
                raise RuntimeError('FIX2_SOURCE_NOT_INSTALLED: ' + relative)
        if not exact(path, expected):
            raise RuntimeError('FIX1_SOURCE_DRIFT: ' + relative)
    anchors = manifest.get('base_checks', [])
    if len(anchors) != len(ANCHORS) or {x['path'] for x in anchors} != ANCHORS:
        raise RuntimeError('FIX1_SCIENCE_ANCHORS_INVALID')
    for row in anchors:
        if not exact(inside(root, row['path']), dict(bytes=row['bytes'], sha256=row['sha256'])):
            raise RuntimeError('FROZEN_SCIENCE_SOURCE_DRIFT: ' + row['path'])

    amendment = root / 'provenance/patches/OBS_TRAFFIC_RESET_EVIDENCE_R1/amendment.json'
    if amendment.exists():
        a = read(amendment); v = read(amendment.parent / 'verification.json')
        if (a.get('revision') != 'OBS_TRAFFIC_RESET_EVIDENCE_R1' or a.get('status') != 'APPLIED'
                or a.get('target') != 'suites/obs_rial/runner.py'
                or a.get('after_sha256') != '94b4045b327225ca7b03b31e96cec51bbbaeaff0e4dc060c304d799d4667e33c'
                or v.get('status') != 'VERIFIED_OFFLINE' or v.get('runner_sha256') != a['after_sha256']
                or v.get('result', {}).get('passed') is not True
                or fingerprint(root / a['target'])['sha256'] != a['after_sha256']):
            raise RuntimeError('EXISTING_OBS_AMENDMENT_DRIFT')
    return receipt


def validate_fix2_sources(root, *, require_receipt=True):
    root = Path(root).resolve(); state = root / STATE
    transaction = read(state / 'transaction.json'); raw = (state / 'CHANGED_FILES.json').read_bytes()
    digest = hashlib.sha256(raw).hexdigest(); manifest = json.loads(raw.decode('utf-8-sig'))
    if (transaction.get('status') != 'APPLIED_COMPLETE' or transaction.get('engineering_revision') != REVISION
            or transaction.get('manifest_digest') != digest or manifest.get('engineering_revision') != REVISION
            or manifest.get('base_fix1_manifest_digest') != BASE_DIGEST):
        raise RuntimeError('FIX2_SOURCE_CHAIN_TRANSACTION_INVALID')
    old = validate_base(root, manifest)
    for row in manifest['files']:
        if not exact(inside(root, row['path']), row['after']):
            raise RuntimeError('FIX2_SOURCE_DRIFT: ' + row['path'])
        if row['before'] is not None and not exact(inside(state, 'backups/' + row['path']), row['before']):
            raise RuntimeError('FIX2_ORIGINAL_BACKUP_DRIFT: ' + row['path'])
    for row in manifest.get('verification_support',[]):
        if not row['path'].startswith('tests/') or not exact(inside(root,row['path']),dict(bytes=row['bytes'],sha256=row['sha256'])):
            raise RuntimeError('FIX2_TEST_SOURCE_DRIFT: ' + row['path'])
    if not require_receipt: return dict(manifest_digest=digest, base_receipt=old)
    receipt = read(state / 'ENGINEERING_VERIFICATION.json')
    required = dict(engineering_revision=REVISION, manifest_digest=digest, status='VERIFIED_OFFLINE',
                    patch_status='APPLIED_COMPLETE', source_matches=True, tests_passed=True,
                    native_episodes=0, optimizer_updates=0)
    if any(receipt.get(k) != v or type(receipt.get(k)) is not type(v) for k, v in required.items()):
        raise RuntimeError('FIX2_OFFLINE_VERIFICATION_REQUIRED')
    return receipt
