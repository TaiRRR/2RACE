import hashlib
import json
from .common import ROOT, read_json, inside

REVISION = 'RTX3090_SERVER_R2_TMC_ORDER_FIX1'
TRANSACTION = 'provenance/patches/' + REVISION + '/transaction.json'
BASE_CHECKS = {'RELEASE_MANIFEST.json', 'TASK_COUNTS.json',
               'manifests/OBS_RIAL_FORMAL250_PLAN.jsonl', 'manifests/TMC_KNOWN_PLAN.jsonl'}


def assert_patch_complete_if_present(root=ROOT):
    path = root / TRANSACTION
    if path.exists() and read_json(path).get('status') != 'APPLIED_COMPLETE':
        raise RuntimeError('PATCH_TRANSACTION_INCOMPLETE: finish the same patch transaction before execution')
    fix2 = root / 'provenance/patches/RTX3090_SERVER_LEO_RUNTIME_FIX2/transaction.json'
    if fix2.exists() and read_json(fix2).get('status') != 'APPLIED_COMPLETE':
        raise RuntimeError('FIX2_PATCH_TRANSACTION_INCOMPLETE: resume the same source patch')
    fix3 = root / 'provenance/patches/RTX3090_SERVER_LEO_GPU_FIX3_R1/transaction.json'
    if fix3.exists() and read_json(fix3).get('status') != 'APPLIED_COMPLETE':
        raise RuntimeError('FIX3_PATCH_TRANSACTION_INCOMPLETE: resume the same GPU source patch')


def require_verified(root=ROOT):
    assert_patch_complete_if_present(root)
    fix3 = root / 'provenance/patches/RTX3090_SERVER_LEO_GPU_FIX3_R1/transaction.json'
    if fix3.exists():
        from .leo_gpu_chain import validate_sources
        current = validate_sources(root)
        old = read_json(root / 'provenance/ENGINEERING_VERIFICATION.json')
        return dict(old, execution_revision='RTX3090_SERVER_LEO_GPU_FIX3_R1',
                    execution_manifest_digest=current['manifest_digest'])
    fix2 = root / 'provenance/patches/RTX3090_SERVER_LEO_RUNTIME_FIX2/transaction.json'
    if fix2.exists():
        from .fix2_chain import validate_fix2_sources, validate_base, STATE
        current = validate_fix2_sources(root)
        old = validate_base(root, read_json(root / STATE / 'CHANGED_FILES.json'))


        return dict(old, execution_revision='RTX3090_SERVER_LEO_RUNTIME_FIX2',
                    execution_manifest_digest=current['manifest_digest'])
    path = root / 'provenance/ENGINEERING_VERIFICATION.json'
    if not path.is_file():
        raise RuntimeError('ENGINEERING_VERIFICATION_REQUIRED: apply and verify FIX1 first')
    receipt = read_json(path)
    required = dict(engineering_revision=REVISION, status='VERIFIED_OFFLINE',
                    patch_status='APPLIED_COMPLETE', source_matches=True,
                    tests_passed=True, native_episodes=0, optimizer_updates=0,
                    linux_power_loss_test='NOT_RUN')
    if any(receipt.get(k) != v or type(receipt.get(k)) is not type(v) for k, v in required.items()):
        raise RuntimeError('ENGINEERING_VERIFICATION_INVALID: exact offline FIX1 receipt required')
    if inside(root, receipt.get('transaction_path', '')) != root.resolve() / TRANSACTION:
        raise RuntimeError('ENGINEERING_VERIFICATION_INVALID: transaction path mismatch')
    transaction = read_json(root / TRANSACTION)
    digest = receipt.get('manifest_digest')
    if not isinstance(digest, str) or not digest or digest != transaction.get('manifest_digest'):
        raise RuntimeError('ENGINEERING_VERIFICATION_INVALID: patch manifest digest mismatch')
    if transaction.get('status') != 'APPLIED_COMPLETE':
        raise RuntimeError('PATCH_TRANSACTION_INCOMPLETE')
    expected_manifest = root.resolve() / ('provenance/patches/' + REVISION + '/CHANGED_FILES.json')
    manifest_path = inside(root, receipt.get('manifest_path', ''))
    if manifest_path != expected_manifest:
        raise RuntimeError('ENGINEERING_VERIFICATION_INVALID: patch source manifest path mismatch')
    raw = manifest_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise RuntimeError('ENGINEERING_VERIFICATION_INVALID: saved source manifest digest mismatch')
    source = json.loads(raw.decode('utf-8-sig'))
    if source.get('schema') != 'TMC_INCREMENTAL_PATCH_V1' or not source.get('files'):
        raise RuntimeError('ENGINEERING_VERIFICATION_INVALID: missing finite changed-source inventory')
    paths = set()
    for row in source['files']:
        path = row['path']
        if path in paths: raise RuntimeError('Duplicate changed-source identity')
        paths.add(path)
        target = inside(root, path)
        expected = row['after']


        if target.stat().st_size != expected['bytes'] or hashlib.sha256(target.read_bytes()).hexdigest() != expected['sha256']:
            raise RuntimeError('ENGINEERING_SOURCE_DRIFT: ' + path + '; rerun patch check/verify before starting')
    anchors = source.get('base_checks', [])
    if len(anchors) != len(BASE_CHECKS) or {row['path'] for row in anchors} != BASE_CHECKS:
        raise RuntimeError('ENGINEERING_VERIFICATION_INVALID: all four original release/science anchors are required')
    for anchor in anchors:
        target = inside(root, anchor['path'])
        if target.stat().st_size != anchor['bytes'] or hashlib.sha256(target.read_bytes()).hexdigest() != anchor['sha256']:
            raise RuntimeError('FROZEN_SCIENCE_SOURCE_DRIFT: ' + anchor['path'])
    return receipt


def require_fix2_verified(root=ROOT):
    assert_patch_complete_if_present(root)
    from .fix2_chain import validate_fix2_sources
    return validate_fix2_sources(root)


def require_train_parity(root=ROOT):
    import os
    if os.environ.get("TMC_NETWORK_SUPPLEMENT") == "2RACE_NETWORK_SUPPLEMENT_R1":
        from tmc_net.leo_train_fast import require_parity
        return require_parity(root)
    if (root / 'provenance/patches/RTX3090_SERVER_LEO_GPU_FIX3_R1/transaction.json').exists():
        from tmc_net.leo_gpu import require_qualification
        return require_qualification(root)
    require_fix2_verified(root)
    from tmc_net.leo_train_fast import require_parity
    return require_parity(root)
