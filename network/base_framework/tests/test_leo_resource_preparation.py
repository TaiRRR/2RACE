import ast
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tarfile

import pytest

ROOT = Path(__file__).resolve().parents[1]


def module(relative):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location('fixture_' + path.stem, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


prepare = module('tools/prepare_server_resources.py')
deploy = module('build_tools/make_deploy.py')
java = module('tools/setup_linux_runtime.py')


def json_file(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def touch(path, data=b'fixture'):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def leo_fixture(root):
    target = root / 'resources/test_only/leo/checkpoint'
    names = ['fixture_%d_%s.h5' % (i, kind) for i in range(140) for kind in ('q', 'target')]
    for name in names:
        touch(target / name, prepare.HDF5_MAGIC + b'NOT_A_MODEL_UNIT_FIXTURE')
    touch(target / 'training_state.pkl')
    json_file(target / 'identity.json', {'fixture': True})
    json_file(root / 'resources/test_only/leo/portable_delta/manifest.json',
              dict(base_commit='fixture-commit', files=[dict(file=n) for n in names],
                   sample_validation=dict(models={names[0]: [1]})))
    json_file(target / 'portable_reconstruction_check.json',
              dict(status='PASS', base_commit_checked='fixture-commit', checks=[dict(model=names[0])]))
    return target, names


def test_independent_preparation_preserves_edge_failure_and_leo_success(tmp_path, monkeypatch):
    monkeypatch.delenv('JAVA_HOME', raising=False)
    for environment in ('edge', 'leo'):
        touch(tmp_path / '.venvs' / environment / 'bin/python')
    json_file(tmp_path / 'RESOURCE_MANIFEST.json', dict(files=[]))
    called = []

    def fake_run(arguments, *, check, cwd, stdout, stderr):
        called.append(arguments)
        if 'setup_linux_runtime.py' in arguments[1]:
            stdout.write('REAL_ERROR_TEXT_FROM_FAKE_JAVA_DOWNLOAD\n')
            raise subprocess.CalledProcessError(17, arguments)
        assert arguments[1] == 'tools/portable_leo_checkpoint.py'
        leo_fixture(cwd)

    receipt = prepare.prepare(tmp_path, run=fake_run)
    assert len(called) == 2
    assert receipt['status'] == 'PARTIAL_READY'
    assert receipt['environments']['edge']['commands'][0]['returncode'] == 17
    assert receipt['environments']['leo']['h5_files'] == 280
    log = tmp_path / receipt['environments']['edge']['commands'][0]['log']
    assert 'REAL_ERROR_TEXT_FROM_FAKE_JAVA_DOWNLOAD' in log.read_text()
    assert (tmp_path / receipt['history'] / 'receipt.json').is_file()
    assert receipt['native_episodes'] == receipt['optimizer_updates'] == 0


def test_two_failures_are_both_kept(tmp_path):
    result = prepare.prepare(tmp_path, run=lambda *a, **kw: pytest.fail('No subprocess expected'))
    assert {item['environment'] for item in result['errors']} == {'edge', 'leo'}


@pytest.mark.parametrize('change', ['failed_receipt', 'wrong_commit', 'missing_file', 'extra_file', 'wrong_header', 'missing_sample'])
def test_incomplete_or_false_reconstruction_receipt_rejected(tmp_path, change):
    target, names = leo_fixture(tmp_path)
    receipt_path = target / 'portable_reconstruction_check.json'
    receipt = json.loads(receipt_path.read_text())
    if change == 'failed_receipt':
        receipt['status'] = 'FAILED'
    elif change == 'wrong_commit':
        receipt['base_commit_checked'] = 'wrong'
    elif change == 'missing_file':
        (target / names[0]).unlink()
    elif change == 'extra_file':
        touch(target / 'unexpected.h5', prepare.HDF5_MAGIC)
    elif change == 'wrong_header':
        touch(target / names[0], b'not-hdf5')
    elif change == 'missing_sample':
        receipt['checks'] = []
    json_file(receipt_path, receipt)
    with pytest.raises(ValueError):
        prepare.validate_leo_checkpoint(tmp_path)


def test_valid_reconstruction_closure_skips_native_reconstruction(tmp_path):
    leo_fixture(tmp_path)
    touch(tmp_path / '.venvs/leo/bin/python')
    json_file(tmp_path / 'RESOURCE_MANIFEST.json', dict(files=[]))
    result = prepare.prepare_leo(tmp_path, lambda *a: pytest.fail('Must reuse valid reconstruction'))
    assert result['h5_files'] == 280 and result['test_only'] and not result['formal_checkpoint']


def test_other_environment_missing_resource_does_not_block_leo(tmp_path):
    leo_fixture(tmp_path)
    touch(tmp_path / '.venvs/leo/bin/python')
    json_file(tmp_path / 'RESOURCE_MANIFEST.json', dict(files=[
        dict(destination='vendor/edge/missing.java', bytes=10, required_by=['edge'])]))
    assert prepare.prepare_leo(tmp_path, lambda *a: pytest.fail('Must not reconstruct'))['h5_files'] == 280


def test_wrapper_preserves_failure_and_always_attempts_preparation():
    body = deploy.render('02_IMPORT_RESOURCES', 'import-resources')
    assert 'import-resources "$@" || fetch_status=$?' in body
    assert 'tools/prepare_server_resources.py || prepare_status=$?' in body
    assert body.index('|| fetch_status=$?') < body.index('tools/prepare_server_resources.py') < body.index('exit "$fetch_status"')
    assert 'exit "$prepare_status"' in body
    assert '\r' not in body
    tree = ast.parse((ROOT / 'build_tools/make_deploy.py').read_text())
    assert any(isinstance(node, ast.FunctionDef) and node.name == 'main' for node in tree.body)


def test_missing_security_backport_refuses_unsafe_extraction(monkeypatch):
    monkeypatch.setattr(java.tarfile, 'data_filter', None, raising=False)
    with pytest.raises(RuntimeError, match='no unsafe fallback'):
        java.require_safe_tar_filter()


def test_data_filter_rejects_archive_escape(tmp_path):
    safe_filter = java.require_safe_tar_filter()
    archive = tmp_path / 'fixture.tar'
    with tarfile.open(archive, 'w') as output:
        entry = tarfile.TarInfo('../escaped.txt')
        entry.size = 1
        output.addfile(entry, io.BytesIO(b'x'))
    destination = tmp_path / 'extract'
    destination.mkdir()
    with tarfile.open(archive) as source, pytest.raises(tarfile.FilterError):
        source.extractall(destination, filter=safe_filter)
    assert not (tmp_path / 'escaped.txt').exists()
