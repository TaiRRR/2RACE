import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
HDF5_MAGIC = b'\x89HDF\r\n\x1a\n'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def required_inputs(root, environment):
    missing = []
    for item in read_json(root / 'RESOURCE_MANIFEST.json')['files']:
        if environment not in item['required_by']:
            continue
        path = (root / item['destination']).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError('Resource destination escapes release: ' + item['destination'])
        valid = path.is_file() and path.stat().st_size == item['bytes']
        if valid:
            with path.open('rb') as stream:
                valid = not stream.read(128).startswith(b'version https://git-lfs.github.com/spec')
        if not valid:
            missing.append(item['destination'])
    if missing:
        raise FileNotFoundError('Incomplete locked ' + environment + ' resources: ' + ', '.join(missing))


def validate_leo_checkpoint(root):
    target = root / 'resources/test_only/leo/checkpoint'
    manifest = read_json(root / 'resources/test_only/leo/portable_delta/manifest.json')
    expected = {entry['file'] for entry in manifest['files']}
    if (len(manifest['files']) != 280 or len(expected) != 280
            or any(Path(name).name != name for name in expected)):
        raise ValueError('TEST_ONLY payload must name exactly 280 unique local H5 files')
    actual = {path.name for path in target.glob('*.h5') if path.is_file()}
    if actual != expected:
        raise ValueError('TEST_ONLY H5 closure mismatch: missing=%d unexpected=%d' %
                         (len(expected - actual), len(actual - expected)))
    for name in sorted(expected):
        with (target / name).open('rb') as stream:
            if stream.read(8) != HDF5_MAGIC:
                raise ValueError('Invalid HDF5 header: ' + name)
    receipt = read_json(target / 'portable_reconstruction_check.json')
    if receipt.get('status') != 'PASS':
        raise ValueError('Native reconstruction sample receipt is not PASS')
    if receipt.get('base_commit_checked') != manifest['base_commit']:
        raise ValueError('Reconstruction receipt is bound to a different author base')
    expected_samples = set(manifest['sample_validation']['models'])
    checked_samples = {item['model'] for item in receipt.get('checks', [])}
    if not expected_samples or checked_samples != expected_samples:
        raise ValueError('Native reconstruction sample evidence is incomplete')
    for name in ('training_state.pkl', 'identity.json'):
        if not (target / name).is_file():
            raise FileNotFoundError('Missing TEST_ONLY checkpoint companion: ' + name)
    return dict(status='VERIFIED_RESOURCE_CLOSURE', h5_files=280,
                native_sample_receipt='resources/test_only/leo/checkpoint/portable_reconstruction_check.json',
                test_only=True, formal_checkpoint=False)


def prepare_edge(root, command):
    python = root / '.venvs/edge/bin/python'
    if not python.is_file():
        raise FileNotFoundError(str(python))
    required_inputs(root, 'edge')
    if not list((root / 'tools/edge_runtime').glob('jdk-17*/bin/javac')) and not os.environ.get('JAVA_HOME'):
        command([str(python), 'tools/setup_linux_runtime.py'])
    base = root / 'provenance/EDGE_BUILD.json'
    if not base.exists():
        command([str(python), 'tools/setup_edge_source.py'])
    if read_json(base).get('status') != 'COMPILED' or not (root / 'runtime/edge/tmc-peersim.jar').is_file():
        raise RuntimeError('Java base compile receipt/artifact incomplete; preserve history before repair')
    fixed = root / 'runtime/edge_fix/PILOT_FIX_20261016_R1/build_receipt.json'
    if not fixed.exists():
        command([str(python), 'tools/setup_edge_fix.py'])
    result = read_json(fixed)
    jar = root / 'runtime/edge_fix/PILOT_FIX_20261016_R1/tmc-peersim.jar'
    if (result.get('status') != 'COMPILED' or result.get('response_snapshot_before_unpause') is not True
            or not jar.is_file()):
        raise RuntimeError('Java fixed compile receipt/artifact incomplete; preserve history before repair')
    return dict(status='VERIFIED_RESOURCE_CLOSURE', jar=jar.relative_to(root).as_posix())


def prepare_leo(root, command):
    python = root / '.venvs/leo/bin/python'
    if not python.is_file():
        raise FileNotFoundError(str(python))
    required_inputs(root, 'leo')
    try:
        return validate_leo_checkpoint(root)
    except (OSError, ValueError, KeyError, TypeError):

        command([str(python), 'tools/portable_leo_checkpoint.py', 'reconstruct', '--payload',
                 'resources/test_only/leo/portable_delta', '--destination',
                 'resources/test_only/leo/checkpoint'])
    return validate_leo_checkpoint(root)


def prepare(root=ROOT, run=subprocess.run):
    root = Path(root).resolve()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    history = root / 'provenance/resource_preparation' / (stamp + '-' + str(os.getpid()))
    history.mkdir(parents=True, exist_ok=False)
    receipt = dict(started_utc=stamp, environments={}, errors=[], native_episodes=0,
                   optimizer_updates=0, server_smoke_performed=False)
    for environment, operation in (('edge', prepare_edge), ('leo', prepare_leo)):
        commands = []

        def command(arguments):
            log = history / ('%s-%02d.log' % (environment, len(commands) + 1))
            entry = dict(command=arguments, log=log.relative_to(root).as_posix())
            commands.append(entry)
            with log.open('w', encoding='utf-8') as output:
                try:
                    run(arguments, check=True, cwd=root, stdout=output, stderr=subprocess.STDOUT)
                    entry['returncode'] = 0
                except subprocess.CalledProcessError as exc:
                    entry['returncode'] = exc.returncode
                    raise
                finally:
                    output.flush()
                    print(log.read_text(encoding='utf-8', errors='replace'), end='', flush=True)

        try:
            result = operation(root, command)
            result['commands'] = commands
        except Exception as exc:
            result = dict(status='FAILED', error=type(exc).__name__ + ': ' + str(exc),
                          traceback=traceback.format_exc(), commands=commands)
            receipt['errors'].append(dict(environment=environment, error=result['error']))
            print(environment + ': ' + result['error'], file=sys.stderr, flush=True)
        receipt['environments'][environment] = result
    receipt['status'] = 'PARTIAL_READY' if receipt['errors'] else 'PREPARED_NOT_NATIVE_TESTED'
    receipt['history'] = history.relative_to(root).as_posix()
    encoded = json.dumps(receipt, indent=2)
    (history / 'receipt.json').write_text(encoded, encoding='utf-8')
    latest = root / 'provenance/SERVER_RESOURCE_PREPARATION.json'
    pending = latest.with_suffix('.json.pending')
    pending.write_text(encoded, encoding='utf-8')
    os.replace(pending, latest)
    return receipt


def main():
    if sys.platform != 'linux':
        raise RuntimeError('Linux resource preparation only; local R2 native episodes=0')
    receipt = prepare()
    print(json.dumps(receipt, indent=2))
    return int(bool(receipt['errors']))


if __name__ == '__main__':
    raise SystemExit(main())
