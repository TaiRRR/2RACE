import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
from datetime import datetime, timezone

CAMPAIGN = '2RACE_RIAL_MMR_TJL_SUPP2250_R1'
GPU_UUID = 'GPU-1d0470b5-de6b-e45e-0488-b78a7f45f611'


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def choose_python(args, target):
    if args.python:
        candidates = [Path(args.python).expanduser().absolute()]
    else:
        candidates = []

        for settings in (target / 'runtime_settings.json',
                         Path(args.source).expanduser() / 'runtime_settings.json'):
            if settings.is_file():
                value = load(settings).get('obs_python')
                if value:
                    candidates.append(Path(value).expanduser().absolute())
        if os.environ.get('TMC_OBS_PYTHON'):
            candidates.append(Path(os.environ['TMC_OBS_PYTHON']).expanduser().absolute())
        old = Path.home() / '2RACE_NETWORK_SUPPLEMENT_R1/runs/2RACE_NETWORK_SUPPLEMENT_R1/run.json'
        if old.is_file():
            legacy = load(old).get('resource_roots', {}).get('legacy_root')
            if legacy:
                candidates.append(Path(legacy) / '.venvs/obs/bin/python')
        candidates.append(Path.home() / 'release_assets/RTX3090_SERVER_TMC_OBS_RIAL_R04_R31_R2/.venvs/obs/bin/python')
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.absolute()
    raise FileNotFoundError(
        'Existing OBS/RIAL Python not found in the recorded locations. '
        'Use INSTALL.py --python /absolute/path/to/the/existing/venv/bin/python. '
        'No dependencies were installed and no GPU test was run.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default=str(Path.home() / '2RACE_OBS_CBTS_TJ_R1'),
                        help='Existing CBTS package; only its Python setting is reused')
    parser.add_argument('--target', default=str(Path.home() / CAMPAIGN))
    parser.add_argument('--python', help='Explicit existing OBS/RIAL virtual-environment interpreter')
    args = parser.parse_args()
    package = Path(__file__).resolve().parent
    target = Path(args.target).expanduser().resolve()
    source = Path(args.source).expanduser().resolve()
    if target == source or target in source.parents or source in target.parents:
        raise ValueError('Use an independent MMR directory alongside the existing CBTS campaign')
    interpreter = choose_python(args, target)
    profile = package / 'resources/RIAL'
    entries = load(profile / 'MODEL_INDEX.json')
    expected = {('LargeTrafficJunction', f'model_{i}') for i in range(3)}
    if len(entries) != 3 or {(r['environment'], r['model_id']) for r in entries} != expected:
        raise ValueError('The package must include the three original RIAL TJ-L checkpoints')
    for entry in entries:
        checkpoint = profile / entry['path']
        if not checkpoint.is_file() or checkpoint.stat().st_size != entry['bytes']:
            raise FileNotFoundError('Incomplete packaged RIAL checkpoint: ' + str(checkpoint))
    runtime = dict(campaign=CAMPAIGN, obs_python=str(interpreter), physical_gpu=0,
                   gpu_uuid=GPU_UUID, rial_profile=str(target / 'resources/RIAL'))
    target.mkdir(parents=True, exist_ok=True)
    run = target / 'runs' / CAMPAIGN
    run.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(run / 'worker.lock'), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('This MMR campaign is active; use MONITOR.sh or RESUME.sh')
        config = target / 'runtime_settings.json'
        if config.is_file() and load(config) != runtime and (run / 'tasks.jsonl').is_file():
            raise ValueError('An existing MMR run uses different resource paths')

        sys.path.insert(0, str(package))
        from supplement.plan import build_tasks, freeze
        from supplement.state import canonical
        tasks = build_tasks()
        registered = run / 'tasks.jsonl'
        encoded = b''.join(canonical(task) + b'\n' for task in tasks)
        if registered.is_file() and registered.read_bytes() != encoded:
            raise ValueError('Existing tasks differ from this frozen 2250-task package')
        manifest = load(package / 'PACKAGE_FILES.json')['files']
        backup = target / 'code_backups' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        for name in manifest:
            relative = Path(name)
            if relative.is_absolute() or '..' in relative.parts or relative.parts[0] in ('runs', 'code_backups'):
                raise ValueError('Invalid package path: ' + name)
            src, dst = package / relative, target / relative
            if src.resolve() == dst.resolve():
                if dst.suffix == '.sh':
                    dst.chmod(0o755)
                continue
            data = src.read_bytes()
            if dst.is_file() and dst.read_bytes() == data:
                continue
            if dst.exists():
                previous = backup / relative
                previous.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dst, previous)
            dst.parent.mkdir(parents=True, exist_ok=True)
            temporary = dst.with_name(dst.name + '.install_tmp')
            temporary.write_bytes(data)
            os.replace(temporary, dst)
            if dst.suffix == '.sh':
                dst.chmod(0o755)
        temporary = config.with_name(config.name + '.install_tmp')
        temporary.write_text(json.dumps(runtime, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        os.replace(temporary, config)
        freeze(run, tasks, dict(package_root=target, rial_profile=target / 'resources/RIAL'))
        print('安装完成: ' + str(target))
        print('计划: RIAL / MMR / TJ-L；3模型 × 3固定阈值 × 250 = 2250 回合。')
        print('每个回合使用已冻结的新评估随机流；原实验结果保持在原目录。')
        print('Python: ' + str(interpreter))
        print('物理 GPU0；模型内部 cuda:0。')
        print('启动: cd "' + str(target) + '" && bash START.sh')
        return 0
    finally:
        os.close(fd)


if __name__ == '__main__':
    raise SystemExit(main())

