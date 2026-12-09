import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
from datetime import datetime, timezone


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default=str(Path.home() / '2RACE_NETWORK_SUPPLEMENT_R1'))
    parser.add_argument('--target', default=str(Path.home() / '2RACE_OBS_CBTS_TJ_R1'))
    parser.add_argument('--obs-root')
    parser.add_argument('--obs-python')
    args = parser.parse_args()
    package = Path(__file__).resolve().parent
    parent = Path(args.source).expanduser().resolve()
    target = Path(args.target).expanduser().resolve()
    if target == parent or target in parent.parents or parent in target.parents:
        raise ValueError('Use an independent CBTS directory alongside the existing campaign')
    old_run = parent / 'runs/2RACE_NETWORK_SUPPLEMENT_R1/run.json'
    resources = load(old_run).get('resource_roots', {}) if old_run.is_file() else {}
    legacy = Path(resources.get('legacy_root', Path.home() /
                  'release_assets/RTX3090_SERVER_TMC_OBS_RIAL_R04_R31_R2'))
    obs = Path(args.obs_root or resources.get('obs_root',
               Path.home() / '2RACE_DIRECT_R1')).expanduser().resolve()
    interpreter = Path(args.obs_python or os.environ.get('TMC_OBS_PYTHON') or
                       legacy / '.venvs/obs/bin/python').expanduser().absolute()
    if not interpreter.is_file() or not os.access(interpreter, os.X_OK):
        raise FileNotFoundError('Existing OBS Python interpreter: ' + str(interpreter))
    candidates = [obs / 'methods/2RACE/e/profiles/OBS',
                  obs / ('methods/2RACE_NATIVE_ARRIVAL_BACKUP/frozen_source/'
                         'dual_v12_bin1215/sources/Q058_SUPPLEMENT_READY/engine/profiles/OBS')]
    profile = next((p for p in candidates if (p / 'MODEL_INDEX.json').is_file()), None)
    if profile is None:
        raise FileNotFoundError('Frozen OBS MODEL_INDEX.json under ' + str(obs))
    entries = [r for r in load(profile / 'MODEL_INDEX.json')
               if r['environment'] in ('SmallTrafficJunction', 'LargeTrafficJunction')
               and r['model_id'] in ('model_0', 'model_1', 'model_2')]
    if len(entries) != 6:
        raise ValueError('Expected six frozen TJ victim checkpoints')
    for entry in entries:
        if not (profile / entry['path']).is_file():
            raise FileNotFoundError('Frozen victim checkpoint: ' + str(profile / entry['path']))
    runtime = dict(campaign='2RACE_OBS_CBTS_TJ_R1', parent_campaign=str(parent),
                   obs_root=str(obs), obs_python=str(interpreter), physical_gpu=0,
                   gpu_uuid='GPU-1d0470b5-de6b-e45e-0488-b78a7f45f611')
    target.mkdir(parents=True, exist_ok=True)
    run = target / 'runs/2RACE_OBS_CBTS_TJ_R1'
    run.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(run / 'worker.lock'), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('This CBTS campaign is active; use its RESUME.sh instead of reinstalling')
        config = target / 'runtime_settings.json'
        if config.is_file() and load(config) != runtime and (run / 'tasks.jsonl').is_file():
            raise ValueError('A registered CBTS run already uses different resource paths')
        manifest = load(package / 'PACKAGE_FILES.json')['files']
        changed = []
        backup = target / 'code_backups' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        for name in manifest:
            relative = Path(name)
            if relative.is_absolute() or '..' in relative.parts or relative.parts[0] == 'runs':
                raise ValueError('Invalid package path: ' + name)
            src = package / relative
            dst = target / relative
            if src.resolve() == dst.resolve():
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
            changed.append(name)
        temporary = config.with_name(config.name + '.install_tmp')
        temporary.write_text(json.dumps(runtime, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        os.replace(temporary, config)
        sys.path.insert(0, str(target))
        from supplement.plan import build_tasks, freeze
        tasks = build_tasks()
        freeze(run, tasks, dict(package_root=target, obs_root=obs))
        print('安装完成: ' + str(target))
        print('实验设置: OBS / CBTS / TJ-S,TJ-L / 18 configurations / 4500 episodes')
        print('OBS Python: ' + str(interpreter))
        print('物理设备: GPU0；模型内部设备: cuda:0')
        print('启动命令: cd "' + str(target) + '" && bash START.sh')
        return 0
    finally:
        os.close(fd)


if __name__ == '__main__':
    raise SystemExit(main())
