from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from edge_supplement.assets import FULL_RUN_ID, bind_assets, validate_bound_assets
from edge_supplement.plan import build_tasks, freeze, summary
from edge_supplement.state import (CAMPAIGN, CHAIN, GPU_UUID, atomic, digest, read,
                                   kernel_lock, utc)

ROOT = Path(__file__).resolve().parent
MMR_CAMPAIGN = '2RACE_RIAL_MMR_TJL_SUPP2250_R1'

MMR_CHECK = r'''
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1])
sys.path.insert(0,str(root))
from supplement.plan import build_tasks
from supplement.state import canonical,CAMPAIGN,GPU_UUID
tasks=build_tasks()
encoded=b''.join(canonical(t)+b'\n' for t in tasks)
path=root/'runs'/CAMPAIGN/'tasks.jsonl'
if path.exists() and path.read_bytes()!=encoded:
    raise ValueError('Existing MMR tasks differ from the registered plan; never replace the interrupted queue')
print(json.dumps(dict(campaign=CAMPAIGN,total=len(tasks),gpu_uuid=GPU_UUID,
    task_sha256=hashlib.sha256(encoded).hexdigest())))
'''


def interpreter_path(value):

    path = Path(value).expanduser().absolute()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise FileNotFoundError('Existing Python interpreter is unavailable: ' + str(path))
    return str(path)


def check_source():
    manifest_path = ROOT / 'PACKAGE_FILES.json'
    if manifest_path.is_file():
        manifest = read(manifest_path)
        for relative, expected in manifest['sha256'].items():
            path = (ROOT / relative).resolve()
            path.relative_to(ROOT)
            if digest(path) != expected:
                raise ValueError('Package file changed: ' + relative)
    count = 0
    for path in [ROOT / 'INSTALL.py', ROOT / 'chain.py', ROOT / 'edge_control.py', ROOT / 'edge_worker.py',
                 *sorted((ROOT / 'edge_supplement').glob('*.py'))]:
        compile(path.read_text(encoding='utf-8'), str(path), 'exec')
        count += 1
    return count


def check_mmr(mmr_root, mmr_python):
    for relative in ('control.py', 'runtime_settings.json', 'supplement/plan.py', 'supplement/state.py'):
        if not (mmr_root / relative).is_file():
            raise FileNotFoundError('Existing MMR package file is missing: ' + str(mmr_root / relative))
    expected = read(ROOT / 'data/MMR_PLAN_BINDING.json')
    for relative, expected_digest in expected['scientific_data_sha256'].items():
        if digest(mmr_root / relative) != expected_digest:
            raise ValueError('Existing MMR scientific plan differs: ' + relative)
    result = subprocess.run([mmr_python, '-B', '-c', MMR_CHECK, str(mmr_root)],
                            cwd=mmr_root, stdin=subprocess.DEVNULL, capture_output=True,
                            text=True, timeout=30, check=False,
                            env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
    if result.returncode:
        raise RuntimeError('MMR registered-plan validation failed:\n' + result.stderr[-12000:])
    bound = json.loads(result.stdout)
    if (bound.get('campaign') != MMR_CAMPAIGN or bound.get('total') != 2250 or
            bound.get('gpu_uuid') != GPU_UUID or bound.get('task_sha256') != expected['task_sha256']):
        raise ValueError('MMR campaign identity, seed plan or existing GPU0 binding differs')
    return bound


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mmr-root', default=str(Path.home() / MMR_CAMPAIGN))
    parser.add_argument('--full-root', default=str(Path.home() / 'release_assets/RTX3090_SERVER_ORIGINAL_FULLSCALE_R8'))
    parser.add_argument('--full-run')
    parser.add_argument('--edge-python')
    parser.add_argument('--mmr-python', default=sys.executable)
    args = parser.parse_args()
    mmr_root = Path(args.mmr_root).expanduser().resolve(strict=True)
    full_root = Path(args.full_root).expanduser().resolve(strict=True)
    full_run = Path(args.full_run).expanduser().resolve(strict=True) if args.full_run else full_root / 'runs' / FULL_RUN_ID
    edge_python = interpreter_path(args.edge_python or full_root / '.venvs/edge/bin/python')
    mmr_python = interpreter_path(args.mmr_python)
    descriptors = []
    try:
        for path in (ROOT / 'runs' / CHAIN / 'chain.worker.lock', ROOT / 'runs' / CAMPAIGN / 'worker.lock'):
            descriptor = kernel_lock(path)
            if descriptor is None:
                raise RuntimeError('This supplement is already active; use RESUME_ALL.sh instead of reinstalling')
            descriptors.append(descriptor)
        print('[1/4] 检查本包源码和固定实验计划...', flush=True)
        count = check_source()
        print(f'      本包入口与补充模块 {count} 个文件语法通过。', flush=True)
        print('[2/4] 绑定现有 MMR 2250 清单，保留已有种子与结果...', flush=True)
        mmr = check_mmr(mmr_root, mmr_python)
        print('      已确认原 MMR 2250 个任务及其随机种子。', flush=True)
        print('[3/4] 读取原 FULL EDGE seeds 0..4 的冻结 victim/PA-AD 指针及文件摘要...', flush=True)

        for relative in ('runtime/edge_fix/PILOT_FIX_20261016_R1/tmc-peersim.jar',
                         'vendor/upstream/peersim_agents/EetherTopologies/network_2_clusters.json',
                         'vendor/upstream/peersim_environment/src/peersim-gym/peersim_gym/envs/configs/config-basic-BASE.txt'):
            if not (full_root / relative).is_file():
                raise FileNotFoundError('Required original EDGE resource: ' + str(full_root / relative))
        path = ROOT / 'runtime_settings.json'
        if path.exists():
            conf = read(path)
            expected = dict(mmr_root=str(mmr_root), mmr_python=mmr_python,
                            edge_python=edge_python, full_root=str(full_root),
                            full_run_root=str(full_run.resolve()), gpu_uuid=GPU_UUID)
            if any(conf.get(key) != value for key, value in expected.items()):
                raise ValueError('Existing installed resource paths differ; keep the original installation location')
            validate_bound_assets(conf)
        else:
            assets = bind_assets(full_root, full_run)
            conf = dict(schema='2RACE_MMR_EDGE_CHAIN_SETTINGS_V1', campaign=CHAIN,
                        mmr_root=str(mmr_root), mmr_python=mmr_python,
                        edge_python=edge_python, full_root=str(full_root), full_run_root=str(full_run.resolve()),
                        gpu_uuid=GPU_UUID, physical_gpu=0, assets=assets,
                        mmr_task_sha256=mmr['task_sha256'], installed_utc=utc())
            atomic(path, conf)
        print('      5 对原模型已绑定；新增训练回合 0，新增校准回合 0。', flush=True)
        print('[4/4] 登记独立 FULL EDGE PA-AD 750 回合与串行顺序...', flush=True)
        freeze(ROOT / 'runs' / CAMPAIGN, build_tasks(), conf)
        atomic(ROOT / 'INSTALL_RECEIPT.json', dict(status='INSTALLED', checked_utc=utc(),
               mmr=mmr, edge=summary(), combined_registered_total=3000, training_episodes=0,
               sequence=[MMR_CAMPAIGN, CAMPAIGN]))
        print('安装完成。运行 bash RUN_ALL.sh 即可恢复 MMR，完成后自动进行 FULL EDGE PA-AD。', flush=True)
        return 0
    except Exception as error:
        print(f'安装停止：{type(error).__name__}: {error}', file=sys.stderr, flush=True)
        return 2
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


if __name__ == '__main__':
    raise SystemExit(main())
