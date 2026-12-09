from importlib import metadata
from pathlib import Path
import sys
from .plan import PACKAGE
from .storage import read,atomic

def verify(run):
    run=Path(run)
    prefix=Path(sys.prefix).as_posix()
    allowed=['./miniconda3/envs/obs5_v12_eval_gpu1','./miniconda3/envs/rial_v12_eval_gpu1']
    if prefix not in allowed:raise RuntimeError('WRONG_DEDICATED_ENVIRONMENT')
    path=run/'ENVIRONMENT_BINDING.json'
    if path.exists() and read(path)['prefix']!=prefix:raise RuntimeError('RUN_ENVIRONMENT_CHANGED')
    expected_python=(PACKAGE/'runtime/PYTHON_VERSION.txt').read_text().strip()
    if '.'.join(map(str,sys.version_info[:3]))!=expected_python:raise RuntimeError('PYTHON_VERSION_DRIFT')
    found={}
    for p in (PACKAGE/'runtime/requirements-linux.lock.txt',run/'requirements-cuda-deps.lock.txt'):
        for line in p.read_text().splitlines():
            line=line.strip()
            if not line or line.startswith('#'):continue
            name,version=line.split('==')
            if metadata.version(name)!=version:raise RuntimeError('DEPENDENCY_VERSION_DRIFT: '+name)
            found[name]=version
    sel=read(run/'CUDA_BUILD_SELECTION.json')
    expected=sel['torch_version']+'+'+sel['build']
    if metadata.version('torch')!=expected:raise RuntimeError('CUDA_TORCH_WHEEL_VERSION_DRIFT')
    found['torch']=expected
    if not path.exists():atomic(path,dict(prefix=prefix,protected_others_untouched=True))
    atomic(run/'INSTALLED_LOCK_CHECK.json',dict(status='PASS',distributions=found,python=expected_python,CUDA_not_imported=True))
    return found
