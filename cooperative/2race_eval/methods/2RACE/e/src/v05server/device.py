from pathlib import Path
import sys
from importlib import metadata
from rial_eval.storage import read,atomic
from .contract import PACKAGE,RUN_ID,PREFIX

def install_check(run):
 run=Path(run)
 if Path(sys.prefix).as_posix()!=PREFIX:raise RuntimeError('WRONG_DEDICATED_V05_ENVIRONMENT')
 expected=(PACKAGE/'runtime/PYTHON_VERSION.txt').read_text().strip()
 if '.'.join(map(str,sys.version_info[:3]))!=expected:raise RuntimeError('PYTHON_VERSION_DRIFT')
 found={}
 for p in (PACKAGE/'runtime/requirements-linux.lock.txt',run/'requirements-cuda-deps.lock.txt'):
  for line in p.read_text().splitlines():
   if not line.strip() or line.startswith('#'):continue
   name,version=line.strip().split('==')
   if metadata.version(name)!=version:raise RuntimeError('DEPENDENCY_VERSION_DRIFT: '+name)
   found[name]=version
 sel=read(run/'CUDA_BUILD_SELECTION.json');want=sel['torch_version']+'+'+sel['build']
 if metadata.version('torch')!=want:raise RuntimeError('PINNED_CUDA_TORCH_REQUIRED')
 found['torch']=want
 atomic(run/'INSTALLED_LOCK_CHECK.json',dict(status='PASS',prefix=PREFIX,python=expected,distributions=found))
 return found

def original():
 from rial_eval import device,installation
 device.PACKAGE=PACKAGE;device.RUN_ID=RUN_ID
 installation.verify=install_check
 return device
def preflight(run):
 binding=original().preflight(run)
 receipt=read(Path(run)/'PREFLIGHT.json')
 receipt['model_files']=len(read(PACKAGE/'MODEL_INDEX.json'))
 atomic(Path(run)/'PREFLIGHT.json',receipt)
 return binding
def select_build(run):return original().select_build(run)
def guard(run):return original().guard(run)
