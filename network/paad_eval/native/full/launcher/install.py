import os
import subprocess
import sys
import venv
from pathlib import Path
from .common import ROOT, atomic_json, now

def install():
    if sys.platform!='linux':raise RuntimeError('Linux installation only; no Windows/global environment changes')
    if sys.version_info[:2] not in ((3,10),(3,11)):raise RuntimeError('Use Python 3.10 or 3.11 to bootstrap the isolated release')
    env=os.environ.copy();env['PIP_CACHE_DIR']=str(ROOT/'.cache/pip');env['PYTHONNOUSERSITE']='1'
    for name in ('edge','leo','obs'):
        target=ROOT/'.venvs'/name
        if not (target/'bin/python').exists():venv.EnvBuilder(with_pip=True).create(target)
        subprocess.run([str(target/'bin/python'),'-m','pip','install','--requirement',str(ROOT/'deploy'/f'requirements-{name}.txt')],env=env,check=True)
    atomic_json(ROOT/'provenance/LINUX_INSTALL.json',dict(installed_utc=now(),platform=sys.platform,
        native_episodes=0,training_updates=0,environment_roots=['.venvs/edge','.venvs/leo','.venvs/obs']))

if __name__=='__main__':install()
