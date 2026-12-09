from pathlib import Path
import datetime
import json
import os
import shutil
import subprocess
import tarfile
import urllib.request

ROOT=Path(__file__).resolve().parents[1]

def require_safe_tar_filter():


    if not callable(getattr(tarfile,'data_filter',None)):
        raise RuntimeError('Safe Java archive extraction requires a patched Python build '
                           'providing tarfile.data_filter; no unsafe fallback')
    return tarfile.data_filter

def main():
    if os.name=='nt': raise SystemExit('Linux preparation script only; not executed on Windows')
    safe_filter=require_safe_tar_filter()
    out=ROOT/'tools/edge_runtime'; cache=ROOT/'.cache/runtime'; out.mkdir(parents=True,exist_ok=True); cache.mkdir(parents=True,exist_ok=True)
    url='https://aka.ms/download-jdk/microsoft-jdk-17-linux-x64.tar.gz'
    archive=cache/'microsoft-jdk-17-linux-x64.tar.gz'
    if not archive.exists():
        partial=archive.with_name(archive.name+'.partial-'+str(os.getpid()))
        with urllib.request.urlopen(url,timeout=180) as src, partial.open('xb') as dst:
            shutil.copyfileobj(src,dst)
        partial.rename(archive)
    if not list(out.glob('jdk-17*/bin/java')):
        with tarfile.open(archive) as tar:
            tar.extractall(out,filter=safe_filter)
    java=next(out.glob('jdk-17*/bin/java'))
    result=subprocess.run([str(java),'-version'],capture_output=True,text=True,check=True)
    receipt=dict(url=url,actual_version=result.stdout+result.stderr,installed_root=str(java.parent.parent.relative_to(ROOT)),
                 actual_platform='Linux',installed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 license='GPLv2 with Classpath Exception: inspect extracted legal directory',server_smoke_performed=False)
    (ROOT/'provenance/LINUX_JAVA_RUNTIME.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(java.parent.parent)

if __name__=='__main__': main()
