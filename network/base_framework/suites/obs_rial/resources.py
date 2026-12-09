import argparse
import json
from pathlib import Path
import shutil
import time
import urllib.parse
import urllib.request
from .build_assets import namespace

ROOT=Path(__file__).resolve().parents[2]


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def acquire(target,url,expected,source=None):
    if target.is_file():
        if target.stat().st_size!=expected:raise ValueError('Existing resource length differs; preserved: '+str(target))
        return 'REUSED'
    target.parent.mkdir(parents=True,exist_ok=True)
    partial=target.with_name(target.name+'.partial')
    if partial.exists():partial.rename(partial.with_name(partial.name+'.retained.'+str(time.time_ns())))
    if source is not None:
        if source.stat().st_size!=expected:raise ValueError('Source model/resource length mismatch: '+str(source))
        shutil.copyfile(source,partial)
    else:
        request=urllib.request.Request(url,headers={'User-Agent':'TMC-fixed-resource-builder'})
        with urllib.request.urlopen(request,timeout=120) as response,partial.open('xb') as stream:
            shutil.copyfileobj(response,stream)
    if partial.stat().st_size!=expected:raise ValueError('Incomplete fixed resource retained: '+str(partial))
    with partial.open('rb') as stream:
        if stream.read(128).startswith(b'version https://git-lfs'):raise ValueError('LFS pointer is not model data')
    partial.rename(target)
    return 'IMPORTED' if source else 'FETCHED'


def reconstruct(root=ROOT,official_root=None):
    root=Path(root);recipe=read(root/'resources/obs_rial/SOURCE_RECONSTRUCTION.json')
    official=Path(official_root) if official_root else root/'resources/obs_rial/official'
    runtime=root/'resources/obs_rial/runtime';records=[]
    for entry in recipe['files']:
        path=official/entry['path']
        if path.stat().st_size!=entry['official_bytes']:raise ValueError('Pinned source length differs: '+entry['path'])
        lines=path.read_text(encoding='utf-8').splitlines(keepends=True)
        for edit in reversed(entry['edits']):
            if lines[edit['start']:edit['end']]!=edit['old']:raise ValueError('Frozen patch input differs: '+entry['path'])
            lines[edit['start']:edit['end']]=edit['new']
        target=runtime/entry['path'];target.parent.mkdir(parents=True,exist_ok=True)
        text=namespace(''.join(lines))
        if target.exists() and target.read_text(encoding='utf-8')!=text:raise ValueError('Existing reconstructed source differs; preserved')
        if not target.exists():target.write_text(text,encoding='utf-8',newline='\n')
        records.append(entry['path'])
    return dict(status='RECONSTRUCTED_FROZEN_SOURCE',files=records,upstream_bundled=False,native_started=False)


def import_resources(root=ROOT,*,model_root=None,legacy_root=None,fetch=False):
    root=Path(root);recipe=read(root/'resources/obs_rial/SOURCE_RECONSTRUCTION.json');records=[];errors=[]
    raw='https://raw.githubusercontent.com/maxstanden/weakest-link/'+recipe['commit']+'/'
    for entry in recipe['files']:
        try:
            source=Path(legacy_root)/entry['path'] if legacy_root else None
            target=root/'resources/obs_rial/official'/entry['path']
            if not source and not fetch and not target.exists():raise FileNotFoundError('Use --fetch or --legacy-root official checkout')
            status=acquire(target,raw+urllib.parse.quote(entry['path']),entry['official_bytes'],source)
            records.append(dict(kind='SOURCE',path=entry['path'],status=status))
        except Exception as exc:errors.append(dict(path=entry['path'],error=str(exc)))
    for entry in read(root/'manifests/OBS_MODELS.json'):
        try:
            target=root/entry['path'];source=None
            if model_root:
                candidates=[Path(model_root)/entry['import_relative'],Path(model_root)/entry['author_relative']]
                source=next((p for p in candidates if p.is_file()),candidates[0])
            if not source and not fetch and not target.exists():raise FileNotFoundError('Use --fetch or --model-root original weights')
            status=acquire(target,raw+urllib.parse.quote(entry['author_relative']),entry['bytes'],source)
            records.append(dict(kind='MODEL',source_id=entry['source_id'],path=entry['path'],status=status))
        except Exception as exc:errors.append(dict(path=entry['path'],error=str(exc)))
    if not any(r.get('path') in {e['path'] for e in recipe['files']} for r in errors):
        try:reconstruct(root)
        except Exception as exc:errors.append(dict(path='RECONSTRUCTION',error=repr(exc)))
    receipt=dict(status='RESOURCE_INCOMPLETE' if errors else 'ACQUIRED_NOT_NATIVE_TESTED',records=records,errors=errors,native_started=False)
    p=root/'resources/obs_rial/IMPORT_REPORT.json';p.write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    return receipt


def status(root=ROOT):
    root=Path(root);models=read(root/'manifests/OBS_MODELS.json')
    missing=[m['path'] for m in models if not (root/m['path']).is_file() or (root/m['path']).stat().st_size!=m['bytes']]
    recipe=read(root/'resources/obs_rial/SOURCE_RECONSTRUCTION.json')
    missing.extend('resources/obs_rial/runtime/'+e['path'] for e in recipe['files'] if not (root/'resources/obs_rial/runtime'/e['path']).is_file())
    return dict(status='RESOURCE_INCOMPLETE' if missing else 'RESOURCES_PRESENT_NOT_GPU_VERIFIED',missing=missing,models=30)


def check(root=ROOT):
    return status(root)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fetch',action='store_true');p.add_argument('--model-root',type=Path);p.add_argument('--legacy-root',type=Path);p.add_argument('--status',action='store_true')
    a=p.parse_args();print(json.dumps(status() if a.status else import_resources(model_root=a.model_root,legacy_root=a.legacy_root,fetch=a.fetch),indent=2))
