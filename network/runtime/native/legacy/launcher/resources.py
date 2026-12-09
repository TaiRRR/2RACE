import json
import os
import shutil
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from .common import ROOT, atomic_json, read_json, inside, now
from .leo_resource_validation import resource_file_valid, resource_file_status, fix3_present, TARGET

def entries(root=ROOT):
    return read_json(root/'RESOURCE_MANIFEST.json')['files']

def check(root=ROOT):
    groups={k:[] for k in ('obs_rial','edge','leo')}
    for item in entries(root):
        path=inside(root,item['destination'])
        valid=resource_file_valid(root,item)
        if not valid:
            for group in item['required_by']:groups[group].append(item['destination'])
    jar=root/'runtime/edge_fix/PILOT_FIX_20261016_R1/tmc-peersim.jar'

    build=root/'provenance/EDGE_RELEASE_BUILD.json'
    if build.exists():jar=inside(root,read_json(build)['jar'])
    if not jar.is_file():groups['edge'].append(str(jar.relative_to(root)))
    build_receipt=root/'runtime/edge_fix/PILOT_FIX_20261016_R1/build_receipt.json'
    if not build_receipt.is_file():groups['edge'].append(str(build_receipt.relative_to(root)))
    else:
        record=read_json(build_receipt)
        if record.get('status')!='COMPILED' or not record.get('response_snapshot_before_unpause'):
            groups['edge'].append('JAVA_SNAPSHOT_BUILD_NOT_VERIFIED')
    obs_manifest=root/'manifests/OBS_MODELS.json'
    if obs_manifest.exists():
        models=read_json(obs_manifest)
        if isinstance(models,dict):models=models.get('models',[])
        for model in models:
            dest=model.get('path') or model.get('runtime_path') or model.get('destination') or model.get('resource_path')
            if dest and not inside(root,dest).is_file():groups['obs_rial'].append(dest)
    from suites.obs_rial.resources import status as obs_status
    groups['obs_rial'].extend(obs_status(root)['missing'])
    for group,interpreters in {'obs_rial':['obs'],'edge':['edge'],'leo':['edge','leo']}.items():
        for interpreter in interpreters:
            if not (root/'.venvs'/interpreter/'bin/python').is_file():groups[group].append('.venvs/'+interpreter+'/bin/python')
    for env in ('edge','leo'):
        for name in ('paad_policy.pt','paad_training_receipt.json'):
            if not (root/'resources/test_only'/env/name).is_file():groups[env].append('resources/test_only/'+env+'/'+name)
    leo=root/'resources/test_only/leo/checkpoint'
    if not (leo/'portable_reconstruction_check.json').is_file() or len(list(leo.glob('*.h5')))!=280:
        groups['leo'].append('TEST_ONLY_LEO_RECONSTRUCTION_280_H5_AND_RECEIPT')
    elif read_json(leo/'portable_reconstruction_check.json').get('status')!='PASS':groups['leo'].append('TEST_ONLY_LEO_RECONSTRUCTION_NOT_PASS')
    return {k:dict(ready=not v,missing=v) for k,v in groups.items()}

def fetch(root=ROOT,model_root=None,legacy_results=None,legacy_root=None):

    receipt=dict(created_utc=now(),files=[],errors=[],native_episodes=0)
    for item in entries(root):
        destination=inside(root,item['destination']);destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.exists():
            validation=resource_file_status(root,item)
            if validation['valid']:
                receipt['files'].append(dict(path=item['destination'],status='REUSED'));continue
            if destination.stat().st_size!=item['bytes'] and item['destination']!=TARGET:
                receipt['errors'].append(dict(path=item['destination'],
                    error='EXISTING_SIZE_MISMATCH_PRESERVED'));continue
            error=('EXISTING_SIZE_MISMATCH_PRESERVED' if destination.stat().st_size!=item['bytes']
                   else 'EXISTING_INVALID_RESOURCE_PRESERVED')
            receipt['errors'].append(dict(path=item['destination'],error=error,
                validation_reason=validation['reason']));continue
        if item['destination']==TARGET and fix3_present(root):
            receipt['errors'].append(dict(path=item['destination'],
                error='ACTIVE_FIX3_RESOURCE_MISSING_PRESERVED'));continue
        temp=destination.with_name(destination.name+'.partial')
        try:
            with urllib.request.urlopen(urllib.request.Request(item['url'],headers={'User-Agent':'TMC-RTX 3090 server-release-R2'}),timeout=180) as response, temp.open('wb') as output:
                shutil.copyfileobj(response,output)
            if temp.stat().st_size!=item['bytes']:raise ValueError('Locked byte count mismatch, partial retained')
            with temp.open('rb') as f:
                if f.read(128).startswith(b'version https://git-lfs.github.com/spec'):raise ValueError('Git LFS pointer is not a resource')
            os.replace(temp,destination);receipt['files'].append(dict(path=item['destination'],status='FETCHED'))
        except Exception as exc:receipt['errors'].append(dict(path=item['destination'],error=type(exc).__name__+': '+str(exc)))

    from suites.obs_rial import resources as obs_resources
    if hasattr(obs_resources,'import_resources'):
        receipt['obs_rial']=obs_resources.import_resources(root=root,model_root=model_root,fetch=True)
    if legacy_results or legacy_root:
        from suites.obs_rial import legacy
        receipt['legacy']=legacy.import_history(legacy_results=legacy_results,legacy_root=legacy_root)
    if receipt.get('obs_rial',{}).get('errors'):receipt['errors'].extend(receipt['obs_rial']['errors'])
    atomic_json(root/'provenance/RESOURCE_ACQUISITION.json',receipt)
    return receipt

def build_manifest(root=ROOT):
    locks=read_json(root/'provenance/UPSTREAM_LOCK.json')['repos'];files=[];repos=[]
    for name,repo in locks.items():
        repository=repo['url'].removeprefix('https://github.com/').removesuffix('.git')
        repos.append(dict(name=name,url=repo['url'],commit=repo['commit'],license_status='SEE_LOCK_AND_AUTHOR_LICENSE; NO_LICENSED_ASSET_SUBSTITUTION'))
        for relative,size in repo.get('file_sizes',{}).items():
            p=Path(relative);lower=relative.lower()
            if name=='peersim_environment':
                selected=relative.startswith('src/main/java/') or relative.endswith(('Environment/peersim-srv-0.0.1-SNAPSHOT.jar','config-basic-BASE.txt'))
                groups=['edge']
            elif name=='satellite_routing':selected=True;groups=['leo']
            elif name=='peersim_agents':selected=p.suffix in ('.py','.json');groups=['edge']
            elif name=='paad':selected=p.suffix=='.py' or p.name.lower().startswith(('license','readme'));groups=['edge','leo']
            else:selected=p.suffix in ('.py','.json') or p.name.lower() in ('requirements.txt','license','readme.md');groups=['obs_rial']
            if not selected:continue
            files.append(dict(repository=name,commit=repo['commit'],path=relative,bytes=size,
                destination=repo['relative_path']+'/'+relative,required_by=groups,
                url='https://raw.githubusercontent.com/'+repository+'/'+repo['commit']+'/'+urllib.parse.quote(relative)))
    manifest=dict(schema='PINNED_RESOURCE_MANIFEST_V1',repositories=repos,files=files,
        actual_packaged_upstream_assets=False,acquisition='02_IMPORT_RESOURCES.sh pinned official paths; no server access during build',
        original_models_manifest='manifests/OBS_MODELS.json',status='RESOURCE_INCOMPLETE_UNTIL_IMPORT',
        pilot_test_only='Never promoted to formal victim',formal_training='Fixed 1390-episode plan, NOT_RUN')
    atomic_json(root/'RESOURCE_MANIFEST.json',manifest)
    return manifest
