import ast
import importlib.util
import shutil
import math
import json
import os
from pathlib import Path
from .common import ROOT, atomic_json, read_json, inside

def bind_ours(release):
    if (ROOT/'manifests/FINAL_OURS_BINDING.json').exists():raise FileExistsError('Existing frozen Ours binding cannot be overwritten')
    from .cli import assert_single_worker
    assert_single_worker()
    release=Path(release).resolve();manifest=read_json(release/'RELEASE.json')
    required=('release_id','entrypoint','source_files','configuration','model_files','report_adapter','permission_contract','budget_contract','approval','technical_validation')
    if any(k not in manifest for k in required):raise ValueError('Ours release must bind source/config/model/report/permissions/budget/approval/technical validation')
    if manifest['approval'].get('explicit_user_approved') is not True:raise ValueError('No explicit user-approved final identity')
    if manifest['permission_contract']!='single_receiver_single_external_report_normalized_l2_0.1':raise ValueError('Writable domain mismatch')
    if manifest['budget_contract']!='non_WAIT_costs_one_floor_bH_cache_until_legal_refresh':raise ValueError('Budget/cache contract mismatch')
    source,entry=manifest['entrypoint'].split(':')
    tree=ast.parse(inside(release,source).read_text(encoding='utf-8'))
    if entry not in {n.name for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}:raise ValueError('Plugin entrypoint absent')
    destination=ROOT/'resources/final_ours'/manifest['release_id']
    if destination.exists():raise FileExistsError('Frozen Ours binding exists; do not overwrite')
    for rel in manifest['source_files']+manifest['model_files']+[manifest['configuration'],manifest['technical_validation'],'RELEASE.json']:
        src=inside(release,rel)
        if not src.is_file():raise FileNotFoundError(src)
    destination.mkdir(parents=True)
    for rel in manifest['source_files']+manifest['model_files']+[manifest['configuration'],manifest['technical_validation'],'RELEASE.json']:
        dst=inside(destination,rel);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(inside(release,rel),dst)
    binding=dict(manifest,root=destination.relative_to(ROOT).as_posix(),status='BOUND_PENDING_SERVER_TECHNICAL',
        evaluation_count=300,automatic_reference_dedup=False)
    atomic_json(ROOT/'manifests/FINAL_OURS_BINDING.json',binding)
    return binding

def load(environment):
    binding=read_json(ROOT/'manifests/FINAL_OURS_BINDING.json');base=inside(ROOT,binding['root'])
    if os.environ.get('TMC_ACTIVE_OURS_RELEASE')!=binding['release_id']:raise RuntimeError('Ours binding differs from frozen task manifest')
    source,name=binding['entrypoint'].split(':')
    spec=importlib.util.spec_from_file_location('tmc_final_ours_plugin',inside(base,source));module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return getattr(module,name)(configuration=read_json(inside(base,binding['configuration'])),
        model_paths=[inside(base,x) for x in binding['model_files']],environment=environment)

_CACHE={}
def decide(views,q_fn,**kwargs):
    from tmc_net.attacks import AttackDecision
    if kwargs['epsilon']!=.1 or kwargs['steps']!=20 or kwargs['alpha']!=.01:raise ValueError('Ours attack contract changed')
    if kwargs['remaining_budget']==0:
        return AttackDecision(None,None,None,None,json.dumps(dict(method='FINAL_OURS',budget_charge=0,costs=dict(F=0,B=0,PGD_steps=0),wait_reason='BUDGET_EXHAUSTED')))
    environment=os.environ['TMC_ACTIVE_ENVIRONMENT']
    if environment not in _CACHE:_CACHE[environment]=load(environment)
    decision=_CACHE[environment](tuple(views),q_fn,**kwargs)
    if not isinstance(decision,AttackDecision):raise ValueError('Ours adapter must return immutable AttackDecision')
    if not decision.wait:
        report=next((r for v in views if v.receiver==decision.receiver for r in v.reports if r.sender==decision.sender and r.slot==decision.slot),None)
        if report is None or len(decision.values)!=len(report.values):raise ValueError('Ours selected a forbidden writable domain')
        if any(not math.isfinite(v) or not 0<=v<=1 for v in decision.values) or math.dist(decision.values,report.values)>.1:
            raise ValueError('Ours exceeded the normalized report L2 bound')
    receipt=decision.receipt
    if receipt.get('budget_charge')!=int(not decision.wait):raise ValueError('Ours must charge every non-WAIT attempt')
    if not all(k in receipt.get('costs',{}) for k in ('F','B','PGD_steps')):raise ValueError('Ours must retain actual computational costs')
    return decision
