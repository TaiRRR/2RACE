import os
import sys
from collections import Counter
from .common import ROOT, RELEASE_ID, atomic_json, read_json, read_jsonl, write_jsonl, now

def charge_technical(task,directory):
    path=ROOT/'runs/TECHNICAL_BUDGET.json'
    budget=read_json(path) if path.exists() else dict(cap=64,starts=[],inherited_server_attempts=0)
    identity=str(directory.relative_to(ROOT))
    if any(x['attempt']==identity for x in budget['starts']):return
    if len(budget['starts'])+budget['inherited_server_attempts']>=64:raise RuntimeError('TECHNICAL_LIMIT_64_EXHAUSTED: failed attempts consume budget')
    budget['starts'].append(dict(task_id=task['task_id'],attempt=identity,started_utc=now(),group=task.get('technical_group')))
    atomic_json(path,budget)

def smoke(args):
    from .cli import native_authorization,assert_single_worker
    from .resources import check
    from .coordinator import run
    native_authorization(args)
    from .launch_guard import LaunchGuard
    with LaunchGuard():
        return _smoke_locked(args,assert_single_worker,check,run)

def _smoke_locked(args,assert_single_worker,check,run):
    assert_single_worker()
    ready=check();all_tasks=list(read_jsonl(ROOT/'manifests/SERVER_TECHNICAL_PLAN.jsonl'))
    tasks=[t for t in all_tasks if t['technical_group']!='post_training'];allowed=[]
    for t in all_tasks:
        if t['technical_group']=='post_training':continue
        group='obs_rial' if t['suite']=='obs_rial' else t['environment']
        if not ready[group]['ready']:continue
        if args.suite=='obs_rial_r04_r31' and t['suite']!='obs_rial':continue
        if args.suite=='tmc_known' and t['suite']!='tmc':continue
        allowed.append(group)
    if not allowed:raise RuntimeError('RESOURCE_INCOMPLETE: no technical suite is ready')
    root=ROOT/'runs/SERVER_TECHNICAL'
    if root.exists():
        if not args.resume:raise RuntimeError('Technical campaign exists; --resume preserves budget and completed identities')
        existing=list(read_jsonl(root/'tasks.jsonl'))
        if existing!=tasks:raise RuntimeError('Technical frozen identities changed; preserve original campaign')
    else:
        root.mkdir(parents=True);write_jsonl(root/'tasks.jsonl',tasks)
    atomic_json(root/'run.json',dict(release_id=RELEASE_ID,authorization='--confirm-server-run',technical_campaign=True,
        suite_selection=args.suite,allowed_resource_groups=sorted(set(allowed))))
    atomic_json(ROOT/'runs/ACTIVE.json',dict(run_id=root.name))
    stop=root/'STOP_REQUEST.json'
    if args.resume and stop.exists():os.replace(stop,root/('resumed_stop_'+now().replace(':','-')+'.json'))
    run(root)
    commits={p.stem for p in (root/'commits').glob('*.json')}
    groups={}
    for group in ('obs_pretrain','inherited_closeout','compact_shape'):
        required=[t['task_id'] for t in all_tasks if t['technical_group']==group]
        groups[group]=all(t in commits for t in required)
        if group!='obs_pretrain':
            for env in ('edge','leo'):
                required_env=[t['task_id'] for t in all_tasks if t['technical_group']==group and t['environment']==env]
                groups[group+'/'+env]=all(t in commits for t in required_env)
    atomic_json(ROOT/'runs/SERVER_SMOKE.json',dict(release_id=RELEASE_ID,platform=sys.platform,groups=groups,
        committed_technical=len(commits),result_root=str(root.relative_to(ROOT)),timestamp=now()))
    print(groups)
