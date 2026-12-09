import argparse,ast,hashlib,os,re,shutil,sys
from pathlib import Path
from collections import Counter
import context as C
import first_response_retreat_candidate as S
from dispatch_guard import install_checked
ROOT=C.ROOT/'candidates'/S.PROPOSAL
DIAG=C.ROOT/'diagnostics/FIRST_RESPONSE_RETREAT_PROGRAM'
NEW=('first_response_retreat_candidate.py', 'first_response_retreat_program.py', 'first_response_retreat_regions.py', 'first_response_retreat_core.py', 'first_response_retreat_formal_core.py', 'first_response_retreat_diagnostic.py', 'first_response_retreat_formal_diagnostic.py', 'first_response_retreat_readback_core.py', 'first_response_retreat_readback.py', 'first_response_retreat_main.py', 'test_first_response_retreat_regions.py', 'test_first_response_retreat_dispatch.py', 'test_first_response_retreat_reader.py', 'test_first_response_retreat_candidate.py', 'test_first_response_retreat_readback.py', 'prepare_first_response_retreat_checks.py', 'check_first_response_retreat.py', 'build_first_response_retreat_formal.py', 'build_first_response_retreat_entry.py', 'incremental_history_fee_summary.py', 'test_incremental_history_fee_summary.py')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def immutable(p,obj):
    if p.exists():raise ValueError('PRESERVE_EXISTING_ARTIFACT:'+str(p))
    C.atomic(p,obj)
def preflight():
    f=C.read(ROOT/'FREEZE.json');r=C.read(ROOT/'SOURCE_RECEIPT.json')
    if f['candidate']!=S.PROPOSAL or f['parent']!=S.PARENT or f['MAIN']!=594 or f['main_pruning']:raise ValueError('FROZEN_IDENTITY')
    for n,h in f['source_sha256'].items():
        if sha(C.ROOT/n)!=h or sha(ROOT/'code'/n)!=h:raise ValueError('FROZEN_SOURCE_DRIFT:'+n)
    for e in r['external_sources']:
        if sha(e['path'])!=e['sha256'] or sha(ROOT/e['archive'])!=e['sha256']:raise ValueError('NATIVE_SOURCE_DRIFT')
    for e in r['kernel']:
        if sha(e['path'])!=e['sha256']:raise ValueError('NATIVE_KERNEL_DRIFT')
    for p,h in f['protocol_sha256'].items():
        if sha(p)!=h:raise ValueError('PROTOCOL_DRIFT')
    if sha(ROOT/'evidence/FEE_BASELINE.json')!=f['fee_baseline_sha256']:raise ValueError('FEE_BASELINE_DRIFT')
    tasks=C.tasks(S.PROPOSAL)
    if C.inherited.read_manifest(ROOT/'MAIN_TASKS.jsonl')!=tasks:raise ValueError('ORIGINAL594_MANIFEST')
    return tasks
def freeze():
    with C.lock(C.ROOT/'WORKER.lock'):
        state=C.read(C.ROOT/'STATE.json')
        if state.get('experimental_worker_running') or (C.ROOT/'STOP.json').exists():raise ValueError('IDLE_REQUIRED')
        if ROOT.exists():raise ValueError('EXISTING_CANDIDATE_PRESERVED')
        numbers=[int(re.match(r'R(\d+)',p.name)[1]) for p in (C.ROOT/'candidates').iterdir() if p.is_dir() and re.match(r'R\d+',p.name)]
        if max(numbers)!=82:raise ValueError('ACTUAL_NUMBER_CHANGED_DO_NOT_CLAIM83')
        if state.get('valid_new_mechanisms_since_concentrated_review')!=0 or state.get('concentrated_review_due'):raise ValueError('REVIEW_COUNTER')
        receipts=[C.read(DIAG/n) for n in ('TECHNICAL_RECEIPT.json','READER_TEST.json','REGISTERED_SCOPE/SCOPE_TEST.json','FINAL_READBACK_ADAPTER_TEST.json')]
        if any(r['status']!='PASS' for r in receipts):raise ValueError('TECHNICAL_PASS_REQUIRED')
        if receipts[0]['primary_PGD']!=40 or receipts[0]['environment_calls']:raise ValueError('FIXED2_SCOPE')
        for r in receipts:
            for n,h in r.get('sources',{}).items():
                if sha(C.ROOT/n)!=h:raise ValueError('SOURCE_BOUND_CHECK:'+n)
        if receipts[3]['core_sha256']!=sha(C.ROOT/'first_response_retreat_readback_core.py'):raise ValueError('CURRENT_READER_BINDING')
        scope=receipts[2]
        required={system+'_'+branch+'_SCOPE_FIRST_BUDGET_DELIVERY' for system in ('OBS','RIAL') for branch in ('PPO','PPD','cold','closed')}
        if not required.issubset(set(scope['checks'])):raise ValueError('WHOLE_R66_INHERITANCE')
        closed=C.read(C.ROOT/'analysis/R82_PUBLIC_NAVIGATION_RETREAT_REGION/COMPLETION_CLOSEOUT.json')
        if state['candidate']!='R82_PUBLIC_NAVIGATION_RETREAT_REGION' or closed['valid_commits']!=594 or closed['goal_reached']:raise ValueError('ACTUAL_CLOSED_PREDECESSOR')
        expected=(C.ROOT/'first_response_retreat_program.py').read_text('utf-8').replace("PROPOSAL='UNREGISTERED_FIRST_RESPONSE_RETREAT_PROGRAM'",f"PROPOSAL='{S.PROPOSAL}'").replace('import first_response_retreat_core as core','import first_response_retreat_formal_core as core')
        core_expected=(C.ROOT/'first_response_retreat_core.py').read_text('utf-8').replace("    public.meter.add('geometric_initializations')\n",'')
        if core_expected!=(C.ROOT/'first_response_retreat_formal_core.py').read_text('utf-8'):raise ValueError('COUNTER_CORRECTION_ONLY_NO_KERNEL_CHANGE')
        if expected!=(C.ROOT/'first_response_retreat_candidate.py').read_text('utf-8'):raise ValueError('ONLY_FORMAL_IDENTITY_CHANGE')
        if C.read(DIAG/'PROMOTION_DECISION.json')['status']!='PROMOTE_FIRST_RESPONSE_PROGRAM_FOR_ORIGINAL594':raise ValueError('ROOT_DECISION')
        fee=C.read(C.ROOT/'diagnostics/INCREMENTAL_HISTORY_FEE_SUMMARY/SYNTHETIC_TEST.json')
        if fee['status']!='PASS_SYNTHETIC_LEDGER_ONLY' or any(sha(C.ROOT/n)!=h for n,h in fee['sources'].items()):raise ValueError('FEE_ADAPTER_IDENTITY')
        fee_source=C.ROOT/'diagnostics/INCREMENTAL_HISTORY_FEE_SUMMARY/R82_CLOSED_BASELINE.json'
        fee_base=C.read(fee_source)
        if fee_base['predecessor']!='R82_PUBLIC_NAVIGATION_RETREAT_REGION' or not fee_base['historical_attempts_immutable']:raise ValueError('CLOSED_FEE_BASELINE')
        reuse=C.read(DIAG/'FORMAL_SOURCE_EQUIVALENCE.json')
        if reuse['status']!='ONLY_IDENTITY_IMPORT_AND_DUPLICATE_COUNTER_CORRECTION':raise ValueError('HONEST_DISTINCT_PAID_CASES')
        base=C.ROOT/'candidates'/S.PARENT;bf=C.read(base/'FREEZE.json');br=C.read(base/'SOURCE_RECEIPT.json')
        if len(C.results(C.tasks(S.PARENT)))!=594:raise ValueError('COMPLETE_PARENT_REQUIRED')
        inherited=bf['source_sha256'];files=set(inherited)|set(NEW);pending=list(files);seen=set()
        while pending:
            name=pending.pop()
            if name in seen:continue
            seen.add(name);tree=ast.parse((C.ROOT/name).read_text('utf-8-sig'))
            for node in ast.walk(tree):
                modules=([a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.level==0 and node.module else [])
                for module in modules:
                    dep=module.replace('.','/')+'.py'
                    if (C.ROOT/dep).is_file() and dep not in seen:pending.append(dep);files.add(dep)
        for n in inherited:
            if sha(C.ROOT/n)!=inherited[n] or sha(base/'code'/n)!=inherited[n]:raise ValueError('IMMUTABLE_R66_PARENT:'+n)
        ts=C.tasks(S.PROPOSAL);pt=C.tasks(S.PARENT)
        strip=lambda tasks:[{k:v for k,v in t.items() if k not in ('algorithm_id','algorithm_version','task_id')} for t in tasks]
        if len(ts)!=594 or strip(ts)!=strip(pt) or Counter(t['system'] for t in ts)!=Counter(OBS=270,RIAL=324) or sum(t['episode_index']<2 for t in ts)!=180:raise ValueError('SAME_ORIGINAL594')
        for p,h in bf['protocol_sha256'].items():
            if sha(p)!=h:raise ValueError('PARENT_PROTOCOL_CHANGE')
        hashes={}
        for n in sorted(files):
            target=ROOT/'code'/n;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(C.ROOT/n,target);hashes[n]=sha(target)
        for e in br['external_sources']:
            if sha(e['path'])!=e['sha256'] or sha(base/e['archive'])!=e['sha256']:raise ValueError('NATIVE_SOURCE_DRIFT')
            target=ROOT/e['archive'];target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(base/e['archive'],target)
        C.inherited.write_manifest(ROOT/'MAIN_TASKS.jsonl',ts)
        card=C.read(DIAG/'HYPOTHESIS_CARD.json');immutable(ROOT/'HYPOTHESIS_CARD.json',dict(card,candidate=S.PROPOSAL,registered=True));immutable(ROOT/'PARAMETERS.json',card['parameters'])
        for p in DIAG.rglob('*'):
            if p.is_file() and p.suffix in ('.json','.md','.diff','.py'):
                target=ROOT/'evidence'/p.relative_to(DIAG);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
        immutable(ROOT/'SOURCE_RECEIPT.json',dict(parent=S.PARENT,parent_freeze_sha256=sha(base/'FREEZE.json'),external_sources=br['external_sources'],kernel=br['kernel'],whole_behavior_parent_closure=True,engineering_reference='R62 pure public support; original first10 and conditional native group ALT10, whole R66 parent; no learned weights',technical=str(DIAG),priority=str(C.ROOT/'CONTINUOUS_RESEARCH_R66_PRIORITY.md')))
        fee_target=ROOT/'evidence/FEE_BASELINE.json';shutil.copy2(fee_source,fee_target)
        immutable(ROOT/'FREEZE.json',dict(fee_baseline_sha256=sha(fee_target),candidate=S.PROPOSAL,parent=S.PARENT,MAIN=594,SCREEN_in_MAIN=180,source_sha256=hashes,protocol_sha256=bf['protocol_sha256'],main_pruning=False,evaluator_only=True,valid_new_mechanisms_before=0,utc=C.utc()))
        C.update(candidate=S.PROPOSAL,parent=S.PARENT,completed=0,planned=594,current=None,candidate_status='FROZEN_MAIN',research_stage='EVALUATING',goal_reached=False,session_status='ACTIVE',error=None,next_action='COMPLETE_R83_ORIGINAL594_THEN_FULL_READBACK_AND_NEXT_RESEARCH_ACTION',active_engineering_task=S.PROPOSAL,active_diagnostic=None,pending_mechanism=dict(name='FIRST_RESPONSE_RETREAT_PROGRAM',registered=True,frozen=True))
        for n in ('CURRENT_FOCUS.md','CURRENT_CONTEXT.md','RESUME_CURRENT.md'):
            C.atomic_bytes(ROOT/'evidence/BEFORE_CONTEXT'/n,(C.ROOT/n).read_bytes())
            C.atomic_bytes(C.ROOT/n,('当前R83_FIRST_RESPONSE_RETREAT_PROGRAM已冻结，完整直接父R66，原594/含180，唯一worker。先完成有效MAIN及读回；未达同版双12则反思并实际继续，每4个有效完整候选集中复盘。原R82完整13/7只读。连续任务见CONTINUOUS_RESEARCH_R66_PRIORITY.md，精确进度见STATE。无TMC操作、无维护确认门。\n').encode('utf-8'))
        print('FROZEN',S.PROPOSAL,'ORIGINAL594',len(files),'SOURCES',flush=True)
def main():
    import runner
    from incremental_history_fee_summary import install_for_future_finite_run
    ts=preflight()
    with C.lock(C.ROOT/'WORKER.lock'):
        state=C.read(C.ROOT/'STATE.json')
        if state.get('experimental_worker_running') or state.get('candidate')!=S.PROPOSAL or (C.ROOT/'STOP.json').exists():raise ValueError('ONE_WORKER_NO_STOP')
        if len(C.results(ts))==594:raise ValueError('COMPLETE_USE_READBACK_ONLY')
        folder=ROOT/'executions';folder.mkdir(exist_ok=True)
        if list(folder.glob('execution_*.json')):raise ValueError('EXISTING_EXECUTION_REQUIRES_IDENTITY_BOUND_RECOVERY_NOT_NEW_RUN')
        p=folder/'execution_000.json';loads=C.ROOT/'MODEL_LOAD_COSTS.jsonl';before=loads.read_bytes()
        rec=dict(status='STARTED',candidate=S.PROPOSAL,pid=os.getpid(),interpreter=sys.executable,started_utc=C.utc(),model_load_before=len(before.splitlines()),model_load_prefix_sha256=hashlib.sha256(before).hexdigest(),finite_original594=True)
        C.atomic(p,rec);C.update(experimental_worker_running=True)
    runner.install=install_checked(S.install,'first_response_retreat_candidate','install.<locals>.execute',C.ROOT/'first_response_retreat_candidate.py')
    try:
        install_for_future_finite_run(runner,ts,ROOT/'evidence/FEE_BASELINE.json');runner.work(ts,S.PROPOSAL,'MAIN')
        C.atomic(p,dict(rec,status='MAIN_RETURNED',model_load_after=len(loads.read_bytes().splitlines()),returned_utc=C.utc()))
        if len(C.results(ts))==594:
            C.update(goal_reached=False,research_stage='SAVED_DATA_READBACK',next_action='AUDIT_R83_COMPLETE_RESULTS_NO_REPLAY')
            from first_response_retreat_readback import main as readback
            readback()
        C.atomic(p,dict(C.read(p),status='COMPLETE' if len(C.results(ts))==594 else 'RETURNED_INCOMPLETE',finished_utc=C.utc()))
    except BaseException as e:
        complete=len(C.results(ts))==594
        C.atomic(p,dict(rec,status='FAILED',error=repr(e),model_load_after=len(loads.read_bytes().splitlines()),complete594=complete,finished_utc=C.utc()))
        C.update(goal_reached=False,error=repr(e),research_stage='REPAIRING',next_action='REPAIR_SAVED_REPORT_ONLY' if complete else 'REPAIR_ACTUAL_ERROR_SAME_EXECUTION_MISSING_ONLY');raise
    finally:C.update(experimental_worker_running=False)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=('freeze','main','readback'));args=a.parse_args()
    if args.action=='readback':
        from first_response_retreat_readback import main as readback
        readback()
    else:globals()[args.action]()
