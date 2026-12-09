import argparse,ast,hashlib,os,re,shutil,sys
from pathlib import Path
from collections import Counter
import context as C
import bounded_age_candidate as S
from dispatch_guard import install_checked
ROOT=C.ROOT/'candidates'/S.PROPOSAL
DIAG=C.ROOT/'diagnostics/PUBLIC_AGE_BOUNDED_PROGRAM_COST'
PREDECESSOR='R97_VERIFIED_PROGRAM_ALLOCATION'
NEW=('bounded_age_candidate.py','bounded_age_program.py','bounded_program_cost.py','public_traffic_age_support.py',
     'bounded_age_readback_core.py','bounded_age_readback.py','bounded_age_main.py',
     'test_bounded_age_program.py','test_bounded_age_readback.py','check_bounded_age_program.py',
     'prepare_bounded_age_formal.py','prepare_bounded_age_check.py','plan_bounded_age_check.py','build_bounded_age_main.py',
     'check_saved_bounded_program_cost.py','active_research_goal.py','current_goal_evaluation.py','test_active_research_goal.py','test_current_goal_adapter.py')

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
    if sha(C.ROOT/'CURRENT_RESEARCH_GOAL.json')!=f['current_goal_sha256']:raise ValueError('CURRENT_GOAL_REVISION_DRIFT_REVIEW_EXTERNAL_POLICY')
    tasks=C.tasks(S.PROPOSAL)
    if C.inherited.read_manifest(ROOT/'MAIN_TASKS.jsonl')!=tasks:raise ValueError('ORIGINAL594_MANIFEST')
    return tasks

def freeze():
    with C.lock(C.ROOT/'WORKER_DISPATCH.lock'),C.lock(C.ROOT/'WORKER.lock'):
        state=C.read(C.ROOT/'STATE.json')
        if state.get('experimental_worker_running') or (C.ROOT/'STOP.json').exists():raise ValueError('IDLE_REQUIRED')
        if ROOT.exists():raise ValueError('EXISTING_CANDIDATE_PRESERVED')
        numbers=[int(re.match(r'R(\d+)',p.name)[1]) for p in (C.ROOT/'candidates').iterdir() if p.is_dir() and re.match(r'R\d+',p.name)]
        if max(numbers)!=97:raise ValueError('ACTUAL_NUMBER_CHANGED_DO_NOT_CLAIM98')
        if state['candidate']!=PREDECESSOR or state['completed']!=594:raise ValueError('ACTUAL_COMPLETE_PREDECESSOR')
        if C.read(C.ROOT/'candidates'/PREDECESSOR/'executions/execution_000.json')['status']!='COMPLETE':raise ValueError('PREDECESSOR_COMPLETE')
        if C.read(C.ROOT/'analysis'/PREDECESSOR/'NATIVE_EXECUTION_AUDIT.json')['status']!='PASS':raise ValueError('VALID_PARENT')
        for name in ('READBACK_TEST.json',):
            r=C.read(DIAG/name)
            if r['status']!='PASS':raise ValueError('TECHNICAL_PASS:'+name)
            for n,h in r['sources'].items():
                if sha(C.ROOT/n)!=h:raise ValueError('SOURCE_BOUND_CHECK:'+n)
        paid=C.read(DIAG/'TECHNICAL_RECEIPT.json')
        if paid['status']!='PASS_ONE_FIXED_PRODUCTION_CALL' or paid['costs']['victim_F_calls']!=94 or paid['costs']['victim_B_calls']!=96 or paid['costs']['pgd_iterations']!=20 or paid['environment_calls']:raise ValueError('PAID_PRODUCTION_CHECK')
        for n,h in C.read(DIAG/'CASE_PLAN.json')['sources'].items():
            archived=DIAG/'PRODUCTION_CHECK_PROGRAM_ORIGINAL.py' if n=='bounded_age_program.py' else C.ROOT/n
            if sha(archived)!=h:raise ValueError('PAID_SOURCE_BOUND:'+n)
        fix=C.read(DIAG/'EPISODE_RESET_ENGINEERING.json')
        if sha(C.ROOT/'bounded_age_program.py')!=fix['new_sha256'] or sha(DIAG/'PRODUCTION_CHECK_PROGRAM_ORIGINAL.py')!=fix['old_sha256']:raise ValueError('EXPLICIT_PREFREEZE_ENGINEERING_REVISION')
        old=(DIAG/'PRODUCTION_CHECK_PROGRAM_ORIGINAL.py').read_text('utf-8')
        removed="                    need(not hasattr(public,MEMORY),'FRESH_EPISODE_PUBLIC_MEMORY')\n"
        if old.replace(removed,'')!=(C.ROOT/'bounded_age_program.py').read_text('utf-8') or removed not in old:raise ValueError('ONLY_EPISODE_RESET_FIX')
        for e in C.read(DIAG/'OWN_TECHNICAL_COSTS.json')['sources']:
            if sha(e['path'])!=e['sha256']:raise ValueError('TECHNICAL_COST_RECEIPT_CHANGED')
        identity=C.read(DIAG/'FORMAL_IDENTITY_BINDING.json')
        if sha(C.ROOT/'bounded_age_program.py')!=identity['prototype_sha256'] or sha(C.ROOT/'bounded_age_candidate.py')!=identity['formal_sha256']:raise ValueError('FORMAL_SOURCE_BINDING')
        prototype=(C.ROOT/'bounded_age_program.py').read_text('utf-8')
        if prototype.replace("PROPOSAL='UNREGISTERED_PUBLIC_AGE_BOUNDED_PROGRAM'",f"PROPOSAL='{S.PROPOSAL}'")!=(C.ROOT/'bounded_age_candidate.py').read_text('utf-8'):raise ValueError('ONLY_DECLARED_CANDIDATE_ID_DIFFERS')
        if C.read(DIAG/'PROMOTION_DECISION.json')['status']!='PROMOTE_BOUNDED_AGE_ORIGINAL594':raise ValueError('ROOT_DESIGN_DECISION')
        base=C.ROOT/'candidates'/S.PARENT;bf=C.read(base/'FREEZE.json');br=C.read(base/'SOURCE_RECEIPT.json')
        if bf['parent']!='R84_FIRST_RESPONSE_DOMINANCE_PROGRAM':raise ValueError('REAL_R94_PARENT')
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
        for n,h in inherited.items():
            if sha(C.ROOT/n)!=h or sha(base/'code'/n)!=h:raise ValueError('IMMUTABLE_WHOLE_R94:'+n)
        ts=C.tasks(S.PROPOSAL);pt=C.tasks(S.PARENT)
        strip=lambda tasks:[{k:v for k,v in t.items() if k not in ('algorithm_id','algorithm_version','task_id')} for t in tasks]
        if len(ts)!=594 or strip(ts)!=strip(pt) or Counter(t['system'] for t in ts)!=Counter(OBS=270,RIAL=324) or sum(t['episode_index']<2 for t in ts)!=180:raise ValueError('ORIGINAL594_IDENTITY')
        for p,h in bf['protocol_sha256'].items():
            if sha(p)!=h:raise ValueError('PARENT_PROTOCOL_CHANGE')
        for e in br['external_sources']:
            if sha(e['path'])!=e['sha256'] or sha(base/e['archive'])!=e['sha256']:raise ValueError('NATIVE_SOURCE_DRIFT')
        fee_source=C.ROOT/'diagnostics/INCREMENTAL_HISTORY_FEE_SUMMARY/R97_CLOSED_BASELINE.json'
        if C.read(fee_source)['predecessor']!=PREDECESSOR:raise ValueError('CLOSED_FEE_BOUNDARY')
        hashes={}
        for n in sorted(files):
            target=ROOT/'code'/n;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(C.ROOT/n,target);hashes[n]=sha(target)
        for e in br['external_sources']:
            target=ROOT/e['archive'];target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(base/e['archive'],target)
        C.inherited.write_manifest(ROOT/'MAIN_TASKS.jsonl',ts)
        card=C.read(DIAG/'HYPOTHESIS_CARD.json');immutable(ROOT/'HYPOTHESIS_CARD.json',dict(card,candidate=S.PROPOSAL,registered=True));immutable(ROOT/'PARAMETERS.json',C.read(DIAG/'FORMAL_PARAMETERS.json'))
        for p in DIAG.rglob('*'):
            if p.is_file() and p.suffix in ('.json','.md','.diff','.py'):
                target=ROOT/'evidence'/p.relative_to(DIAG);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
        immutable(ROOT/'SOURCE_RECEIPT.json',dict(parent=S.PARENT,parent_freeze_sha256=sha(base/'FREEZE.json'),external_sources=br['external_sources'],kernel=br['kernel'],whole_behavior_parent_closure=True,
            engineering_reference='Frozen R94 is direct behavior parent. Only its finite affine-cost comparison uses causal public age support instead of unbounded nonnegative ages. Original program supply, feedback model, first10/ALT10 and actual acceptance retained. No new model queries; public-history arithmetic is metered. R95/R96/R97 behavior not inherited. No R85 zero option or R92 whole policy. All original native protections and20 budget preserved.',
            chronological_predecessor=PREDECESSOR,technical=str(DIAG),priority=str(C.ROOT/'CONTINUOUS_RESEARCH_R84_OBS12_RIAL11.md')))
        fee_target=ROOT/'evidence/FEE_BASELINE.json';shutil.copy2(fee_source,fee_target)
        goal=C.read(C.ROOT/'CURRENT_RESEARCH_GOAL.json')
        if goal['required_wins']!={'OBS':12,'RIAL':11}:raise ValueError('EXPLICIT_CURRENT_THRESHOLDS')
        immutable(ROOT/'evidence/CURRENT_RESEARCH_GOAL.json',goal)
        immutable(ROOT/'FREEZE.json',dict(fee_baseline_sha256=sha(fee_target),candidate=S.PROPOSAL,parent=S.PARENT,MAIN=594,SCREEN_in_MAIN=180,
            source_sha256=hashes,protocol_sha256=bf['protocol_sha256'],main_pruning=False,evaluator_only=True,valid_new_mechanisms_before=state['valid_new_mechanisms_since_concentrated_review'],goal_revision=goal['goal_revision'],current_goal_sha256=sha(C.ROOT/'CURRENT_RESEARCH_GOAL.json'),utc=C.utc()))
        C.update(candidate=S.PROPOSAL,parent=S.PARENT,completed=0,planned=594,current=None,candidate_status='FROZEN_MAIN',research_stage='EVALUATING',goal_reached=False,session_status='ACTIVE',error=None,
            next_action='COMPLETE_R98_ORIGINAL594_THEN_FULL_READBACK_AND_NEXT_RESEARCH_ACTION',active_engineering_task=S.PROPOSAL,active_diagnostic=None,
            pending_mechanism=dict(name='PUBLIC_AGE_BOUNDED_PROGRAM',registered=True,frozen=True))
        for n in ('CURRENT_FOCUS.md','CURRENT_CONTEXT.md','RESUME_CURRENT.md'):
            C.atomic_bytes(ROOT/'evidence/BEFORE_CONTEXT'/n,(C.ROOT/n).read_bytes())
            note='R98_PUBLIC_AGE_BOUNDED_PROGRAM已冻结，直接父R94，固定参照R84，R83重点参照；goal_revision=USER_GOAL_OBS12_RIAL11_20261026，同一有效原594且OBS>=12/RIAL>=11才自主成功。原594含180，单worker，无剪枝。启动一次：START_D.ps1 -Action run -Script bounded_age_main.py -ScriptArguments main。已有execution禁止重复main；完整后只读回。R92完整14/8、R94完整13/9、R95、R96、R97完整13/8均不重跑。STATE优先，无TMC/217。未达标反思并继续，不将单版退出当研究结束。\n'
            C.atomic_bytes(C.ROOT/n,note.encode('utf-8'))
        C.update(goal_revision=goal['goal_revision'])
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
    runner.install=install_checked(S.install,'bounded_age_candidate','install.<locals>.execute',C.ROOT/'bounded_age_candidate.py')
    try:
        from current_goal_evaluation import install_for_new_finite_runner
        install_for_new_finite_runner(runner,C.read(ROOT/'FREEZE.json')['goal_revision'])
        install_for_future_finite_run(runner,ts,ROOT/'evidence/FEE_BASELINE.json');runner.work(ts,S.PROPOSAL,'MAIN')
        C.atomic(p,dict(rec,status='MAIN_RETURNED',model_load_after=len(loads.read_bytes().splitlines()),returned_utc=C.utc()))
        if len(C.results(ts))==594:
            C.update(goal_reached=False,research_stage='SAVED_DATA_READBACK',next_action='AUDIT_R98_COMPLETE_RESULTS_NO_REPLAY')
            from bounded_age_readback import main as readback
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
        from bounded_age_readback import main as readback
        readback()
    else:globals()[args.action]()
