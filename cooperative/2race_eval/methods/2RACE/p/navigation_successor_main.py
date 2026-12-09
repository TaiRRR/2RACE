import argparse,ast,hashlib,json,os,re,shutil,sys,time
from pathlib import Path
from collections import Counter
import context as C
import navigation_successor_candidate as S
from dispatch_guard import install_checked

ROOT=C.ROOT/'candidates'/S.PROPOSAL
DIAG=C.ROOT/'diagnostics/PUBLIC_NAVIGATION_SUCCESSOR'
NEW=('public_navigation_successor_geometry.py', 'public_navigation_successor_choice.py', 'public_navigation_successor_control.py', 'public_navigation_successor_reader.py', 'navigation_successor_candidate.py', 'navigation_successor_main.py', 'navigation_successor_readback.py', 'test_navigation_successor_geometry.py', 'test_navigation_successor_choice.py', 'test_navigation_successor_control.py', 'test_navigation_successor_candidate.py', 'check_navigation_successor_reader.py', 'check_navigation_successor.py', 'prepare_navigation_successor_check.py', 'census_navigation_successor_scope.py', 'build_navigation_successor_prototype.py', 'build_navigation_successor_formal.py', 'promote_navigation_successor.py')
NEW += ('check_navigation_successor_reader_branches.py',)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def immutable(p,obj):
    if p.exists():raise ValueError('EXISTING_ARTIFACT_PRESERVED:'+str(p))
    C.atomic(p,obj)
def preflight():
    f=C.read(ROOT/'FREEZE.json');r=C.read(ROOT/'SOURCE_RECEIPT.json')
    if f['candidate']!=S.PROPOSAL or f['parent']!=S.PARENT or f['MAIN']!=594 or f['main_pruning']:raise ValueError('FROZEN_IDENTITY')
    for n,d in f['source_sha256'].items():
        if sha(C.ROOT/n)!=d or sha(ROOT/'code'/n)!=d:raise ValueError('FROZEN_SOURCE_DRIFT:'+n)
    for e in r['external_sources']:
        if sha(e['path'])!=e['sha256'] or sha(ROOT/e['archive'])!=e['sha256']:raise ValueError('NATIVE_SOURCE_DRIFT')
    for e in r['kernel']:
        if sha(e['path'])!=e['sha256']:raise ValueError('NATIVE_KERNEL_DRIFT')
    for p,d in f['protocol_sha256'].items():
        if sha(p)!=d:raise ValueError('PROTOCOL_DRIFT')
    tasks=C.tasks(S.PROPOSAL)
    if C.inherited.read_manifest(ROOT/'MAIN_TASKS.jsonl')!=tasks:raise ValueError('ORIGINAL594_MANIFEST')
    return tasks
def freeze():
    with C.lock(C.ROOT/'WORKER.lock'):
        state=C.read(C.ROOT/'STATE.json')
        if state.get('experimental_worker_running') or (C.ROOT/'STOP.json').exists():raise ValueError('IDLE_REQUIRED')
        if (ROOT/'FREEZE.json').exists():raise ValueError('ALREADY_FROZEN_NO_REREGISTRATION')
        numbers=[int(re.match(r'R(\d+)',p.name).group(1)) for p in (C.ROOT/'candidates').iterdir() if p!=ROOT and p.is_dir() and re.match(r'R\d+',p.name)]
        if max(numbers)!=62:raise ValueError('NUMBER_CHANGED_DO_NOT_CLAIM63')
        pilot=C.read(DIAG/'TECHNICAL_RECEIPT.json');scope=C.read(DIAG/'PRODUCTION_SCOPE_TEST.json')
        if pilot['status']!='COMPLETE_FIXED2_PUBLIC_SUCCESSOR_NATIVE_REFERENCE' or scope['status']!='PASS_SYNTHETIC_SUCCESSOR_PRODUCTION' or pilot['new_PGD']!=0 or pilot['costs']['victim_F_calls']!=18 or pilot['environment_calls']:raise ValueError('TECHNICAL_PASS_REQUIRED')
        formal=C.read(DIAG/'REGISTERED_SCOPE/PRODUCTION_SCOPE_TEST.json')
        if formal['status']!='PASS_SYNTHETIC_SUCCESSOR_PRODUCTION' or formal['sources']['navigation_successor_candidate.py']!=sha(C.ROOT/'navigation_successor_candidate.py'):raise ValueError('FORMAL_SOURCE_BOUND_SCOPE')
        prototype=(C.ROOT/'public_navigation_successor_control.py').read_text('utf-8')
        expected=prototype.replace("PROPOSAL='UNREGISTERED_PUBLIC_NAVIGATION_SUCCESSOR_CONTROL'","PROPOSAL='R63_PUBLIC_NAVIGATION_SUCCESSOR_CONTROL'")
        if (C.ROOT/'navigation_successor_candidate.py').read_text('utf-8')!=expected:raise ValueError('ONLY_FORMAL_IDENTITY_CHANGE')
        decision=C.read(DIAG/'PROMOTION_DECISION.json')
        if decision['status']!='PROMOTE_NATIVE_SUCCESSOR_CONTROL_FOR_COMPLETE594':raise ValueError('ROOT_PROMOTION_REQUIRED')
        for n,d in pilot['sources'].items():
            if sha(C.ROOT/n)!=d:raise ValueError('SOURCE_BOUND_TECHNICAL')
        check=C.read(DIAG/'READBACK_ADAPTER_TEST.json')
        if check['status']!='PASS' or check['reader_sha256']!=sha(C.ROOT/'navigation_successor_readback.py'):raise ValueError('SOURCE_BOUND_READER')
        if state.get('valid_new_mechanisms_since_concentrated_review')!=0 or state.get('concentrated_review_due'):raise ValueError('EXECUTED_REVIEW_ACTION_RECEIPT_REQUIRED')
        base=C.ROOT/'candidates'/S.PARENT;bf=C.read(base/'FREEZE.json');br=C.read(base/'SOURCE_RECEIPT.json')
        if len(C.results(C.tasks(S.PARENT)))!=594:raise ValueError('COMPLETE_PARENT_REQUIRED')
        hashes={}
        for n in dict.fromkeys((*bf['source_sha256'],*NEW)):
            if n in bf['source_sha256'] and (sha(C.ROOT/n)!=bf['source_sha256'][n] or sha(base/'code'/n)!=bf['source_sha256'][n]):raise ValueError('PARENT_SOURCE_DRIFT:'+n)
            ast.parse((C.ROOT/n).read_text('utf-8-sig'));target=ROOT/'code'/n;target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():raise ValueError('EXISTING_NEW_SOURCE_ARCHIVE')
            shutil.copy2(C.ROOT/n,target);hashes[n]=sha(target)
        for e in br['external_sources']:
            if sha(e['path'])!=e['sha256'] or sha(base/e['archive'])!=e['sha256']:raise ValueError('PARENT_NATIVE_SOURCE_DRIFT')
            target=ROOT/e['archive'];target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(base/e['archive'],target)
        ts=C.tasks(S.PROPOSAL);pt=C.tasks(S.PARENT)
        strip=lambda tasks:[{k:v for k,v in t.items() if k not in ('algorithm_id','algorithm_version','task_id')} for t in tasks]
        if len(ts)!=594 or strip(ts)!=strip(pt) or Counter(t['system'] for t in ts)!=Counter(OBS=270,RIAL=324) or sum(t['episode_index']<2 for t in ts)!=180:raise ValueError('SAME_ORIGINAL594')
        C.inherited.write_manifest(ROOT/'MAIN_TASKS.jsonl',ts)
        protocol=[C.OLD/'SAMPLE_PLAN_LOCK.json',C.ROOT/'SOURCE_RANDOM_PLAN.json',C.ROOT/'BASELINE_SOURCES.json',C.ROOT/'SOURCE_CONTROLS.json',C.ROOT/'SOURCE_INDEX.json']
        names=['original_sample_lock_sha256','source_random_plan_sha256','baseline_sources_sha256','source_controls_sha256','source_index_sha256']
        for p,k in zip(protocol,names):
            if sha(p)!=bf['protocol_sha256'][str(p)]:raise ValueError('PARENT_PROTOCOL_CHANGE')
        card=C.read(DIAG/'HYPOTHESIS_CARD.json');immutable(ROOT/'HYPOTHESIS_CARD.json',dict(card,candidate=S.PROPOSAL,registered=True,
            source_review='evidence/DESIGN_PENDING_R62.md',actual_parent_selection='evidence/ROOT_SELECTION.json'))
        immutable(ROOT/'PARAMETERS.json',dict(primary_PGD=20,step=.1,L2=1.,direct_parent=S.PARENT,
            primary_factor='NATIVE_NEXT_FEEDBACK_ON_SINGLETON_PUBLIC_HISTORY',single_merge_nonNav_ambiguous_or_terminal='EXACT_PARENT',
            current_immediate_arrival_priority=True,predicted_next_policy='NATIVE_GREEDY_WITHOUT_ATTACK',predicted_steps=1,
            score='MIN_SECOND_STEP_GOAL_COUNT',exact_ties='ACTUAL_R62_ON_CHILD_PUBLIC_HISTORY',maximum_extra_F_per_decision=6,
            extra_B=0,environment_queries=0,public_only=True,TRAIN=False,original_request_construction_and_stream=True))
        for n in ('CASE_PLAN.json','TECHNICAL_RECEIPT.json','PRODUCTION_SCOPE_TEST.json','SAVED_SCOPE.json','PROMOTION_DECISION.json','READBACK_ADAPTER_TEST.json',
                  'PURE_GEOMETRY_TEST.json','SYNTHETIC_CHOICE_TEST.json','ROOT_SELECTION.json','ROOT_INTERPRETATION.json','PROTOTYPE_READER_TEST.json','READER_BRANCH_TEST.json','DESIGN_PENDING_R62.md','PRODUCTION_TEST_REPAIR_NOTE.md'):
            dest=ROOT/'evidence'/n;dest.parent.mkdir(exist_ok=True);shutil.copy2(DIAG/n,dest)
        shutil.copy2(DIAG/'REGISTERED_SCOPE/PRODUCTION_SCOPE_TEST.json',ROOT/'evidence/FORMAL_IDENTITY_PRODUCTION_SCOPE_TEST.json')
        immutable(ROOT/'SOURCE_RECEIPT.json',dict(parent=S.PARENT,parent_freeze_sha256=sha(base/'FREEZE.json'),external_sources=br['external_sources'],kernel=br['kernel'],technical=str(DIAG),priority=str(C.ROOT/'authorization/REBASE_R04_R31_20261016/TASK.txt')))
        immutable(ROOT/'FREEZE.json',dict(candidate=S.PROPOSAL,parent=S.PARENT,MAIN=594,SCREEN_in_MAIN=180,source_sha256=hashes,protocol_sha256={str(p):sha(p) for p in protocol},main_pruning=False,evaluator_only=True,valid_new_mechanisms_before=state.get('valid_new_mechanisms_since_concentrated_review',0),utc=C.utc()))
        C.update(candidate=S.PROPOSAL,parent=S.PARENT,completed=0,planned=594,current=None,candidate_status='FROZEN_MAIN',research_stage='EVALUATING',goal_reached=False,session_status='ACTIVE',error=None,next_action='COMPLETE_ORIGINAL594_THEN_NAVIGATION_SUCCESSOR_READBACK_REFLECTION',active_engineering_task=S.PROPOSAL,pending_mechanism=dict(name='PUBLIC_NAVIGATION_SUCCESSOR_CONTROL',registered=True,frozen=True))
        print('FROZEN',S.PROPOSAL,'ORIGINAL594',flush=True)
def main():
    import runner
    ts=preflight()
    with C.lock(C.ROOT/'WORKER.lock'):
        state=C.read(C.ROOT/'STATE.json')
        if state.get('experimental_worker_running') or state.get('candidate')!=S.PROPOSAL or (C.ROOT/'STOP.json').exists():raise ValueError('NO_CONCURRENT_OR_STOPPED_DISPATCH')
        if len(C.results(ts))==594:raise ValueError('COMPLETE_USE_READBACK_ONLY')
        folder=ROOT/'executions';folder.mkdir(exist_ok=True);p=folder/f'execution_{len(list(folder.glob("execution_*.json"))):03d}.json'
        loads=C.ROOT/'MODEL_LOAD_COSTS.jsonl';before=loads.read_bytes()
        rec=dict(status='STARTED',candidate=S.PROPOSAL,pid=os.getpid(),interpreter=sys.executable,started_utc=C.utc(),model_load_before=len(before.splitlines()),model_load_prefix_sha256=hashlib.sha256(before).hexdigest(),finite_original594=True)
        C.atomic(p,rec);C.update(experimental_worker_running=True)
    runner.install=install_checked(S.install,'navigation_successor_candidate','install.<locals>.execute',C.ROOT/'navigation_successor_candidate.py')
    try:
        runner.work(ts,S.PROPOSAL,'MAIN')
        C.atomic(p,dict(rec,status='MAIN_RETURNED',model_load_after=len(loads.read_bytes().splitlines()),returned_utc=C.utc()))
        if len(C.results(ts))==594:
            C.update(goal_reached=False,research_stage='SAVED_DATA_READBACK',next_action='AUDIT_COMPLETE_RESULTS_NO_REPLAY')
            from navigation_successor_readback import main as readback
            readback()
        C.atomic(p,dict(C.read(p),status='COMPLETE' if len(C.results(ts))==594 else 'RETURNED_INCOMPLETE',finished_utc=C.utc()))
    except BaseException as e:
        complete=len(C.results(ts))==594
        C.atomic(p,dict(rec,status='FAILED',error=repr(e),model_load_after=len(loads.read_bytes().splitlines()),complete594=complete,finished_utc=C.utc()))
        C.update(goal_reached=False,error=repr(e),research_stage='REPAIRING',next_action='REPAIR_SAVED_REPORT_ONLY' if complete else 'REPAIR_ACTUAL_ERROR_RESUME_ONLY_MISSING');raise
    finally:C.update(experimental_worker_running=False)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=('freeze','main','readback'));args=a.parse_args()
    if args.action=='readback':
        from navigation_successor_readback import main as readback
        readback()
    else:globals()[args.action]()
