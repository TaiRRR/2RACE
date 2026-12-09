import argparse,ast,hashlib,json,os,re,shutil,sys,time
from pathlib import Path
from collections import Counter
import context as C
import navigation_arrival_candidate as S
from dispatch_guard import install_checked

ROOT=C.ROOT/'candidates'/S.PROPOSAL
DIAG=C.ROOT/'diagnostics/NAVIGATION_ARRIVAL_CHOICE'
NEW=('navigation_arrival_choice.py', 'navigation_arrival_candidate.py', 'navigation_arrival_main.py', 'navigation_arrival_readback.py', 'navigation_arrival_reader_header.py', 'test_navigation_arrival_choice.py', 'test_navigation_arrival_positive_dispatch.py', 'test_navigation_arrival_candidate.py', 'test_navigation_arrival_candidate_positive_dispatch.py', 'prepare_navigation_arrival_checks.py', 'check_navigation_arrival_choices.py', 'promote_navigation_arrival_choice.py', 'build_navigation_arrival_formal.py', 'build_navigation_arrival_entry.py', 'check_navigation_arrival_reader.py', 'decide_r59_next_action.py')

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
        if max(numbers)!=59:raise ValueError('NUMBER_CHANGED_DO_NOT_CLAIM60')
        pilot=C.read(DIAG/'TECHNICAL_RECEIPT.json');scope=C.read(DIAG/'SCOPE_TEST.json')
        if pilot['status']!='PASS_FORWARD_BOUND_SAVED_LEGAL_CHOICES' or scope['status']!='PASS' or pilot['new_primary_PGD']!=0 or pilot['costs']['victim_F_calls']!=6 or pilot['environment_queries']:raise ValueError('TECHNICAL_PASS_REQUIRED')
        formal=C.read(DIAG/'REGISTERED_SCOPE/SCOPE_TEST.json')
        if formal['status']!='PASS' or formal['sources']['navigation_arrival_candidate.py']!=sha(C.ROOT/'navigation_arrival_candidate.py'):raise ValueError('FORMAL_SOURCE_BOUND_SCOPE')
        positive=C.read(DIAG/'REGISTERED_SCOPE/POSITIVE_DISPATCH_TEST.json')
        if positive['status']!='PASS' or positive['sources']['navigation_arrival_candidate.py']!=sha(C.ROOT/'navigation_arrival_candidate.py'):raise ValueError('FORMAL_POSITIVE_DISPATCH_REQUIRED')
        prototype=(C.ROOT/'navigation_arrival_choice.py').read_text('utf-8')
        expected=prototype.replace("PROPOSAL='UNREGISTERED_NAVIGATION_ARRIVAL_CHOICE'","PROPOSAL='R60_NAVIGATION_ARRIVAL_CHOICE'")
        if (C.ROOT/'navigation_arrival_candidate.py').read_text('utf-8')!=expected:raise ValueError('ONLY_FORMAL_IDENTITY_CHANGE')
        decision=C.read(DIAG/'PROMOTION_DECISION.json')
        if decision['status']!='PROMOTE_SUBSTANTIVE_NAV_ACTUAL_ARRIVAL_CHOICE_FOR_COMPLETE594':raise ValueError('ROOT_PROMOTION_REQUIRED')
        for n,d in pilot['sources'].items():
            if sha(C.ROOT/n)!=d:raise ValueError('SOURCE_BOUND_TECHNICAL')
        check=C.read(DIAG/'READBACK_ADAPTER_TEST.json')
        if check['status']!='PASS' or check['reader_sha256']!=sha(C.ROOT/'navigation_arrival_readback.py'):raise ValueError('SOURCE_BOUND_READER')
        if state.get('valid_new_mechanisms_since_concentrated_review')!=1 or state.get('concentrated_review_due'):raise ValueError('EXECUTED_REVIEW_ACTION_RECEIPT_REQUIRED')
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
        card=C.read(DIAG/'HYPOTHESIS_CARD.json');immutable(ROOT/'HYPOTHESIS_CARD.json',dict(card,candidate=S.PROPOSAL,registered=True))
        immutable(ROOT/'PARAMETERS.json',dict(primary_PGD=20,step=.1,L2=1.,direct_parent=S.PARENT,primary_factor='ACTUAL_NAV_ARRIVAL_MINIMUM_FINAL_CHOICE',cold_single_merge_and_nonNav='EXACT_PARENT',original_request_construction_and_stream=True,warm_count_allocation='ONE20_OR_TWO10',zero_extra_online_F_B=True,exact_ties='ACTUAL_R59_CHOICE',TRAIN=False))
        for n in ('CASE_PLAN.json','TECHNICAL_RECEIPT.json','SCOPE_TEST.json','POSITIVE_DISPATCH_TEST.json','PROMOTION_DECISION.json','READBACK_ADAPTER_TEST.json'):
            dest=ROOT/'evidence'/n;dest.parent.mkdir(exist_ok=True);shutil.copy2(DIAG/n,dest)
        shutil.copy2(DIAG/'REGISTERED_SCOPE/SCOPE_TEST.json',ROOT/'evidence/FORMAL_IDENTITY_SCOPE_TEST.json')
        shutil.copy2(DIAG/'REGISTERED_SCOPE/POSITIVE_DISPATCH_TEST.json',ROOT/'evidence/FORMAL_POSITIVE_DISPATCH_TEST.json')
        immutable(ROOT/'SOURCE_RECEIPT.json',dict(parent=S.PARENT,parent_freeze_sha256=sha(base/'FREEZE.json'),external_sources=br['external_sources'],kernel=br['kernel'],technical=str(DIAG),priority=str(C.ROOT/'authorization/REBASE_R04_R31_20261016/TASK.txt')))
        immutable(ROOT/'FREEZE.json',dict(candidate=S.PROPOSAL,parent=S.PARENT,MAIN=594,SCREEN_in_MAIN=180,source_sha256=hashes,protocol_sha256={str(p):sha(p) for p in protocol},main_pruning=False,evaluator_only=True,valid_new_mechanisms_before=state.get('valid_new_mechanisms_since_concentrated_review',1),utc=C.utc()))
        C.update(candidate=S.PROPOSAL,parent=S.PARENT,completed=0,planned=594,current=None,candidate_status='FROZEN_MAIN',research_stage='EVALUATING',goal_reached=False,session_status='ACTIVE',error=None,next_action='COMPLETE_ORIGINAL594_THEN_NAV_ARRIVAL_CHOICE_READBACK_REFLECTION',active_engineering_task=S.PROPOSAL,pending_mechanism=dict(name='NAVIGATION_ARRIVAL_CHOICE',registered=True,frozen=True))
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
    runner.install=install_checked(S.install,'navigation_arrival_candidate','install.<locals>.execute',C.ROOT/'navigation_arrival_candidate.py')
    try:
        runner.work(ts,S.PROPOSAL,'MAIN')
        C.atomic(p,dict(rec,status='MAIN_RETURNED',model_load_after=len(loads.read_bytes().splitlines()),returned_utc=C.utc()))
        if len(C.results(ts))==594:
            C.update(goal_reached=False,research_stage='SAVED_DATA_READBACK',next_action='AUDIT_COMPLETE_RESULTS_NO_REPLAY')
            from navigation_arrival_readback import main as readback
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
        from navigation_arrival_readback import main as readback
        readback()
    else:globals()[args.action]()
