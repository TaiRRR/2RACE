import argparse,ast,hashlib,json,os,re,shutil,sys,time
from pathlib import Path
from collections import Counter
import context as C
import capture_supply_candidate as S
from dispatch_guard import install_checked

ROOT=C.ROOT/'candidates'/S.PROPOSAL
DIAG=C.ROOT/'diagnostics/PUBLIC_CAPTURE_REQUEST_PRIORITY/revision_001'
NEW=('public_capture_request_priority.py', 'capture_request_priority.py', 'census_public_capture_request_priority.py', 'test_capture_request_priority.py', 'prepare_capture_request_checks.py', 'check_capture_request_priority.py', 'build_capture_request_checker.py', 'repair_capture_request_saved_case.py', 'capture_request_reader_header.py', 'check_capture_request_reader.py', 'interpret_capture_request_checks.py', 'inspect_capture_request_arbitration.py', 'capture_consistency_supply.py', 'test_capture_consistency_supply.py', 'capture_supply_reader_header.py', 'check_capture_supply_composition.py', 'test_capture_supply_compact.py', 'revise_capture_supply_parent.py', 'build_capture_supply_reader.py', 'promote_capture_supply_revision.py', 'capture_supply_candidate.py', 'test_capture_supply_candidate.py', 'capture_supply_readback.py', 'capture_supply_main.py', 'build_capture_supply_entry.py', 'check_capture_supply_formal_reader.py')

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
        if max(numbers)!=65:raise ValueError('ACTUAL_NUMBER_CHANGED_DO_NOT_CLAIM66')
        pilot=C.read(DIAG/'COMPOSITION_RECEIPT.json');scope=C.read(DIAG/'SCOPE_TEST.json')
        if pilot['status']!='PASS_SOURCE_BOUND_COMPOSITION_NO_NEW_MODEL_CALLS' or scope['status']!='PASS':raise ValueError('TECHNICAL_PASS_REQUIRED')
        for rec in (pilot,scope):
            for n,h in rec['sources'].items():
                if sha(C.ROOT/n)!=h:raise ValueError('SOURCE_BOUND_CHECK:'+n)
        compact=C.read(DIAG/'COMPACT_SCOPE_TEST.json');formal=C.read(DIAG/'REGISTERED_SCOPE/SCOPE_TEST.json')
        for proof in (compact,formal):
            if proof['status']!='PASS' or any(sha(C.ROOT/n)!=h for n,h in proof['sources'].items()):raise ValueError('SOURCE_BOUND_NATIVE_SCOPE')
        prototype=(C.ROOT/'capture_consistency_supply.py').read_text('utf-8')
        if prototype.replace("PROPOSAL='UNREGISTERED_PUBLIC_CAPTURE_CONSISTENCY_SUPPLY'","PROPOSAL='R66_PUBLIC_CAPTURE_REQUEST_SUPPLY'")!=(C.ROOT/'capture_supply_candidate.py').read_text('utf-8'):raise ValueError('ONLY_FORMAL_IDENTITY_CHANGE')
        check=C.read(DIAG/'READBACK_ADAPTER_TEST.json')
        if check['status']!='PASS' or check['reader_sha256']!=sha(C.ROOT/'capture_supply_readback.py'):raise ValueError('SOURCE_BOUND_READER')
        decision=C.read(DIAG/'PROMOTION_DECISION.json')
        if decision['status']!='PROMOTE_WHOLE_R65_CAPTURE_SUPPLY_TO_ORIGINAL594':raise ValueError('ROOT_DECISION_REQUIRED')
        if state.get('valid_new_mechanisms_since_concentrated_review')!=3 or state.get('concentrated_review_due'):raise ValueError('REVIEW_CADENCE_PRESERVED')
        base=C.ROOT/'candidates'/S.PARENT;bf=C.read(base/'FREEZE.json');br=C.read(base/'SOURCE_RECEIPT.json')
        if len(C.results(C.tasks(S.PARENT)))!=594:raise ValueError('COMPLETE_WHOLE_PARENT_REQUIRED')

        audit=C.ROOT/'candidates/R65_PUBLIC_CAPTURE_CONSISTENCY';af=C.read(audit/'FREEZE.json')
        inherited=dict(af['source_sha256'])
        for n,h in bf['source_sha256'].items():
            if n in inherited and inherited[n]!=h:raise ValueError('SHARED_IMMUTABLE_SOURCE_CONFLICT')
            inherited[n]=h
        hashes={}
        for n in dict.fromkeys((*inherited,*NEW)):
            if n in inherited and sha(C.ROOT/n)!=inherited[n]:raise ValueError('IMMUTABLE_SOURCE_DRIFT:'+n)
            ast.parse((C.ROOT/n).read_text('utf-8-sig'));target=ROOT/'code'/n;target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():raise ValueError('PRESERVE_NEW_ARCHIVE')
            shutil.copy2(C.ROOT/n,target);hashes[n]=sha(target)
        for e in br['external_sources']:
            if sha(e['path'])!=e['sha256'] or sha(base/e['archive'])!=e['sha256']:raise ValueError('NATIVE_SOURCE_DRIFT')
            target=ROOT/e['archive'];target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(base/e['archive'],target)
        ts=C.tasks(S.PROPOSAL);pt=C.tasks(S.PARENT)
        strip=lambda tasks:[{k:v for k,v in t.items() if k not in ('algorithm_id','algorithm_version','task_id')} for t in tasks]
        if len(ts)!=594 or strip(ts)!=strip(pt) or Counter(t['system'] for t in ts)!=Counter(OBS=270,RIAL=324) or sum(t['episode_index']<2 for t in ts)!=180:raise ValueError('SAME_ORIGINAL594')
        C.inherited.write_manifest(ROOT/'MAIN_TASKS.jsonl',ts)
        protocol=[C.OLD/'SAMPLE_PLAN_LOCK.json',C.ROOT/'SOURCE_RANDOM_PLAN.json',C.ROOT/'BASELINE_SOURCES.json',C.ROOT/'SOURCE_CONTROLS.json',C.ROOT/'SOURCE_INDEX.json']
        parent_protocol=bf['protocol_sha256']
        for p in protocol:
            if sha(p)!=parent_protocol[str(p)]:raise ValueError('PARENT_PROTOCOL_CHANGE')
        immutable(ROOT/'HYPOTHESIS_CARD.json',dict(C.read(DIAG/'HYPOTHESIS_CARD.json'),candidate=S.PROPOSAL,registered=True))
        immutable(ROOT/'PARAMETERS.json',dict(primary_PGD=20,step=.1,L2=1.,direct_parent=S.PARENT,
            primary_factor='PUBLIC_COMPATIBLE_PP_O_ORIGINAL_ELIGIBLE_REQUEST_PRIORITY',
            original_eligibility_and_count=True,original_target_slot_unit_direction_margin_streams=True,
            original_whole_R65_final_selection=True,non_PP_O_and_cold='EXACT_PARENT',
            order='Stable ascending strict-negative desired-minus-normal current reward upper bound, then original order',
            extra_F=0,extra_B=0,extra_PGD=0,environment_queries=0,TRAIN=False,
            extra_F_scope='No added query stage; native final-validation F can differ with legal output availability and is charged'))
        for n in ('PLAN.json','SCOPE_TEST.json','COMPACT_SCOPE_TEST.json','COMPOSITION_RECEIPT.json','COST_DEFINITION_ADDENDUM.json','HYPOTHESIS_CARD.json','PROMOTION_DECISION.json','READBACK_ADAPTER_TEST.json'):
            dest=ROOT/'evidence'/n;dest.parent.mkdir(exist_ok=True);shutil.copy2(DIAG/n,dest)
        shutil.copy2(DIAG/'REGISTERED_SCOPE/SCOPE_TEST.json',ROOT/'evidence/FORMAL_SCOPE_TEST.json')
        immutable(ROOT/'SOURCE_RECEIPT.json',dict(parent=S.PARENT,parent_freeze_sha256=sha(base/'FREEZE.json'),external_sources=br['external_sources'],kernel=br['kernel'],
            audit_support_closure=str(audit),audit_support_not_behavior_parent=False,whole_behavior_parent_closure=True,technical=str(DIAG),priority=str(C.ROOT/'authorization/REBASE_R04_R31_20261016/TASK.txt')))
        immutable(ROOT/'FREEZE.json',dict(candidate=S.PROPOSAL,parent=S.PARENT,MAIN=594,SCREEN_in_MAIN=180,source_sha256=hashes,protocol_sha256={str(p):sha(p) for p in protocol},
            main_pruning=False,evaluator_only=True,valid_new_mechanisms_before=state['valid_new_mechanisms_since_concentrated_review'],utc=C.utc()))
        C.update(candidate=S.PROPOSAL,parent=S.PARENT,completed=0,planned=594,current=None,candidate_status='FROZEN_MAIN',research_stage='EVALUATING',goal_reached=False,
            session_status='ACTIVE',error=None,next_action='COMPLETE_ORIGINAL594_THEN_CAPTURE_SUPPLY_READBACK_REFLECTION',active_engineering_task=S.PROPOSAL,
            active_diagnostic=None,diagnostic_status='COMPLETE_PROMOTED',pending_mechanism=dict(name='PUBLIC_CAPTURE_REQUEST_SUPPLY',registered=True,frozen=True))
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
    runner.install=install_checked(S.install,'capture_supply_candidate','install.<locals>.execute',C.ROOT/'capture_supply_candidate.py')
    try:
        runner.work(ts,S.PROPOSAL,'MAIN')
        C.atomic(p,dict(rec,status='MAIN_RETURNED',model_load_after=len(loads.read_bytes().splitlines()),returned_utc=C.utc()))
        if len(C.results(ts))==594:
            C.update(goal_reached=False,research_stage='SAVED_DATA_READBACK',next_action='AUDIT_COMPLETE_RESULTS_NO_REPLAY')
            from capture_supply_readback import main as readback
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
        from capture_supply_readback import main as readback
        readback()
    else:globals()[args.action]()
