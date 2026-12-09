import ast
from pathlib import Path
R=Path(__file__).resolve().parent

FREEZE='''def freeze():
    with C.lock(C.ROOT/'WORKER.lock'):
        state=C.read(C.ROOT/'STATE.json')
        if state.get('experimental_worker_running') or (C.ROOT/'STOP.json').exists():raise ValueError('IDLE_REQUIRED')
        if (ROOT/'FREEZE.json').exists():raise ValueError('ALREADY_FROZEN_NO_REREGISTRATION')
        numbers=[int(re.match(r'R(\\d+)',p.name).group(1)) for p in (C.ROOT/'candidates').iterdir() if p!=ROOT and p.is_dir() and re.match(r'R\\d+',p.name)]
        if max(numbers)!=63:raise ValueError('ACTUAL_NUMBER_CHANGED_DO_NOT_CLAIM64')
        pilot=C.read(DIAG/'TECHNICAL_RECEIPT.json');scope=C.read(DIAG/'REGISTERED_SCOPE/SCOPE_TEST.json')
        if pilot['status']!='PASS_SAVED_ACTUAL_RESPONSE_SELECTION' or scope['status']!='PASS':raise ValueError('TECHNICAL_PASS_REQUIRED')
        for rec in (pilot,scope):
            for n,h in rec['sources'].items():
                if sha(C.ROOT/n)!=h:raise ValueError('SOURCE_BOUND_CHECK:'+n)
        prototype=(C.ROOT/'public_clearance_cost_choice.py').read_text('utf-8')
        if prototype.replace("PROPOSAL='UNREGISTERED_PUBLIC_CLEARANCE_COST_CHOICE'","PROPOSAL='R64_PUBLIC_CLEARANCE_COST_CHOICE'")!=(C.ROOT/'clearance_cost_candidate.py').read_text('utf-8'):raise ValueError('ONLY_FORMAL_IDENTITY_CHANGE')
        check=C.read(DIAG/'READBACK_ADAPTER_TEST.json')
        if check['status']!='PASS' or check['reader_sha256']!=sha(C.ROOT/'clearance_cost_readback.py'):raise ValueError('SOURCE_BOUND_READER')
        decision=C.read(DIAG/'PROMOTION_DECISION.json')
        if decision['status']!='PROMOTE_SUBSTANTIVE_FINITE_COST_CHOICE_TO_ORIGINAL594':raise ValueError('ROOT_DECISION_REQUIRED')
        if state.get('valid_new_mechanisms_since_concentrated_review')!=1 or state.get('concentrated_review_due'):raise ValueError('REVIEW_CADENCE_PRESERVED')
        base=C.ROOT/'candidates'/S.PARENT;bf=C.read(base/'FREEZE.json');br=C.read(base/'SOURCE_RECEIPT.json')
        if len(C.results(C.tasks(S.PARENT)))!=594:raise ValueError('COMPLETE_WHOLE_PARENT_REQUIRED')
        # The reader reuses set_delivery/science from the source-bound R60 audit.
        # Archive its verified R63 transitive source closure as audit support,
        # never as a behavioral parent or an environment-wise algorithm splice.
        audit=C.ROOT/'candidates/R63_PUBLIC_NAVIGATION_SUCCESSOR_CONTROL';af=C.read(audit/'FREEZE.json')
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
        for p in protocol:
            if sha(p)!=bf['protocol_sha256'][str(p)]:raise ValueError('PARENT_PROTOCOL_CHANGE')
        immutable(ROOT/'HYPOTHESIS_CARD.json',dict(C.read(DIAG/'HYPOTHESIS_CARD.json'),candidate=S.PROPOSAL,registered=True))
        immutable(ROOT/'PARAMETERS.json',dict(primary_PGD=20,step=.1,L2=1.,direct_parent=S.PARENT,
            primary_factor='FINITE_CLEARANCE_COST_STRICT_INTERVAL_DOMINANCE_FINAL_SELECTION',
            continuation='NO_NEW_ARRIVALS_ALL_GAS_AFTER_ACTUAL_CURRENT_RESPONSE',age_bounds='PUBLIC_PROGRESS_LE_AGE_LE_ABSOLUTE_T',
            reward_scale_hundredths=dict(duration=1,collision=1000),preserve_parent_strict_current_collisions=True,
            tie_ambiguous_unsupported='EXACT_WHOLE_R57',extra_F=0,extra_B=0,extra_PGD=0,environment_queries=0,TRAIN=False))
        for n in ('DESIGN.md','PLAN.json','SUMMARY.json','SCOPE_TEST.json','TECHNICAL_RECEIPT.json','READBACK_ADAPTER_TEST.json','PROMOTION_DECISION.json','HYPOTHESIS_CARD.json','CHOICE_CHANGES.csv'):
            dest=ROOT/'evidence'/n;dest.parent.mkdir(exist_ok=True);shutil.copy2(DIAG/n,dest)
        shutil.copy2(DIAG/'REGISTERED_SCOPE/SCOPE_TEST.json',ROOT/'evidence/FORMAL_SCOPE_TEST.json')
        immutable(ROOT/'SOURCE_RECEIPT.json',dict(parent=S.PARENT,parent_freeze_sha256=sha(base/'FREEZE.json'),external_sources=br['external_sources'],kernel=br['kernel'],
            audit_support_closure=str(audit),audit_support_not_behavior_parent=True,technical=str(DIAG),priority=str(C.ROOT/'authorization/REBASE_R04_R31_20261016/TASK.txt')))
        immutable(ROOT/'FREEZE.json',dict(candidate=S.PROPOSAL,parent=S.PARENT,MAIN=594,SCREEN_in_MAIN=180,source_sha256=hashes,protocol_sha256={str(p):sha(p) for p in protocol},
            main_pruning=False,evaluator_only=True,valid_new_mechanisms_before=state['valid_new_mechanisms_since_concentrated_review'],utc=C.utc()))
        C.update(candidate=S.PROPOSAL,parent=S.PARENT,completed=0,planned=594,current=None,candidate_status='FROZEN_MAIN',research_stage='EVALUATING',goal_reached=False,
            session_status='ACTIVE',error=None,next_action='COMPLETE_ORIGINAL594_THEN_CLEARANCE_COST_READBACK_REFLECTION',active_engineering_task=S.PROPOSAL,
            active_diagnostic=None,diagnostic_status='COMPLETE_PROMOTED',pending_mechanism=dict(name='PUBLIC_CLEARANCE_COST_CHOICE',registered=True,frozen=True))
        print('FROZEN',S.PROPOSAL,'ORIGINAL594',flush=True)

'''

def main():
    src=(R/'navigation_successor_main.py').read_text('utf-8')
    src=src.replace('navigation_successor_candidate','clearance_cost_candidate').replace('navigation_successor_readback','clearance_cost_readback').replace('PUBLIC_NAVIGATION_SUCCESSOR','PUBLIC_TRAFFIC_CLEARANCE_COST')
    a=src.index('NEW=');b=src.index('\ndef sha',a)
    names=('public_traffic_clearance_cost.py','public_clearance_cost_choice.py','clearance_cost_candidate.py','clearance_cost_main.py','clearance_cost_readback.py',
        'clearance_reader_header.py','test_public_clearance_cost.py','test_clearance_cost_candidate.py','census_public_clearance_cost.py',
        'build_clearance_formal.py','build_clearance_main.py','check_clearance_saved.py','promote_clearance_cost.py',
        'test_public_rendezvous_choice.py','test_public_rendezvous_priority.py','public_rendezvous_requests.py')
    src=src[:a]+'NEW='+repr(names)+'\n'+src[b:]
    a=src.index('def freeze():');b=src.index('def main():',a);src=src[:a]+FREEZE+src[b:]
    ast.parse(src);target=R/'clearance_cost_main.py';assert not target.exists();target.write_text(src,encoding='utf-8')
    print('CLEARANCE_FINITE_MAIN_ENTRY_GENERATED')

if __name__=='__main__':main()
