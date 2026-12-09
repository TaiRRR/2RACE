import hashlib,time
import context as C
import first_response_retreat_diagnostic as D
from first_response_retreat_regions import programs
from anchor_evidence import inputs,normal_signature,signature,equal
from rial_eval.storage import read_trajectory

OUT=C.ROOT/'diagnostics/FIRST_RESPONSE_RETREAT_PROGRAM'
def bind(p):return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())

def main():
    began=time.perf_counter();assert not (OUT/'CASE_PLAN.json').exists()
    scope=C.read(OUT/'SAVED_SCOPE.json');assert scope['status']=='COMPLETE108_SAVED_FIRST_RESPONSE_SUPPLY'
    test=C.read(OUT/'SCOPE_TEST.json');assert test['status']=='PASS'

    for n,h in test['sources'].items():
        if n!='first_response_retreat_diagnostic.py':assert bind(C.ROOT/n)['sha256']==h
    cases=[]
    for system in ('OBS','RIAL'):
        first=scope['first'][system];task=first['task'];t=first['t']
        source=read_trajectory(OUT,dict(zip(('trajectory_json','trajectory_arrays'),first['saved_source'])))
        meta=source['raw_meta'];old=source['parent_step'];x=inputs(meta,old)
        normal=normal_signature(system,meta,old,x);f=signature(system,meta,old,old['candidates'][0],normal)
        support,_=D.observed_support(source,t)
        rows,note=programs(support,old['physical_observations'],normal['env_actions'],f['env_actions'],old['q'].shape[1])
        assert equal(rows,first['programs']) and equal(note,first['note'])
        result=C.RUN/system/'results'/f'{task["task_id"]}.json';record=C.read(result)
        cases.append(dict(task=task,actual_t=t,source_result=str(result),layout=meta['layout'],agent_order=meta['agent_order'],
            original_seeds=meta['random_plan']['search'][t],expected_regions=rows,expected_consequence=note,
            saved_public_source=first['saved_source'],saved_public_source_bindings=[bind(OUT/p) for p in first['saved_source']],
            source_bindings=[bind(result),*[bind(C.RUN/system/record[k]) for k in ('trajectory_json','trajectory_arrays')]]))
    C.atomic(OUT/'CASE_PLAN.json',dict(status='FIXED_SAVED_SOURCES',parent=D.S.PARENT,cases=cases,
        selection=bind(OUT/'SAVED_PLAN.json'),census=bind(OUT/'SAVED_SCOPE.json'),maximum_source_cases=2,
        maximum_model_loads=2,maximum_primary_PGD=40,no_source_replacement=True,environment_calls=0,TRAIN=False,
        new_scan_cost='All extra program receiver F/B and validation charged; no assumption PGD equality means cost equality.',
        old_equivalence='R42 uses excluded eligible anchor; R71 races multiple paths; R82 constructs one normal-relative20. This actual-first-conditioned group ALT10 has no previously executed local check.',
        sources={n:bind(C.ROOT/n) for n in ('first_response_retreat_program.py','first_response_retreat_core.py','first_response_retreat_regions.py')},
        model_F=0,model_B=0,PGD=0,seconds=time.perf_counter()-began,utc=C.utc()))
    review=C.ROOT/'analysis/R79_R82_CONCENTRATED_REVIEW'
    with C.lock(C.ROOT/'WORKER_DISPATCH.lock'),C.lock(C.ROOT/'WORKER.lock'):
        state=C.read(C.ROOT/'STATE.json');assert state['candidate']=='R82_PUBLIC_NAVIGATION_RETREAT_REGION' and not state['experimental_worker_running'] and not (C.ROOT/'STOP.json').exists()
        C.atomic(review/'EXECUTED_ACTION_RECEIPT.json',dict(status='SAVED108_AND_NEW_SOURCE_SYNTHETIC_DISPATCH_EXECUTED',facts=bind(review/'COMPLETE_FOUR_FACTS.json'),
            interpretation=bind(review/'ROOT_REVIEW.md'),census=bind(OUT/'SAVED_SCOPE.json'),test=bind(OUT/'SCOPE_TEST.json'),
            model_queries=0,environment_calls=0,next_action='VALIDATE_SAVED_READER_THEN_FIXED2_ACTUAL_NATIVE_CHECK',utc=C.utc()))
        C.update(goal_reached=False,concentrated_review_due=False,valid_new_mechanisms_since_concentrated_review=0,
            last_concentrated_review=str(review/'ROOT_REVIEW.md'),concentrated_review_action_receipt=str(review/'EXECUTED_ACTION_RECEIPT.json'),
            next_action='VALIDATE_FIRST_RESPONSE_RETREAT_READER_THEN_FIXED2_NATIVE_CHECK',research_stage='TECHNICAL_VALIDATION')
    print('FIRST_RESPONSE_FIXED2_PLAN_BOUND',[(c['task']['system'],c['actual_t']) for c in cases],flush=True)
if __name__=='__main__':main()
