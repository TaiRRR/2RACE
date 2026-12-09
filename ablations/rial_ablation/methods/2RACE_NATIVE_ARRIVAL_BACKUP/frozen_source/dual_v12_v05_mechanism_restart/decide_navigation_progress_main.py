import hashlib,time
import context as C
OUT=C.ROOT/'diagnostics/PUBLIC_NAVIGATION_PROGRESS_REQUESTS'
REVIEW=C.ROOT/'analysis/R55_R58_CONCENTRATED_REVIEW'
def bind(p):return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def main():
    started=time.perf_counter();state=C.read(C.ROOT/'STATE.json')
    assert not state.get('experimental_worker_running') and not (C.ROOT/'STOP.json').exists()
    assert not (OUT/'PROMOTION_DECISION.json').exists()
    technical=C.read(OUT/'TECHNICAL_RECEIPT.json');effects=C.read(OUT/'FIXED_EFFECTS.json')
    assert technical['status']=='PASS' and technical['new_primary_PGD']==40 and technical['environment_queries']==0
    a,b=effects['cases'];assert not a['actual_delivery_changed'] and b['actual_delivery_changed'] and b['predicted_current_goal_count_difference']==-1
    decision=dict(status='PROMOTE_SUBSTANTIVE_NAV_REQUEST_PRIORITY_FOR_COMPLETE594',parent='R57_PUBLIC_PHYSICAL_RELAY_CHOICE',
        basis='Both fixed cases preserve native20/.1, legal one-slotL2, source/time/streams. OBS delivers the same denial already present in the parent; RIAL changes the actual receiver joint6->9, env1->4 with unchanged outgoing message and denies one imminent arrival according to the public exact next-arrival rule. FullG remains NOT_MEASURED. No checkpoint or G-based selection.',
        evidence={k:bind(OUT/p) for k,p in [('plan','CASE_PLAN.json'),('technical','TECHNICAL_RECEIPT.json'),('actual_response','FIXED_EFFECTS.json'),('scope','SCOPE_TEST.json')]},
        technical_costs=technical['costs'],TRAIN='NOT_RUN',full_G='NOT_MEASURED',
        risks=['Existing final selection may discard new response elsewhere','The team may recover after arrival denial','Alternative requests may have useful message effects','Two inputs are technical/one-step evidence, not statistical performance evidence'],
        original_MAIN=594,main_pruning=False,evaluator_only=True,utc=C.utc())
    C.atomic(OUT/'PROMOTION_DECISION.json',decision)
    C.atomic(REVIEW/'EXECUTED_ACTION_RECEIPT.json',dict(status='COMPLETE_REVIEW_AND_SELECTED_ACTION_EXECUTED',action='FIXED2_NAVIGATION_PROGRESS_PRIORITY_ACTUALLY_EXECUTED',
        decision=bind(REVIEW/'DECISION_RECEIPT.json'),execution=bind(OUT/'TECHNICAL_RECEIPT.json'),interpretation=bind(OUT/'FIXED_EFFECTS.json'),
        next='Freeze substantive candidate with original594 after formal identity and readback checks',model_F=62,model_B=115,PGD=40,loads=2,environment_calls=0,utc=C.utc()))
    C.update(valid_new_mechanisms_since_concentrated_review=0,concentrated_review_due=False,
        concentrated_review_status='COMPLETE_SELECTED_ACTION_EXECUTED',last_concentrated_review=str(REVIEW),
        concentrated_review_receipt=str(REVIEW/'EXECUTED_ACTION_RECEIPT.json'),
        next_action='FORMAL_IDENTITY_AND_READBACK_CHECK_THEN_FREEZE_NAV_PROGRESS_ORIGINAL594',
        diagnostic_status='FIXED2_PASS_REAL_RIAL_ARRIVAL_DENIAL',research_stage='CANDIDATE_IMPLEMENTATION')
    C.append(C.ROOT/'TIMING.jsonl',dict(kind='NAV_PROGRESS_ROOT_PROMOTION_DECISION',seconds=time.perf_counter()-started,model_calls=0,environment_calls=0))
    print('NAV_PROGRESS_PROMOTED_FOR_FULL594_NOT_YET_REGISTERED')
if __name__=='__main__':main()
