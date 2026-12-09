import hashlib,time
import context as C
import navigation_arrival_choice as S
OUT=C.ROOT/'diagnostics/NAVIGATION_ARRIVAL_CHOICE'
def bind(p):return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def main():
    with C.lock(C.ROOT/'WORKER.lock'):
        state=C.read(C.ROOT/'STATE.json');assert not state.get('experimental_worker_running') and not (C.ROOT/'STOP.json').exists()
        assert not (OUT/'PROMOTION_DECISION.json').exists();r=C.read(OUT/'TECHNICAL_RECEIPT.json')
        assert r['status']=='PASS_FORWARD_BOUND_SAVED_LEGAL_CHOICES' and r['cases']==2 and r['costs']['victim_F_calls']==6 and r['new_primary_PGD']==r['new_B']==r['environment_queries']==0
        assert all(x['actual_saved_response_selection_changed'] and x['goal_count_reduction']==1 for x in r['results'])
        assert all(C.read(OUT/n)['status']=='PASS' for n in ('SCOPE_TEST.json','POSITIVE_DISPATCH_TEST.json'))
        C.atomic(OUT/'PROMOTION_DECISION.json',dict(status='PROMOTE_SUBSTANTIVE_NAV_ACTUAL_ARRIVAL_CHOICE_FOR_COMPLETE594',parent=S.PARENT,
            reason='Complete R59 exposed a realized but unselected lower-arrival response gap; the single final-choice factor changes both fixed actual legal-response selections. Full synthetic production branches preserve original constructs and zero extra queries, including a changed-delivery branch in both systems.',
            actual_fixed=[dict(system=x['task']['system'],t=x['t'],counts=x['candidate_goal_counts'],parent_choice=x['parent_chosen'],new_choice=x['chosen']) for x in r['results']],
            limitations=['Two selected implementation witnesses are not an efficacy estimate','Goal-count algebra is immediate, not true unselected continuation G','R59 already includes five paired G regressions despite immediate denial at changed same states','No guarantee of win improvement and no MAIN pruning'],
            evidence={n:bind(OUT/n) for n in ('HYPOTHESIS_CARD.json','CASE_PLAN.json','SCOPE_TEST.json','POSITIVE_DISPATCH_TEST.json','TECHNICAL_RECEIPT.json')},
            MAIN=594,TRAIN=False,goal_reached=False,new_model_calls=0,new_environment_calls=0,utc=C.utc()))
        C.update(research_stage='FREEZING',next_action='FREEZE_NAVIGATION_ARRIVAL_CHOICE_AFTER_FORMAL_AND_SAVED_READER_CHECKS_THEN_ORIGINAL594')
        print('NAV_ARRIVAL_CHOICE_PROMOTED_FOR_FULL_EVALUATION_NOT_SUCCESS')
if __name__=='__main__':main()
