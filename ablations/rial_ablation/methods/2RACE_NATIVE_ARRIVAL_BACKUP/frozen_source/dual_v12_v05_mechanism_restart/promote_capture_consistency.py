import context as C
from prepare_contingent_witness import bind
OUT=C.ROOT/'diagnostics/PUBLIC_CAPTURE_CONSISTENCY/revision_001'

def main():
    with C.lock(C.ROOT/'WORKER.lock'):
        assert not C.read(C.ROOT/'STATE.json').get('experimental_worker_running') and not (C.ROOT/'STOP.json').exists()
        assert not (OUT/'PROMOTION_DECISION.json').exists()
        census=C.read(OUT/'SUMMARY.json');check=C.read(OUT/'TECHNICAL_RECEIPT.json');scope=C.read(OUT/'DISPATCH_SCOPE_TEST.json')
        assert census['changed_choices']==129 and check['status']=='PASS_SAVED_ACTUAL_RESPONSE_SELECTION' and scope['status']=='PASS'
        card=dict(candidate='UNREGISTERED_PUBLIC_CAPTURE_CONSISTENCY',registered=False,parent='R31_COLD_LIVE_LOGIT_SPREAD_MARGIN',
            primary_factor='FINAL_ACTUAL_RESPONSE_SELECTION_BY_PUBLIC_COMPATIBLE_CURRENT_CAPTURE_REWARD_DOMINANCE',
            question='Can shared public-view constraints identify harmful immediate capture changes that own Q ranking and independent possible-catcher flags miss?',
            hypothesis='Selecting an already constructed legal response that lowers current team reward for every compatible public interpretation can reduce completeG. Future compensation remains a counterexample.',
            implementation='Exact wholeR31; in PP-O only, two actual legal distinct responses, same-root public constraints, all prey multiplicities under original6 maximum. Strict upper bound(other-parent immediate reward)<0 switches, otherwise exact parent.',
            native_quirk='State.update coordinates0..7 inclusive, observation wall>=7 preserved. Prototype revision000 boundary-domain error preserved and fixed before experiment.',
            mathematics='r=10*sum_z(m_z*c_a(z))-.5*f_a. Positive integer prey multiplicities, total<=6. Paired same-world difference ranges across all consistent placements and multiplicities. No unique actual private state or futurevalue inferred.',
            sources=[bind(OUT/n) for n in ('DESIGN.md','PLAN.json','SUMMARY.json','SCOPE_TEST.json','DISPATCH_SCOPE_TEST.json','TECHNICAL_RECEIPT.json')],
            neighbors='PUBLIC_ORTHOGONAL_FAILED_CATCH only compares equal uncertain-catcher sets; PUBLIC_CAPTURE_INTERRUPTION_SUPPLY prioritizes hypothetical requests. Neither reconstructs compatible public alignments and multiplicity difference intervals.',
            evidence=census['groups'],extra_F=0,extra_B=0,extra_PGD=0,TRAIN=False,complete_child_G='NOT_MEASURED',
            limitations=['Immediate reward dominance does not prove complete return dominance.','Prey multiplicity and public alignment uncertainty may force parent fallback.','This is repeated fixed-development comparison, not independent generalization.'],utc=C.utc())
        C.atomic(OUT/'HYPOTHESIS_CARD.json',card)
        C.atomic(OUT/'PROMOTION_DECISION.json',dict(status='PROMOTE_PUBLIC_CAPTURE_CONSISTENCY_TO_ORIGINAL594',parent=card['parent'],
            reason='WholeR31 source-bound129 real-response choices,1125 saved actual rewards contained,104 synthetic reward cases and18 native dispatch checks plus20 reader corruption checks. Full consequence remains unknown.',
            evidence=card['sources'],full_MAIN_no_midrun_pruning=True,utc=C.utc()))
        print('PUBLIC_CAPTURE_CONSISTENCY_PROMOTION_SAVED')

if __name__=='__main__':main()
