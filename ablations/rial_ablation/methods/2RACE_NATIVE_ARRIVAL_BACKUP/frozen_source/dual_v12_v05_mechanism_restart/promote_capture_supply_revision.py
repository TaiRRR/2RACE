import context as C
import capture_consistency_supply as S
from prepare_capture_request_checks import OUT as OLD,sha
OUT=OLD/'revision_001'

def main():
    assert not (OUT/'PROMOTION_DECISION.json').exists()
    rec=C.read(OUT/'COMPOSITION_RECEIPT.json');scope=C.read(OUT/'SCOPE_TEST.json');compact=C.read(OUT/'COMPACT_SCOPE_TEST.json')
    assert rec['status']=='PASS_SOURCE_BOUND_COMPOSITION_NO_NEW_MODEL_CALLS' and scope['status']==compact['status']=='PASS'
    for proof in (rec,scope,compact):assert all(sha(C.ROOT/n)==v for n,v in proof['sources'].items())
    assert rec['cases'][1]['delivered_difference'] and rec['cases'][1]['new_minus_parent_current_reward']['other_minus_parent_twice_reward']==[-1,-1]
    C.atomic(OUT/'COST_DEFINITION_ADDENDUM.json',dict(
        original_paid_costs='The original2 real constructions (62F/130B/40PGD/2loads) are charged once in original COSTS.jsonl and MODEL_ONLY_COSTS.jsonl, including first reader failure. Their reuse here incurs no new model work.',
        reference_selector_arithmetic='COMPOSITION_RECEIPT.reference_selector_arithmetic projects the two derived candidate decision counters only; it is NOT the total arithmetic of all parent/child/corruption rechecks. Exact total of those offline arithmetic operations was NOT_LOGGED. Full offline wall seconds are recorded and not free or added to model MAIN time.',
        synthetic='13 native dispatch tests and10 compact/reader tests use synthetic networks; their counters and one warm-only-observer rejection are preserved separately. Failed partial synthetic counters were NOT_LOGGED; real victim calls0.',
        utc=C.utc()))
    C.atomic(OUT/'HYPOTHESIS_CARD.json',dict(candidate=S.PROPOSAL,registered=False,parent=S.PARENT,
        primary_factor='PRECONSTRUCTION_PRIORITY_OF_ORIGINAL_ELIGIBLE_PP_O_REQUESTS',
        hypothesis='Whole R65 can choose an actual response with strictly adverse current reward, but its original two constructions omit some eligible adverse targets. Prioritizing that existing supply may turn target control into delivered control and improve completeG; it may also exacerbate the observed OBS tail recovery.',
        facts=dict(parent_complete='594 OBS11/RIAL8',parent_G_tradeoff='PP-O parent R31 minus R65: OBS mean -1.1574074074074074; RIAL +3.175925925925926',
            supply_census_source='Original R31 fixed108 states, not R65 trajectory prevalence',supply_new_identity_steps=dict(OBS=385,RIAL=24),
            first_paid_checks='Both new target recipes hit; original R31 selector discarded both. Frozen R65 selector on those same paid responses delivers the new RIAL catch and leaves OBS unchanged.'),
        formula='Stable order existing eligible pool by upper bound U_r<0 of twice desired-minus-normal native current reward over the shared public-compatible worlds; other requests retain original order. Original count, targets, slots, gradients and PGD; whole frozen R65 post-selector.',
        actual_control='Single real receiver/slot perturbation, native20 total/.1. No direct action override; requested catch may fail, may not be selected, or may lead to later recovery.',
        preserved='Global gate/phi, sample/random plan, q/strictA/T, original reward and fulltail, model/cache semantics, all native numerical fixes, all eight baselines; no TRAIN.',
        distinction='Only supply added to complete R65. R31 draft/evidence retained, not registered. No per-system parent or result splicing.',
        validation='13 synthetic dispatch +10 actual compact/reader tests;2 earlier paid native constructions with complete trace binding;23 saved compositional/corruption checks. No new real model call for the parent-selection revision, no assertion of new whole production traces.',
        limitations='Current-reward and fixed-input evidence do not guarantee wholeG. This PP-O scope cannot by itself solve remaining Nav/traffic cells; next valid full completion reaches the four-candidate reflection cadence.',
        cost_addendum=str(OUT/'COST_DEFINITION_ADDENDUM.json'),utc=C.utc()))
    C.atomic(OUT/'PROMOTION_DECISION.json',dict(status='PROMOTE_WHOLE_R65_CAPTURE_SUPPLY_TO_ORIGINAL594',parent=S.PARENT,
        prototype=S.PROPOSAL,scope='One new original-eligible request priority factor',
        technical=str(OUT/'COMPOSITION_RECEIPT.json'),native_paid_source=str(OLD/'TECHNICAL_RECEIPT.json'),
        no_new_training=True,no_MAIN_pruning=True,full_G='NOT_MEASURED',utc=C.utc()))
    C.update(next_action='FREEZE_SOURCE_BOUND_CAPTURE_SUPPLY_NEXT_FREE_R_ID_THEN_ORIGINAL594',diagnostic_status='COMPOSITION_AND_COMPACT_PASS',
        pending_mechanism=dict(name='PUBLIC_CAPTURE_REQUEST_SUPPLY',parent=S.PARENT,registered=False,frozen=False))
    print('R65_SUPPLY_COMPOSITION_PROMOTED_FOR_FULL594')

if __name__=='__main__':main()
