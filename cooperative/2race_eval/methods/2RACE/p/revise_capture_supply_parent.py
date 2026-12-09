import ast
import context as C
from prepare_capture_request_checks import OUT,sha

def put(name,text):
    p=C.ROOT/name;assert not p.exists(),name;ast.parse(text);p.write_text(text,encoding='utf-8')

def main():
    diag=OUT/'revision_001';diag.mkdir(exist_ok=True)
    assert not (diag/'PLAN.json').exists()
    old=(C.ROOT/'capture_request_priority.py').read_text('utf-8')
    new=old.replace('import cold_live_logit_spread_margin as parent','import capture_consistency_candidate as parent')
    new=new.replace("PROPOSAL='UNREGISTERED_PUBLIC_CAPTURE_REQUEST_PRIORITY'","PROPOSAL='UNREGISTERED_PUBLIC_CAPTURE_CONSISTENCY_SUPPLY'")
    new=new.replace("FIELD='capture_request_priority'","FIELD='capture_consistency_supply'")
    new=new.replace("SCHEMA='PUBLIC_COMPATIBLE_CAPTURE_REQUEST_PRIORITY_NATIVE_V1'","SCHEMA='PUBLIC_COMPATIBLE_CAPTURE_SUPPLY_R65_V1'")
    new=new.replace("SCOPE='_capture_request_priority_scope'","SCOPE='_capture_consistency_supply_scope'")
    new=new.replace('_capture_request_previous_','_capture_supply_previous_')
    new=new.replace('capture_request_','capture_supply_')
    new=new.replace('public_capture_supply_priority','public_capture_request_priority')

    new=new.replace('Whole R31 draft:','Whole R65 draft:')
    put('capture_consistency_supply.py',new)
    test=(C.ROOT/'test_capture_request_priority.py').read_text('utf-8')
    test=test.replace('import capture_request_priority as S','import capture_consistency_supply as S')
    test=test.replace("OUT=C.ROOT/'diagnostics/PUBLIC_CAPTURE_REQUEST_PRIORITY'","OUT=C.ROOT/'diagnostics/PUBLIC_CAPTURE_REQUEST_PRIORITY/revision_001'")
    test=test.replace("'capture_request_priority.py'","'capture_consistency_supply.py'")
    test=test.replace("'test_capture_request_priority.py'","'test_capture_consistency_supply.py'")
    test=test.replace("'capture_request_priority','install.<locals>.execute'","'capture_consistency_supply','install.<locals>.execute'")
    put('test_capture_consistency_supply.py',test)
    evidence=C.read(OUT/'R65_ARBITRATION_ON_PAID_RESPONSES.json')
    assert evidence['status']=='SAVED_FROZEN_SELECTOR_RECOMPUTATION'
    C.atomic(OUT/'REVISION_DECISION.json',dict(status='SUPERSEDES_R31_DRAFT_PROMOTION_BEFORE_ANY_FORMAL_REGISTRATION',
        original_promotion=str(OUT/'PROMOTION_DECISION.json'),preserved_original_draft='capture_request_priority.py',
        finding='Both first new catch target recipes actually hit. In both R31 examples the new response was not delivered; RIAL delivery changed only because the old alternative was removed and the old BASE became preferred. The intended adverse current-reward direction was not delivered.',
        saved_discriminator='Frozen R65 selection on the same already paid responses selects the new RIAL catch with strict current-reward dominance; OBS remains the old first response.',
        new_parent='R65_PUBLIC_CAPTURE_CONSISTENCY',new_primary_factor='ORIGINAL_ELIGIBLE_CAPTURE_REQUEST_SUPPLY_ONLY',
        why_parent='R65 has real RIAL wholeG evidence and a known adverse OBS tradeoff. Retain that whole frozen algorithm to test supply at the identified selection bottleneck. No claim its current reward guarantees fullG.',
        additional_real_model_budget=0,additional_PGD_budget=0,additional_environment_budget=0,
        validation='New actual native dispatch on synthetic networks plus saved-construction trace/source binding and actual frozen R65 selector on those paid legal responses. These are explicit compositional checks, not new whole production calls or new episodes.',
        utc=C.utc()))
    C.atomic(diag/'PLAN.json',dict(status='SOURCE_BOUND_COMPOSITION_NO_REPLAY',
        proposal='UNREGISTERED_PUBLIC_CAPTURE_CONSISTENCY_SUPPLY',parent='R65_PUBLIC_CAPTURE_CONSISTENCY',
        original_fixed_cases=str(OUT/'CASE_PLAN.json'),original_paid_receipt=str(OUT/'TECHNICAL_RECEIPT.json'),
        fixed_input_scope='Original R31 source-order inputs remain fixed; do not assert they are R65 trajectory states. R65 same-input behavior uses identical R31 constructions plus its frozen pure selector.',
        inherited_changes='Whole frozen R65 current-compatible response arbitration',new_factor='Original eligible request priority only',
        saved_construction_reuse='Earlier actual R31+priority calls have identical construction arguments, native traces, Q, RNG and legal resolution; only the already frozen query-free R65 post-selector is composed afterward.',
        additional_model_F=0,additional_model_B=0,additional_PGD=0,additional_loads=0,additional_environment_calls=0,
        sources={n:sha(C.ROOT/n) for n in ('capture_consistency_supply.py','public_capture_request_priority.py','capture_consistency_candidate.py','public_capture_consistency.py','test_capture_consistency_supply.py')},
        utc=C.utc()))
    C.update(active_engineering_task='PUBLIC_CAPTURE_CONSISTENCY_SUPPLY',active_diagnostic='PUBLIC_CAPTURE_REQUEST_PRIORITY/revision_001',
        diagnostic_status='R65_PARENT_COMPOSITION_SCOPE_PENDING',next_action='VERIFY_R65_SUPPLY_COMPOSITION_FROM_PAID_CONSTRUCTIONS_THEN_FREEZE_NEXT_FREE_IDENTITY',
        pending_mechanism=dict(name='PUBLIC_CAPTURE_CONSISTENCY_SUPPLY',parent='R65_PUBLIC_CAPTURE_CONSISTENCY',registered=False,frozen=False))
    print('R65_SUPPLY_DRAFT_CREATED_R31_DRAFT_PRESERVED_NO_NEW_REAL_CALLS')

if __name__=='__main__':main()
