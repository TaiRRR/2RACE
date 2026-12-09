import ast,hashlib,re
import context as C
OUT=C.ROOT/'diagnostics/PAID_EFFECT_COST_CONSISTENCY'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    numbers=[int(re.match(r'R(\d+)',p.name)[1]) for p in (C.ROOT/'candidates').iterdir() if p.is_dir() and re.match(r'R\d+',p.name)]
    latest=max(numbers);state=C.read(C.ROOT/'STATE.json')
    assert latest==99 and state['candidate']=='R99_REALIZED_ARRIVAL_VALUE_CHOICE' and not state['experimental_worker_running']
    assert C.read(C.ROOT/'candidates'/state['candidate']/'executions/execution_000.json')['status']=='COMPLETE'
    assert C.read(C.ROOT/'analysis'/state['candidate']/'NATIVE_EXECUTION_AUDIT.json')['status']=='PASS'
    name=f'R{latest+1}_PAID_EFFECT_COST_CONSISTENCY'
    paid=C.read(OUT/'TECHNICAL_RECEIPT.json');test=C.read(OUT/'READBACK_TEST.json')
    assert paid['status']=='PASS_TWO_FIXED_PRODUCTION_CALLS' and all(c['selection_changed'] and c['delivery_changed'] for c in paid['cases']) and test['status']=='PASS'
    for record in (test,C.read(OUT/'CASE_PLAN.json')):
        for n,h in record['sources'].items():assert sha(C.ROOT/n)==h
    source=C.ROOT/'paid_effect_program.py';dest=C.ROOT/'paid_effect_candidate.py';assert not dest.exists()
    old=source.read_text('utf-8');formal=old.replace("PROPOSAL='UNREGISTERED_PAID_EFFECT_COST_CONSISTENCY'",f"PROPOSAL='{name}'");assert formal!=old;ast.parse(formal);C.atomic_bytes(dest,formal.encode('utf-8'))
    C.atomic(OUT/'FORMAL_IDENTITY_BINDING.json',dict(candidate=name,parent='R98_PUBLIC_AGE_BOUNDED_PROGRAM',latest_before_registration=latest,prototype_sha256=sha(source),formal_sha256=sha(dest),difference='PROPOSAL identity only; both paid calls and saved audit bind exact prototype.'))
    C.atomic(OUT/'PROMOTION_DECISION.json',dict(status='PROMOTE_PAID_EFFECT_COST_ORIGINAL594',candidate=name,direct_parent='R98_PUBLIC_AGE_BOUNDED_PROGRAM',fixed_reference='R84_FIRST_RESPONSE_DOMINANCE_PROGRAM',
        evidence='Saved162 traffic episodes contain655 distinct legal pairs with existing paid models;287 pairs have complete model support and9 strict choices differ from original Q fallback. Two first source-order cases, one per traffic layout, changed actual legal environment/message delivery. Both constructor packets, gate, geometry, F/B/PGD, RNG, victim parameters and once-only public-history propagation passed.',
        limitation='The same already-paid no-arrival/no-future-attack model can still be wrong. Actual effect match establishes declared-model reuse only, not full G benefit. No additional roots, rollout, TRAIN or hypothetical true-G labels.',
        own_technical=paid['costs'],environment_calls=0,TRAIN='NOT_RUN',registered=False,utc=C.utc()))
    parameters=dict(primary_PGD=20,primary_step_size=.1,L2=1.,additional_model_query_operators=0,whole_policy_actual_FB_may_differ=True,
        constructor='Whole frozen R98 both actual constructions, supply and finite model calls unchanged at identical public input/history',
        selection='Only when both actual complete public effects exactly match already evaluated programs: strict other-minus-parent affine cost lower bound over same causal public age variables; otherwise exact parent',
        effect='All currently known member physical successors, all message labels and current collision count; declared no-arrival model only',
        history='Original R98 age support receives final actual actions before its one advance; no new private/history source',
        fallback='Exact parent for tie, incomplete model support, closed gate, single/merged/illegal pair or non-RIAL-traffic',
        deployment='One declared R98 descendant, retaining R84 Nav and R66 PP. No model/initial/bin/win-based routing.',TRAIN='NOT_RUN',no_main_pruning=True,goal_revision='USER_GOAL_OBS12_RIAL11_20261026')
    C.atomic(OUT/'FORMAL_PARAMETERS.json',parameters)
    C.atomic(OUT/'HYPOTHESIS_CARD.json',dict(candidate=name,registered=False,parent='R98_PUBLIC_AGE_BOUNDED_PROGRAM',fixed_reference='R84_FIRST_RESPONSE_DOMINANCE_PROGRAM',
        question='Does making actual-response Q fallback consistent with already paid public program cost improve complete native G?',
        evidence='HYPOTHESIS_CARD.md; ROOT_SELECTION.json; SAVED_CHECK.json; TECHNICAL_RECEIPT.json; READBACK_TEST.json',
        permissions='Current actual responses, original already-paid programs and causal public age support only; no private state, future RNG, G, evaluator, task identity or training labels',
        nearest='R87 adds feedback after same-physics realized responses; R89/R94 evaluate hypothetical programs before construction; R98 adds public age bounds; R23 modifies midpath support. This changes only final choice using already paid complete matching effects.',
        falsification='Model-consistent choices cause no fullG improvement or regress; real future arrivals, future attacks or relaxed terminal differ from declared continuation.',parameters=parameters,utc=C.utc()))
    C.update(proposed_candidate=name,research_stage='PREPARING_FROZEN_CANDIDATE',goal_reached=False,next_action='BUILD_FINITE_PAID_EFFECT_RUNNER_THEN_FREEZE_ORIGINAL594')
    print('FORMAL_IDENTITY_BOUND_NOT_FROZEN',name,flush=True)
if __name__=='__main__':main()
