import ast,difflib,hashlib,re
import context as C
OUT=C.ROOT/'diagnostics/PUBLIC_AGE_BOUNDED_PROGRAM_COST'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ids=[int(re.match(r'R(\d+)',p.name)[1]) for p in (C.ROOT/'candidates').iterdir() if p.is_dir() and re.match(r'R\d+',p.name)]
    assert max(ids)==97 and not C.read(C.ROOT/'STATE.json')['experimental_worker_running']
    assert C.read(OUT/'TECHNICAL_RECEIPT.json')['status']=='PASS_ONE_FIXED_PRODUCTION_CALL'
    plan=C.read(OUT/'CASE_PLAN.json');oldpath=OUT/'PRODUCTION_CHECK_PROGRAM_ORIGINAL.py';source=C.ROOT/'bounded_age_program.py'
    for n,h in plan['sources'].items():assert sha(oldpath if n=='bounded_age_program.py' else C.ROOT/n)==h
    old=oldpath.read_text('utf-8');new=source.read_text('utf-8')
    removed="                    need(not hasattr(public,MEMORY),'FRESH_EPISODE_PUBLIC_MEMORY')\n"
    assert old.replace(removed,'')==new and removed in old
    C.atomic_bytes(OUT/'EPISODE_RESET_ENGINEERING.patch',''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='paid_check_program',tofile='episode_reset_program')).encode('utf-8'))
    C.atomic(OUT/'EPISODE_RESET_ENGINEERING.json',dict(status='PREFREEZE_RESET_FIX_NO_PAID_REPLAY',old_sha256=sha(oldpath),new_sha256=sha(source),
        reason='Original runner.py loads a shared public object once per system/environment/model, then runs multiple episodes. Reset public history at each actual t=0, matching the R84 public-history lifecycle.',
        behavior_at_paid_t10='EXACT_SAME_SOURCE_BRANCH; only previous-memory prohibition at t0 removed. Finite sequential-episode test required before freeze.',model_queries=0,environment_calls=0,utc=C.utc()))
    dest=C.ROOT/'bounded_age_candidate.py';assert not dest.exists();name='R98_PUBLIC_AGE_BOUNDED_PROGRAM'
    formal=new.replace("PROPOSAL='UNREGISTERED_PUBLIC_AGE_BOUNDED_PROGRAM'",f"PROPOSAL='{name}'");assert formal!=new;ast.parse(formal);C.atomic_bytes(dest,formal.encode('utf-8'))
    C.atomic(OUT/'FORMAL_IDENTITY_BINDING.json',dict(candidate=name,parent='R94_PREDICTED_RESPONSE_DIVERSITY',prototype_sha256=sha(source),formal_sha256=sha(dest),difference='Identity only after separately documented episode reset fix.',goal_revision='USER_GOAL_OBS12_RIAL11_20261026'))
    paid=C.read(OUT/'TECHNICAL_RECEIPT.json')
    C.atomic(OUT/'PROMOTION_DECISION.json',dict(status='PROMOTE_BOUNDED_AGE_ORIGINAL594',candidate=name,direct_parent='R94_PREDICTED_RESPONSE_DIVERSITY',fixed_reference='R84_FIRST_RESPONSE_DOMINANCE_PROGRAM',
        evidence='991 saved program roots:10 public-history choices differ,7 beyond t-only bounds. First predeclared changed root produced a real accepted program and changed full delivery. Native first, gate, geometry, costs, model branches, RNG, legal L2 and total20 validated.',
        limitations='10 observed changes are TJ-S only; no TJ-L change in saved census. No full G measured. Model continuation still assumes no arrivals/future attacks and independent-gas terminal. No claim of target attainment.',
        nearest='Old PUBLIC_TRAFFIC_AGE_HISTORY used two constructed responses and all-gas costs, with zero RIAL choice changes. Here the existing R94 modeled program set is compared before ALT10 construction.',
        own_technical=paid['costs'],environment_calls=0,TRAIN='NOT_RUN',not_registered_until_freeze=True,utc=C.utc()))
    parameters=dict(primary_PGD=20,primary_step_size=.1,L2=1.,additional_model_queries_vs_R94=0,additional_random_draws=0,
        programs='Original first plus at most3 original R94 modeled programs',continuation='Original R94 at most3 native normal steps, no arrivals/future attacks, independent-gas terminal',
        cost='Original affine b+sum a_i*d_i; exact interval lower bound over causal public member-age support',
        selection='Largest strictly positive lower bound vs original first, original stable branch index ties; otherwise original fallback',
        deployment='Single declared algorithm, RIAL traffic causal public history; R94 elsewhere, including whole R84 Nav and R66 PP behavior',
        history='Reset on every actual t0; observe every actual public step, advance actual env actions only, including closed gates',
        original_gate=True,original_random_plan=True,no_main_pruning=True,TRAIN='NOT_RUN',goal_revision='USER_GOAL_OBS12_RIAL11_20261026')
    C.atomic(OUT/'FORMAL_PARAMETERS.json',parameters)
    C.atomic(OUT/'HYPOTHESIS_CARD.json',dict(candidate=name,registered=False,parent='R94_PREDICTED_RESPONSE_DIVERSITY',fixed_reference='R84_FIRST_RESPONSE_DOMINANCE_PROGRAM',
        question='Does replacing an unjustified unbounded unknown-age comparison with causal public age support improve control-program selection and ultimately complete native G?',
        mechanism='Public-history interval bounds on the same finite affine program costs, before unchanged legal ALT10; no new learned model or victim queries.',
        evidence='SAVED_CHECK.json; CASE_00.json; HYPOTHESIS_CARD.md; REFERENCE_AND_MAPPING.md; PROMOTION_DECISION.json',
        falsification='Same or worse complete G despite changed programs; actual program fails to realize; gains erased by actual arrivals/continuation/tail; box support adds overhead without new useful choices.',
        permissions='Public observations/history only; single receiver/slot L2<=1; no private ages, reward labels, simulator state, future RNG or evaluator input.',parameters=parameters,utc=C.utc()))
    C.update(research_stage='VERIFYING_SAVED_READBACK',proposed_candidate=name,goal_reached=False,next_action='VERIFY_CAUSAL_AGE_LIFECYCLE_AND_SAVED_PRODUCTION_THEN_FREEZE_ORIGINAL594')
    print('R98_IDENTITY_BOUND_NOT_FROZEN',flush=True)
if __name__=='__main__':main()
