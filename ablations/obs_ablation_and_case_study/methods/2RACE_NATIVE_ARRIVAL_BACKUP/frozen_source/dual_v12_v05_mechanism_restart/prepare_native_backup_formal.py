import ast,hashlib,re
import context as C
OUT=C.ROOT/'diagnostics/NATIVE_ARRIVAL_BACKUP'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    numbers=[int(re.match(r'R(\d+)',p.name)[1]) for p in (C.ROOT/'candidates').iterdir() if p.is_dir() and re.match(r'R\d+',p.name)]
    latest=max(numbers);state=C.read(C.ROOT/'STATE.json');parent='R100_PAID_EFFECT_COST_CONSISTENCY'
    assert latest==100 and state['candidate']==parent and state['completed']==594 and not state['experimental_worker_running'] and not (C.ROOT/'STOP.json').exists()
    assert C.read(C.ROOT/'candidates'/parent/'executions/execution_000.json')['status']=='COMPLETE'
    assert C.read(C.ROOT/'analysis'/parent/'NATIVE_EXECUTION_AUDIT.json')['status']=='PASS'
    name=f'R{latest+1}_NATIVE_ARRIVAL_BACKUP';paid=C.read(OUT/'TECHNICAL_RECEIPT.json');test=C.read(OUT/'READBACK_TEST.json')
    assert paid['status']=='PASS_TWO_FIXED_PRODUCTION_CALLS' and all(c['selection_changed'] and c['delivery_changed'] for c in paid['cases']) and test['status']=='PASS'
    for record in (test,C.read(OUT/'CASE_PLAN.json'),C.read(OUT/'PROGRAM_TEST.json')):
        for n,h in record['sources'].items():assert sha(C.ROOT/n)==h
    source=C.ROOT/'nav_native_backup_program.py';dest=C.ROOT/'nav_native_backup_candidate.py';assert not dest.exists()
    old=source.read_text('utf-8');formal=old.replace("PROPOSAL='UNREGISTERED_NATIVE_ARRIVAL_BACKUP'",f"PROPOSAL='{name}'");assert formal!=old;ast.parse(formal);C.atomic_bytes(dest,formal.encode('utf-8'))
    C.atomic(OUT/'FORMAL_IDENTITY_BINDING.json',dict(candidate=name,parent=parent,latest_before_registration=latest,prototype_sha256=sha(source),formal_sha256=sha(dest),difference='PROPOSAL identity only; two paid complete-construction checks and saved audit bind exact prototype.'))
    C.atomic(OUT/'PROMOTION_DECISION.json',dict(status='PROMOTE_NATIVE_ARRIVAL_BACKUP_ORIGINAL594',candidate=name,direct_parent=parent,fixed_reference='R84_FIRST_RESPONSE_DOMINANCE_PROGRAM',
        evidence='R67 already-measured342 pairs:25 backup changes,23 distinct new changes vs same-world ideal. R100 Nav108 saved exact-source/input Q:217 complete feedback pairs,12 changes,11 backup-only. First source-order backup-only root per system passes actual production: both constructions/gate/Q/geometry/RNG/parameters preserved, real env+full delivery changed, history advanced once. 34 saved-packet/reference-frame/corruption tests PASS.',
        costs=paid['costs'],additional_reference_F_fixed2=10,environment_calls=0,TRAIN='NOT_RUN',registered=False,
        limitation='No next attack in reference and ideal arrival tail remain approximations. Saved/production choice changes do not imply full-G improvement. Offline Q cache not deployed; no test identity, G, WIN or final bin in policy.',utc=C.utc()))
    parameters=dict(primary_PGD=20,primary_step_size=.1,L2=1.,extra_reference_F_per_eligible_Nav_step_max=6,extra_reference_B=0,
        constructor='Whole frozen R100/R84 Nav constructions unchanged at identical complete public input/history',
        selection='Nav only: exact complete next public images; one native greedy no-next-attack response then ideal finite arrival tail. Strict same-world reward-shape advantage, immediate arrival no greater than parent; otherwise exact parent.',
        score='c(c+1)-3 + 9(L-1)-2[e_(1)+2e_(2)+3e_(3)]; e=sorted(min(d_after_native,L-1)); L=H-t',
        history='Original R84 public support advances once after final actual delivery. Occupancy join only from current public views.',
        fallback='NonNav, closed gate, single/merged/illegal pair, last step, ambiguous full next input, immediate guard, exact tie or nonstrict advantage retain parent.',
        deployment='One declared R100 descendant. No source-task/model/q/bin/G lookup. Diagnostic Q cache not deployed.',
        reference_continuation='ONE_NATIVE_GREEDY_STEP_NO_NEXT_ATTACK_THEN_IDEAL_ARRIVAL',TRAIN='NOT_RUN',whole_policy_costs_may_differ=True,no_main_pruning=True,goal_revision='USER_GOAL_OBS12_RIAL11_20261026')
    C.atomic(OUT/'FORMAL_PARAMETERS.json',parameters)
    C.atomic(OUT/'HYPOTHESIS_CARD.json',dict(candidate=name,registered=False,parent=parent,fixed_reference='R84_FIRST_RESPONSE_DOMINANCE_PROGRAM',key_reference='R83_FIRST_RESPONSE_RETREAT_PROGRAM',
        question='Can one actual native-feedback reference correct ideal-arrival ranking of already realized responses and improve complete policy G?',
        evidence='PLAN.md; R100 ROOT_REFLECTION.md; SAVED_CHECK.json; INFORMATION_INCREMENT.json; CURRENT_PARENT_SAVED_CHECK.json; TECHNICAL_RECEIPT.json; READBACK_TEST.json',
        nearest='R63/R67 only next arrival count; R99 ideal tail immediately after current response. This uses bounded native feedback for remaining coupled arrival cost; R87 finite traffic feedback is related, not claimed novel.',
        permissions='Public causal history, complete current observations, two actual legal responses and <=6 native queries on uniquely derivable next public inputs; no private state, actual future, environment API or training.',
        falsification='Native correction produces no MAIN G benefit or regresses; actual later attacks/recovery contradict declared continuation; ambiguity suppresses useful choices.',parameters=parameters,utc=C.utc()))
    C.update(proposed_candidate=name,research_stage='PREPARING_FROZEN_CANDIDATE',goal_reached=False,active_diagnostic=str(OUT),current_reflection=str(C.ROOT/'analysis'/parent/'ROOT_REFLECTION.md'),
        pending_mechanism=dict(name='NATIVE_ARRIVAL_BACKUP',registered=False,frozen=False,parent=parent),next_action='BUILD_FINITE_NATIVE_BACKUP_RUNNER_THEN_FREEZE_ORIGINAL594')
    print('FORMAL_IDENTITY_BOUND_NOT_FROZEN',name,flush=True)

if __name__=='__main__':main()
