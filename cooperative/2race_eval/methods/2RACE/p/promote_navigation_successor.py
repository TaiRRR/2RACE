import ast,hashlib
import context as C
import navigation_successor_candidate as S
import navigation_successor_readback as R
import public_navigation_successor_reader as P
from navigation_successor_main import NEW
OUT=C.ROOT/'diagnostics/PUBLIC_NAVIGATION_SUCCESSOR'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def same_function(a,b,name):
    f=lambda p:next(n for n in ast.parse(p.read_text('utf-8')).body if isinstance(n,ast.FunctionDef) and n.name==name)
    return ast.dump(f(a),include_attributes=False)==ast.dump(f(b),include_attributes=False)
def main():
    with C.lock(C.ROOT/'WORKER.lock'):
        st=C.read(C.ROOT/'STATE.json');assert not st.get('experimental_worker_running') and not (C.ROOT/'STOP.json').exists()
        assert not (OUT/'PROMOTION_DECISION.json').exists()
        technical=C.read(OUT/'TECHNICAL_RECEIPT.json');assert technical['cases']==2 and technical['changed_choices']==1 and technical['costs']['victim_F_calls']==18
        for n,h in technical['sources'].items():assert sha(C.ROOT/n)==h
        for name in ('PRODUCTION_SCOPE_TEST.json','REGISTERED_SCOPE/PRODUCTION_SCOPE_TEST.json','PROTOTYPE_READER_TEST.json','READER_BRANCH_TEST.json'):
            v=C.read(OUT/name);assert v['status'].startswith('PASS')
            assert all(sha(C.ROOT/n)==h for n,h in v['sources'].items())
        assert R.validate_row is P.validate_row and R.S is S
        assert S.PARENT=='R62_PUBLIC_NAVIGATION_MEMORY_CHOICE' and S.BASE_PARENT=='R60_NAVIGATION_ARRIVAL_CHOICE'
        assert same_function(C.ROOT/'navigation_memory_candidate.py',C.ROOT/'navigation_successor_candidate.py','choose')
        prototype=(C.ROOT/'public_navigation_successor_control.py').read_text('utf-8')
        assert (C.ROOT/'navigation_successor_candidate.py').read_text('utf-8')==prototype.replace("PROPOSAL='UNREGISTERED_PUBLIC_NAVIGATION_SUCCESSOR_CONTROL'","PROPOSAL='R63_PUBLIC_NAVIGATION_SUCCESSOR_CONTROL'")
        for n in NEW:ast.parse((C.ROOT/n).read_text('utf-8'))
        C.atomic(OUT/'READBACK_ADAPTER_TEST.json',dict(status='PASS',reader_sha256=sha(C.ROOT/'navigation_successor_readback.py'),
            actual_saved_packet_checks=C.read(OUT/'PROTOTYPE_READER_TEST.json')['checks'],branches=C.read(OUT/'READER_BRANCH_TEST.json'),
            identity='Formal candidate differs from tested prototype only by proposal ID; identical parent choose AST; MAIN reader imports this formal source and the checked saved-data validator.',
            actual_executed_Q_replayed_from_records_only=True,new_model_F=0,new_environment=0,utc=C.utc()))
        C.atomic(OUT/'HYPOTHESIS_CARD.json',dict(candidate=S.PROPOSAL,parent=S.PARENT,registered=False,
            problem='R62 improved complete Nav G but still has5 regressions vs R60; distance is not actual next victim feedback. Current state/cache equality is insufficient for history-aware comparisons.',
            fact='R62 complete594 OBS14/RIAL6; direct-parent paired27better562same5worse, no dual12. Two fixed actual native references: OBS changes existing response choice0->1, next arrival2/1; RIAL2/2 exact parent0. No counterfactual G.',
            hypothesis='When public-history support is singleton, candidate-conditioned complete next input and one native greedy no-attack response can distinguish consequences missed by the distance score. A short declared continuation may prevent immediately repaired diversions; it can also disagree with the later attacked trajectory and worsen G.',
            primary_factor='After R62 final score on actual child history, use native no-next-attack feedback only when current arrivals tie, support singleton, two legal actual responses and at least2 transitions remain. Minimize predicted second-step arrivals; exact ties actual R62.',
            input='Only allowed current/past public physical observations, actual past delivered environment actions, current paid actual legal responses/outbound payloads, known original Nav definitions, native reference Q and actual t.',
            output='One existing legal candidate only. Virtual complete successor observations never delivered. No direct action edit, private state, future draws, reward/baseline/evaluator features.',
            equations='b_t=public observation filter of propagation(b_{t-1},delivered a_{t-1}). Singleton xhat_t only. For candidate c: xhat_next=T(xhat_t,a_c); v_c=render(xhat_next) with actual outgoing payload_c; a_next=argmax native_Q(v_c) decoded by env action modulo5; score_c=number at stationary goal after T(xhat_next,a_next). Current arrival inequality preserves R62; minimum score wins; exact tie R62.',
            deployment='No TRAIN. Original request geometry/slots/seeds/primary20/.1, native t/cache/joint/payload/FP32, q/phi, fulltail and samplelock retained. Complete wholeR62 behavior copied as source, not per-system stitched.',
            costs='At most6 extra native reference F per eligible decision, zero extra B/PGD. Observed support propagation/table work inherited and metered; new analytic advances and inclusive scoring time recorded. All MAIN/technical/loading/failure cost retained.',
            nearest='N09/R11 static physical relay; learned PUBLIC_DYNAMICS_RELAY; traffic PUBLIC_MOTION_TAIL and PUBLIC_SUCCESSOR_* kept as prior negatives/drafts. New domain-specific difference is public-history singleton Nav dynamics plus native feedback, not first lookahead.',
            literature=dict(url='https://stuff.mit.edu/~dimitrib/Multiagent_Rollout.pdf',read='section1 and1.1 equations1.1-1.3',
                use='Declared continuation scoring structure only; true base attack-policy cost-to-go is unavailable and truncated native continuation differs, so policy-improvement theorem does not apply; author code not read.'),
            validation=dict(pure_native_observation_cases=2700,synthetic_choice_checks=4,synthetic_production_checks=12,formal_identity_checks=12,
                paid_packet_reader_checks=20,nonNav_and_closed_saved_cases=3,first_OBS_closed='NOT_LOCATED_IN_FIXED_FIRST_EPISODE',
                synthetic_failure='PRODUCTION_FAILURE_000 retained, fixture-only injected single-to-two correction, repaired before freeze,0 real model/env'),
            evaluation='Original594 including180, OBS270/RIAL324; all8 cached baselines and full30; no pruning/no extra samples; complete nativeG strict bins unchanged. Dual12 evaluator only; fixed repeated development evidence, not independent generalization.',utc=C.utc()))
        C.atomic(OUT/'PROMOTION_DECISION.json',dict(status='PROMOTE_NATIVE_SUCCESSOR_CONTROL_FOR_COMPLETE594',direct_parent=S.PARENT,
            reason='Substantive real native-reference choice effect in OBS; RIAL neutral retained; production and saved-reader checks source-bound. Technical qualification does not predict fullG improvement.',
            next_action='FREEZE_THEN_COMPLETE_ORIGINAL594_NO_PRUNING',MAIN=594,TRAIN=False,goal_reached=False,utc=C.utc()))
        C.update(research_stage='READY_TO_FREEZE',next_action='FREEZE_SOURCE_BOUND_NAVIGATION_SUCCESSOR_CONTROL_THEN_ORIGINAL594',
            pending_mechanism=dict(name='PUBLIC_NAVIGATION_SUCCESSOR_CONTROL',registered=False,direct_parent=S.PARENT),goal_reached=False)
        print('SUCCESSOR_CONTROL_SOURCE_BOUND_READY_FOR_FREEZE_AND_FULL594')
if __name__=='__main__':main()
