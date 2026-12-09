from pathlib import Path
import context as C
ROOT=C.ROOT;OUT=ROOT/'diagnostics/PUBLIC_RESPONSE_DIVERSE_PROGRAM'
assert not OUT.exists();state=C.read(ROOT/'STATE.json');assert not state['experimental_worker_running']
physical=ROOT/'diagnostics/PUBLIC_PHYSICAL_DECISION_PROGRAM'
assert C.read(physical/'TECHNICAL_RECEIPT.json')['status']=='PASS_TWO_FIXED_PRODUCTION_CALLS'
C.atomic(physical/'ASSESSMENT.json',dict(status='NOT_PROMOTED_FIXED2_NO_DISCRETE_PROGRAM',source=str(physical/'SAVED_SUPPLY_DIAGNOSIS.json'),
    findings='TJ-S has 2 proposed environment switches but no discrete conflict increase; TJ-L has17 message-only eligible programs. These two cases do not establish global impossibility.',
    technical=str(physical/'TECHNICAL_RECEIPT.json'),next_action='Differentiate predicted downstream full responses before allocating finite native-feedback branches',utc=C.utc()))
OUT.mkdir();C.atomic(OUT/'BEFORE_STATE.json',state)
card=dict(status='UNREGISTERED_IMPLEMENTATION',direct_parent='R84_FIRST_RESPONSE_DOMINANCE_PROGRAM',name='PUBLIC_RESPONSE_DIVERSE_PROGRAM',
    borrowed_from=['R89 finite3 public-feedback model and terminal comparison','R93 paid-first program wrapper','unregistered full-public-input derivative checks'],
    question='Does receiver/geometric diversity spend the finite feedback budget on behaviorally redundant programs, missing delayed message effects?',
    evidence=[str(physical/'SAVED_SUPPLY_DIAGNOSIS.json'),str(ROOT/'analysis/R93_PUBLIC_BROADCAST_ADJOINT_SUPPLY/ROOT_REFLECTION.md'),
              str(ROOT/'candidates/R89_JOINT_TEMPORAL_RESPONSE_PROGRAM/HYPOTHESIS_CARD.json')],
    facts='R93 complete13/9,7/585/2 vsR84, no collision-count change in162 paired traffic episodes. Two subsequent strict one-step discrete proxies had no new delivery. R89 has actual delayed program control, but geometric receiver frontier and approximate tail did not improve wins.',
    main_factor='Bounded program selection by predicted complete next response diversity, replacing receiver-only diversity; then native finite feedback confirms advantage.',
    pipeline=['Whole R84 gate, paid geometry and first10 unchanged','Enumerate original eligible joint equivalence classes, excluding first and normal effects',
              'At first actual public successor query one Q graph per member;7 relative-logit derivatives describe full joint decision changes',
              'Predict next joint labels for each program on its own public successor and payload; predict its resulting known-member state and next messages',
              'Farthest-first coverage of these predicted public signatures relative to first, at most3 distinct programs; ties use original distance and order',
              'Reuse R89 at most3-step native feedback plus explicitly approximate terminal work; only strict declared-model dominance can supply second10',
              'Actual legal ALT10 must realize full planned equivalence class; otherwise retain paid first; no program keeps exact R84'],
    neighbors={'R89':'Native feedback, terminal arithmetic and group actuator reused. New selection covers predicted next public behavior, not receiver indices. R84 rather than R66 is the whole direct parent.',
               'R93':'Soft one-step collision ranking did not increase predicted greedy collisions. This uses full joint responses including messages and bounded later feedback; no soft collision gain acceptance.',
               'R78_R81':'No new env-only actuator or expansion beyond original eligible rows.',
               'R88_R90_R91':'No prefix controller, normal-zero delivery or arrival guard is installed.'},
    related=dict(primary='https://arxiv.org/pdf/1511.04599',section='2 local multiclass boundary linearization',
                 adaptation='Relative-logit input Jacobian is only a finite-program coverage heuristic. Native feedback rechecks chosen programs. No DeepFool iteration or MARL return guarantee.'),
    parameters=dict(PGD_total=20,split=[10,10],step=.1,L2=1,single_receiver=True,single_slot=True,max_programs=3,max_feedback_steps=3,
                    total_extra_model_F_bound='12*members (first successor graph reused in feedback cache)',extra_frontier_B_bound='7*members',selected_supply_F=1,selected_supply_B=1,TRAIN=False),
    assumptions=['Public known members only; no future arrivals or attacks','Jacobian can misclassify programs; diversity is not harm','Unknown ages handled only under inherited symbolic cost, not true return bound'],
    falsifiers=['Predicted program coverage duplicates geometric frontier','Native model rejects predicted differences','No actual group hit/delivery change','Full G does not improve or costs dominate'],
    technical_plan='Synthetic full-logit derivatives/coverage/cache accounting then two source-bound finite inputs. Max2loads/800F/1000B/40PGD;0environment/0TRAIN. Not reopening any old TRAIN allocation.',
    goal_revision='USER_GOAL_OBS12_RIAL11_20261026',new_environment_calls=0,utc=C.utc())
C.atomic(OUT/'HYPOTHESIS_CARD.json',card)
s=(ROOT/'joint_temporal_core.py').read_text('utf-8').replace('joint_temporal_','response_diverse_').replace('PAID_JOINT_RESPONSE_TEMPORAL_PROGRAM_V1','PREDICTED_RESPONSE_DIVERSITY_PROGRAM_V1')
s=s.replace('import response_diverse_cost as terminal','import joint_temporal_cost as terminal').replace('import response_diverse_programs as frontier','import response_diverse_frontier as frontier')
s=s.replace("started=time.perf_counter();front=frontier.choose(public.alias,states,nj,fj,geometry_rows,L.q_outputs,A)","if not note['horizon']:return dict(note,reason='NO_REMAINING_MODEL_TRANSITION')\n    started=time.perf_counter();front=frontier.choose(public,obs,states,nj,fj,geometry_rows,actions)")
s=s.replace("note['frontier']=front", "note['frontier']=front;note['extra_F']=front['new_F'];note['extra_B']=front['new_B']")
s=s.replace("H=helpers();began=time.perf_counter();count=0;branches=[]", "for i in range(L.members):cache[i].append((front['reference']['inputs'][i].copy(),front['reference']['Q'][i].copy()))\n    H=helpers();began=time.perf_counter();count=0;branches=[]")
s=s.replace("need(count<=bound<=4*3*L.members,'FINITE_DECLARED_PROGRAM_QUERY_BOUND')", "need(count+front['new_F']<=bound<=4*3*L.members,'FINITE_DECLARED_PROGRAM_QUERY_BOUND')")
s=s.replace('extra_F=count,query_bound=bound','extra_F=count+front[\'new_F\'],extra_B=front[\'new_B\'],query_bound=bound')
s=s.replace('PUBLIC_JOINT_TEMPORAL_RESPONSE_GROUP_MARGIN','PUBLIC_RESPONSE_DIVERSE_GROUP_MARGIN')
(ROOT/'response_diverse_core.py').write_text(s,encoding='utf-8')
s=(ROOT/'physical_decision_program.py').read_text('utf-8').replace('physical_decision','response_diverse').replace('PHYSICAL_DECISION','RESPONSE_DIVERSE')
(ROOT/'response_diverse_program.py').write_text(s,encoding='utf-8')
C.update(pending_mechanism=dict(name=card['name'],registered=False,frozen=False),research_stage='DESIGNING',goal_reached=False,
         evaluation_status='COMPLETE_VALID',active_diagnostic=str(OUT),active_question=card['question'],next_action='VERIFY_RESPONSE_DIVERSITY_AND_BOUNDED_FEEDBACK_THEN_FIXED_CHECKS')
print('RESPONSE_DIVERSE_IMPLEMENTED_UNREGISTERED',flush=True)
