import hashlib,time,traceback
from collections import Counter,defaultdict
import numpy as np
import context as C
import public_navigation_belief as S
from anchor_evidence import inputs,normal_signature,signature,equal,save_csv
from rial_eval.storage import write_trajectory
OUT=C.ROOT/'diagnostics/PUBLIC_NAVIGATION_BELIEF'
PARENT='R60_NAVIGATION_ARRIVAL_CHOICE'
NATIVE=C.ROOT.parent/'dual_v12_bin1215/sources/Q058_SUPPLEMENT_READY/engine/src/envs'
def bind(p):return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def main():
    start=time.perf_counter();assert not (OUT/'CENSUS_PLAN.json').exists()
    pure=C.read(OUT/'PURE_TEST.json');assert pure['status']=='PASS_FINITE_PUBLIC_SUPPORT_ARITHMETIC'
    assert all(bind(C.ROOT/n)['sha256']==h for n,h in pure['sources'].items())
    C.atomic(OUT/'HYPOTHESIS_CARD.json',dict(status='SAVED_DATA_PROSPECTIVE_NO_CANDIDATE_REGISTRATION',parent_for_opportunity=PARENT,
        observation='Complete R60 has no unselected lower-immediate-arrival response among eligible Nav pairs; OBS3 complete-G regressions persist and RIAL allNav cells remain nonwins. Immediate arrival alone does not describe earlier approach or team compensation.',
        hypothesis='A finite set of goal/position hypotheses consistent with public wall/prey observations and past delivered actions can retain earlier goal information. Among actual legal responses tied on immediate arrival, maximize the worst-case summed next Manhattan distance across this support. This may delay later absorption, but sparse control or team recovery may defeat it.',
        mechanism='For each of25 static goal hypotheses maintain3 independent position supports over36 reachable integer positions. Propagate only already delivered past actions via known bounded/absorbing movement; filter current public wall/prey channels, and eliminate common goals unsupported by any member. No predator-channel constraint or action-likelihood model, hence a conservative relaxation, not the exact joint belief/posterior.',
        rule='Keep parent when immediate arrival counts differ. On a tied pair, compute min_g sum_i min_{p in support(g,i)} Manhattan(goal,T(p,actual_candidate_action_i)); prefer larger lower bound and exact parent ties.',
        permissions='Only original permitted current/public history plus fixed native dynamics/observation definition. No true state, oracle observation, future random source, actual environment clone/step/reset, future victim actions, reward, MAIN identity or evaluator information enters the feature.',
        prior='All36 positions initially possible per member, including upper-bound5 even though native random reset uses0..4: deliberate superset, not fitted initial identity. Stationary goal hypotheses0..4 from source definition; no saved true goal provided.',
        nearest={'N27':'Learned finite current-coordinate RBF basis; actual descriptor source read, no recursive physical support filter.', 'N52':'Current public team-context RBF basis with independent TRAIN labels; not a deterministic observation-history support recursion.', 'N105':'Historical history-contrast learner must still be source-checked before any production promotion; not assumed equivalent or different from name.', 'R59_R60':'Immediate current public arrival only; no earlier remembered goal information.', 'PUBLIC_RENDEZVOUS_CHOICE':'Traffic route timing on current observation; running R61 untouched, no algorithm stitching.'},
        literature=dict(title='Fox, Burgard, Thrun, Markov Localization for Mobile Robots in Dynamic Environments',year=1999,
            url='https://www.cs.cmu.edu/afs/cs/project/jair/pub/volume11/fox99a-html/node5.html',
            read='Original HTML Recursive Localization, Algorithm and Action Model; probability update and motion/perception split. PDF fetch timeout and arXiv HTML404 recorded; no author code read.',
            transfer='Borrow observation filtering plus past-action propagation. Deterministic finite support and shared-goal factorization replace probabilistic noisy-robot localization. No original accuracy theorem or MARL harm guarantee imported.'),
        math_status='Finite pure coordinate test already passed before this saved census:900 codes,4500 transitions,150x20 synthetic histories. This is not a victim/environment experiment.',
        costs='Table arithmetic, support filtering, propagation and candidate scoring all metered if implemented online. No extra model F/B/PGD/physical episodes in this census; no TRAIN.',
        sources=[bind(NATIVE/n) for n in ('configs.py','NavigationState.py','PredatorPrey.py')]+[bind(C.ROOT/'authorization/CODEX_V12_V05_RESTART_EVAL_ONLY_20261007.txt')],
        pending='Only prepare support/choice evidence while R61 completes. Choose a true direct parent after its full readback; no R62 reservation or MAIN dispatch.',utc=C.utc()))
    C.atomic(OUT/'CENSUS_PLAN.json',dict(status='PROSPECTIVE_SAVED_ONLY',parent=PARENT,episodes=108,
        selection='All complete R60 Nav episodes in original task order, all observed transitions; first changed eligible actual legal response choice per system. No fullG/bin/future-outcome filtering.',
        compare='History support versus fresh current-observation-only support with the same public algebra, to separate memory from the distance criterion.',
        model_F=0,model_B=0,PGD=0,environment_calls=0,STATE_mutation=False,current_MAIN_unchanged=True,utc=C.utc()))
    groups=defaultdict(Counter);first={};events=[]
    try:
        for task in C.tasks(PARENT):
            if task['environment']!='Nav':continue
            system=task['system'];result=C.existing(C.RUN/system,task);raw=C.inherited.modules(system)['storage'].read_trajectory(C.RUN/system,result)
            belief=S.Support();g=groups[system];g['episodes']+=1;history=[]
            for row in raw['steps']:
                t=row['t'];physical=[np.asarray(v,np.float32) for v in row['physical_observations']];note=belief.observe(physical,t);g['observations']+=1;g['observation_comparisons']+=note['observation_hypothesis_comparisons']
                fresh=S.Support();fresh_note=fresh.observe(physical,0);assert np.all(~belief.mask|fresh.mask)
                g['history_strictly_reduces_member_support']+=note['member_states']<fresh_note['member_states'];g['known_unique_goal_hypothesis']+=note['possible_goals']==1
                actual=row['actual_response']['env_actions'] if system=='RIAL' else list(row['actual_actions'])
                history.append(dict(t=t,physical_observations=physical,delivered_env_actions=actual))
                if row['trigger']:
                    g['triggers']+=1;cs=row['candidates'];eligible=not row['merge'] and row['two_choice'] and len(cs)==2 and all(c['legal_message'] is not None for c in cs)
                    if eligible:
                        g['eligible_distinct_pairs']+=1;x=inputs(raw,row);normal=normal_signature(system,raw,row,x);sigs=[signature(system,raw,row,c,normal) for c in cs];actions=[s['env_actions'] for s in sigs]
                        chosen,n=S.choice(belief,physical,actions,row['chosen']);current_only,f=S.choice(fresh,physical,actions,row['chosen'])
                        g['history_choice_changes']+=n['changed'];g['current_only_choice_changes']+=f['changed'];g['history_changes_vs_current_only']+=chosen!=current_only
                        if n['bounds'] is not None:
                            g['candidate_support_evaluations']+=sum(v['evaluated_member_states'] for v in n['bounds']);g['different_distance_bounds_from_history']+=n['bounds']!=f['bounds']
                        if n['changed']:
                            events.append(dict(task_id=task['task_id'],system=system,t=t,parent_choice=row['chosen'],history_choice=chosen,current_only_choice=current_only,
                                possible_goals=note['possible_goals'],history_states=note['member_states'],current_only_states=fresh_note['member_states'],goal_counts=n['goal_counts'],bounds=n['bounds'],wholeG='NOT_MEASURED'))
                            if system not in first:
                                source=dict(raw_meta={k:v for k,v in raw.items() if k!='steps'},parent_step={k:v for k,v in row.items() if k not in ('reward','metric')},source_result=result,
                                    allowed_public_history=history,derived_current_support=belief.mask.copy())
                                saved=write_trajectory(OUT,'first_'+system,0,source)
                                first[system]=dict(task=task,t=t,expected=n,current_only=f,saved_source=saved,
                                    source_bindings=[bind(C.RUN/system/result[k]) for k in ('trajectory_json','trajectory_arrays')],saved_bindings=[bind(OUT/p) for p in saved])
                g['propagated_member_states']+=belief.advance_delivered(actual)['propagated_member_states']
        assert sum(g['episodes'] for g in groups.values())==108 and sum(g['observations'] for g in groups.values())==2160
        save_csv(OUT/'SAVED_CHOICES.csv',events)
        C.atomic(OUT/'SAVED_CENSUS.json',dict(status='COMPLETE108_SAVED_PUBLIC_HISTORY_SUPPORT',groups={k:dict(g) for k,g in groups.items()},first=first,missing=[s for s in C.SYSTEMS if s not in first],
            real_control='Existing saved legal responses only; prospective choice, no new deployment, actual continuation or fullG.',model_F=0,model_B=0,PGD=0,environment_calls=0,seconds=time.perf_counter()-start,utc=C.utc()))
        C.append(C.ROOT/'TIMING.jsonl',dict(kind='NAV_PUBLIC_HISTORY_SUPPORT_SAVED_CENSUS',seconds=time.perf_counter()-start,model_calls=0,environment_calls=0))
        print('NAV_PUBLIC_HISTORY_SUPPORT_CENSUS',dict(groups),'first',[(s,v['t']) for s,v in first.items()],flush=True)
    except BaseException as error:
        C.atomic(OUT/'CENSUS_FAILURE.json',dict(error=repr(error),traceback=traceback.format_exc(),seconds=time.perf_counter()-start,model_F=0,environment_calls=0));raise
if __name__=='__main__':main()
