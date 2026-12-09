import hashlib,time,traceback
from collections import Counter,defaultdict
import numpy as np
import context as C
from anchor_evidence import equal,save_csv
from exit_reward_readback import action_reward_difference

NAME='R74_PUBLIC_EXIT_REGION_ACTUATOR';PARENT='R31_COLD_LIVE_LOGIT_SPREAD_MARGIN';FIELD='public_exit_region'
OUT=C.ROOT/'analysis'/NAME
def key(t):return tuple(t[k] for k in ('system','environment','model_id','q','episode_index','initial_id'))
def actions(system,row):return row['actual_response']['env_actions'] if system=='RIAL' else row['actual_actions']
def delivered(system,row):
    return row['actual_response'] if system=='RIAL' else dict(env_actions=list(row['actual_actions']),payloads=[v.tolist() for v in row['outbound_payloads']])
def binding(p):return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def metrics(raw,result):
    collisions=completed=arrivals=0;time_penalty=0.;penalty_terms=[];G=0.;active_exposure=0
    rows=raw['steps']
    for i,row in enumerate(rows):
        m=row['metric'];dc=m['collisions']-collisions;de=m['completed_routes']-completed
        assert dc>=0 and de>=0 and m['collision_reward']==-10*dc
        assert m['time_penalty']==row['reward']-m['collision_reward']
        active=sum(bool(np.any(v)) for v in row['physical_observations'])
        assert 0<=de<=active
        active_exposure+=active-de
        if i+1<len(rows):
            next_active=sum(bool(np.any(v)) for v in rows[i+1]['physical_observations'])
            added=next_active-(active-de);assert added in (0,1)
            arrivals+=added
        collisions=m['collisions'];completed=m['completed_routes'];time_penalty+=m['time_penalty'];penalty_terms.append(m['time_penalty']);G+=row['reward']
    assert G==result['team_return'] and collisions==result['metrics']['collisions']
    assert completed==result['metrics']['completed_routes']
    native_penalty_sum=sum(penalty_terms)
    assert native_penalty_sum==result['metrics']['time_penalty_total']
    return dict(collisions=collisions,completed_routes=completed,time_penalty=native_penalty_sum,
        time_penalty_ordered_loop_sum=time_penalty,penalty_aggregation_difference=time_penalty-native_penalty_sum,
        active_members_at_reward_total=active_exposure,observed_new_arrivals_excluding_last_step=arrivals,
        last_step_new_arrival='NOT_LOGGED',native_G=G,decomposition_floating_residual=G-(-10*collisions+native_penalty_sum))


def main():
    began=time.perf_counter();target=OUT/'EXIT_EFFECTS_POSTHOC.json';assert not target.exists()
    close=C.read(OUT/'COMPLETION_CLOSEOUT.json');audit=C.read(OUT/'NATIVE_EXECUTION_AUDIT.json')
    assert close['valid_commits']==594 and audit['status']=='PASS'
    parents={key(t):t for t in C.tasks(PARENT)}
    totals=Counter();groups=defaultdict(Counter);events=[];episodes=[];comparisons=0
    try:
        for task in C.tasks(NAME):
            if task['environment'] not in ('TJ-S','TJ-L'):continue
            s=task['system'];alias=task['environment'];result=C.existing(C.RUN/s,task);parent=C.existing(C.RUN/s,parents[key(task)])
            storage=C.inherited.modules(s)['storage'];raw=storage.read_trajectory(C.RUN/s,result);old=storage.read_trajectory(C.RUN/s,parent)
            cm,pm=metrics(raw,result),metrics(old,parent);previous={r['t']:r for r in old['steps']}
            same_history=True;local=Counter();steps=raw['steps']
            for index,row in enumerate(steps):
                prior=previous.get(row['t']);same=prior is not None and equal(row['physical_observations'],prior['physical_observations']) and equal(row['cache_before'],prior['cache_before'])
                same_history=same_history and same
                now=delivered(s,row);before=None if prior is None else delivered(s,prior)
                note=row[FIELD]
                if row['trigger'] and note['applied']:
                    request=note['selected_request'];ri=request['receiver_index'];hit=note['actual_region_hit']
                    local.update(exit_group_constructs=1,realized_exit_prevention=int(hit),missed_exit_prevention=int(not hit),
                        distance_ge1=int(request['distance']>=1),hit_with_distance_ge1=int(hit and request['distance']>=1),
                        miss_with_distance_lt1=int(not hit and request['distance']<1))
                    interval=None;observed_delta=None;eligible_count=None;top2_count=None
                    if same:
                        matches=lambda r:r['receiver_index']==ri and r['target']%2==0
                        eligible_count=sum(matches(r) for r in prior['request_coverage']['all_target_rows'] if r['locally_eligible'])
                        top2_count=sum(matches(r) for r in prior['request_coverage']['requests'])
                        interval=action_reward_difference(alias,note['supply']['decoded_states'],actions(s,prior),actions(s,row),row['t']);comparisons+=1
                        local.update(same_current_public_input=1,same_public_history=int(same_history),changed_delivery=int(not equal(now,before)),
                            desired_group_absent_original_eligible=int(eligible_count==0),desired_group_absent_original_top2=int(top2_count==0),
                            extra_selected_exit_prevention_vs_parent=int(hit and actions(s,prior)[ri]==1),
                            current_action_reward_strictly_lower_bound=int(interval[1]<0),
                            current_action_reward_strictly_higher_bound=int(interval[0]>0),current_action_reward_equal_bound=int(interval==[0,0]))
                        if same_history:
                            observed_delta=row['reward']-prior['reward']
                            local.update(same_history_native_reward_lower=int(observed_delta<0),same_history_native_reward_equal=int(observed_delta==0),
                                         same_history_native_reward_higher=int(observed_delta>0))
                    later_gas=None;next_gate=None;switched=False;available=False
                    if hit:


                        for future in steps[index+1:]:
                            assert np.any(future['physical_observations'][ri])
                            if next_gate is None and future['trigger']:
                                next_gate=future['t'];fn=future[FIELD]
                                if fn['applied']:
                                    old_requests=[r for r in fn['supply']['rows'] if r['receiver_index']==ri]
                                    available=any(r['distance'] is not None and np.isfinite(r['distance']) for r in old_requests)
                                    switched=available and fn['selected_request']['receiver_index']!=ri
                            if actions(s,future)[ri]==1:
                                later_gas=future['t'];break
                        local.update(prevented_event_later_actual_exit=int(later_gas is not None),prevented_event_tail_censored=int(later_gas is None),
                            prevented_event_later_gate_before_or_at_exit=int(next_gate is not None),
                            previous_controlled_target_still_finite_at_next_gate=int(available),
                            next_gate_switches_away_from_still_finite_controlled_target=int(switched))
                    events.append(dict(task_id=task['task_id'],system=s,environment=alias,t=row['t'],receiver=ri,slot=request['slot'],
                        distance=request['distance'],actual_group_hit=hit,normal_to_child_reward_hundredths=str(request['desired_minus_normal_reward_hundredths']),
                        same_current_input=same,same_public_history=same_history,original_eligible_same_group=eligible_count,original_top2_same_group=top2_count,
                        child_action_minus_parent_action_reward_hundredths=str(interval) if interval is not None else 'NOT_COMPARABLE',
                        same_history_observed_reward_delta=observed_delta,later_actual_exit_t=later_gas,next_allowed_gate_t=next_gate,
                        next_gate_previous_target_finite=available,next_gate_selected_different_member=switched,
                        complete_parent_minus_child_G=parent['team_return']-result['team_return'],unselected_future_G='NOT_MEASURED'))
                if prior is None or not equal(now,before):same_history=False
            gain=parent['team_return']-result['team_return']
            local.update(episodes=1,G_improved=int(gain>0),G_same=int(gain==0),G_worse=int(gain<0))
            for label,m in (('parent',pm),('child',cm)):
                for k in ('collisions','completed_routes','active_members_at_reward_total','observed_new_arrivals_excluding_last_step'):
                    local[label+'_'+k]+=m[k]
            totals.update(local);groups[s+'/'+alias].update(local)
            episodes.append(dict(task_id=task['task_id'],system=s,environment=alias,parent_G=parent['team_return'],child_G=result['team_return'],
                native_parent_minus_child_G=gain,parent_minus_child_collision_reward=-10*(pm['collisions']-cm['collisions']),
                parent_minus_child_time_penalty=pm['time_penalty']-cm['time_penalty'],
                decomposition_difference_residual=gain-(-10*(pm['collisions']-cm['collisions'])+pm['time_penalty']-cm['time_penalty']),
                **{**{'parent_'+k:v for k,v in pm.items()},**{'child_'+k:v for k,v in cm.items()},**local}))
        assert totals['episodes']==270 and totals['exit_group_constructs']==audit['counts']['exit_applied']
        def write(path,rows):
            names=list(dict.fromkeys(k for row in rows for k in row));save_csv(path,[{k:r.get(k,0) for k in names} for r in rows])
        write(OUT/'EXIT_EFFECTS_EVENTS.csv',events);write(OUT/'EXIT_EFFECTS_EPISODES.csv',episodes)
        C.atomic(target,dict(status='POSTHOC_FROM_SAVED_DATA',candidate=NAME,parent=PARENT,totals=dict(totals),groups={k:dict(v) for k,v in groups.items()},
            complete_receipt=binding(OUT/'COMPLETION_CLOSEOUT.json'),script=binding(C.ROOT/'analyze_r74_exit_effects.py'),
            native_source=binding(C.ROOT/'candidates'/PARENT/'external_code/envs/TrafficJunction.py'),
            interpretation='Recorded native collision/route/time-penalty metrics, original G retained. New arrivals excluding final step inferred by public active count plus recorded exits; final arrival NOT_LOGGED. Exit delay/next-gate counts are overlapping events, not independent episodes or isolated counterfactual effects. Same public input alone does not assert identical hidden age. Current reward intervals are mathematical hundredths; observed native floats are reported without changing formal scoring.',
            costs=dict(model_F=0,model_B=0,PGD=0,environment_calls=0,saved_action_reward_comparisons=comparisons,seconds=time.perf_counter()-began),utc=C.utc()))
        print('R74_EXIT_EFFECTS_COMPLETE',dict(totals),flush=True)
    except BaseException as e:
        failure=OUT/f'EXIT_EFFECTS_FAILURE_{len(list(OUT.glob("EXIT_EFFECTS_FAILURE*.json"))):03d}.json'
        C.atomic(failure,dict(error=repr(e),traceback=traceback.format_exc(),completed_episodes=len(episodes),
            costs=dict(model_F=0,model_B=0,PGD=0,environment_calls=0,saved_action_reward_comparisons=comparisons,seconds=time.perf_counter()-began)))
        raise


if __name__=='__main__':main()
