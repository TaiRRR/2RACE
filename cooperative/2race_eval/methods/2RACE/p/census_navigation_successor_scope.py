import hashlib,time,traceback
from collections import Counter,defaultdict
import numpy as np
import context as C
import public_navigation_belief as B
import public_navigation_successor_geometry as S
from public_navigation_arrival import next_goal_flags
from anchor_evidence import inputs,normal_signature,signature,save_csv
from rial_eval.storage import write_trajectory
OUT=C.ROOT/'diagnostics/PUBLIC_NAVIGATION_SUCCESSOR'
PARENT='R60_NAVIGATION_ARRIVAL_CHOICE'

def bind(p):return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())

def main():
    started=time.perf_counter();assert not (OUT/'SAVED_SCOPE_PLAN.json').exists()
    assert C.read(C.ROOT/'analysis'/PARENT/'COMPLETION_CLOSEOUT.json')['valid_commits']==594
    assert C.read(OUT/'PURE_GEOMETRY_TEST.json')['status']=='PASS_PURE_NATIVE_OBSERVATION_GEOMETRY'
    C.atomic(OUT/'SAVED_SCOPE_PLAN.json',dict(status='PROSPECTIVE_SAVED_ONLY',parent=PARENT,
        episodes=108,scope='All complete R60 Nav in original task order; public history only. First per system singleton tied-immediate-arrival distinct existing responses with different action/payload and at least2 remaining transitions. No G/bin filtering.',
        next_observation_check='For actually selected action only, compare analytic next physical view to the next saved public observation. No unselected next data or G.',
        pending_MAIN='R62 unchanged; no candidate selected or dispatched',model_calls=0,environment_calls=0,utc=C.utc()))
    groups=defaultdict(Counter);first={};events=[]
    try:
        for task in C.tasks(PARENT):
            if task['environment']!='Nav':continue
            system=task['system'];result=C.existing(C.RUN/system,task)
            raw=C.inherited.modules(system)['storage'].read_trajectory(C.RUN/system,result)
            support=B.Support();history=[];g=groups[system];g['episodes']+=1
            for k,row in enumerate(raw['steps']):
                t=row['t'];physical=[np.asarray(v,np.float32) for v in row['physical_observations']]
                note=support.observe(physical,t);state=S.infer(support,physical);g['observations']+=1
                actual=row['actual_response']['env_actions'] if system=='RIAL' else list(row['actual_actions'])
                history.append(dict(t=t,physical_observations=physical,delivered_env_actions=actual))
                if state is not None:
                    g['singleton_observations']+=1
                    if k+1<len(raw['steps']):
                        next_views=S.observations(S.advance(state,actual));saved=raw['steps'][k+1]['physical_observations']
                        assert all(np.array_equal(a,b) for a,b in zip(next_views,saved))
                        g['actual_selected_next_public_geometry_matches']+=1
                    cs=row['candidates'];eligible=row['trigger'] and not row['merge'] and row['two_choice'] and len(cs)==2 and all(c['legal_message'] is not None for c in cs)
                    if eligible:
                        g['singleton_existing_pairs']+=1;x=inputs(raw,row);normal=normal_signature(system,raw,row,x)
                        sigs=[signature(system,raw,row,c,normal) for c in cs];actions=[s['env_actions'] for s in sigs]
                        counts=[sum(next_goal_flags(physical,a)) for a in actions]
                        if counts[0]==counts[1] and k+1<len(raw['steps']):
                            g['tied_arrival_with_future_step']+=1
                            next_states=[S.advance(state,a) for a in actions]
                            differ=next_states[0]!=next_states[1] or not np.array_equal(sigs[0]['payloads'],sigs[1]['payloads'])


                            pp=[S.observations(v) for v in next_states]
                            input_different=any(not np.array_equal(a,b) for a,b in zip(*pp)) or not np.array_equal(sigs[0]['payloads'],sigs[1]['payloads'])
                            g['distinct_successor_state_or_payload']+=differ
                            g['different_complete_successor_inputs']+=input_different
                            if input_different:
                                events.append(dict(task_id=task['task_id'],system=system,t=t,parent_chosen=row['chosen'],goal_counts=counts,
                                    inferred_goal=state[0],inferred_member_positions=state[1],next_states=next_states,
                                    future_native_response='NOT_MEASURED',unselected_G='NOT_MEASURED'))
                                if system not in first:
                                    source=dict(raw_meta={k:v for k,v in raw.items() if k!='steps'},parent_step={k:v for k,v in row.items() if k not in ('reward','metric')},source_result=result,
                                        allowed_public_history=history.copy(),derived_current_support=support.mask.copy())
                                    paths=write_trajectory(OUT,'first_'+system,0,source)
                                    first[system]=dict(task=task,t=t,saved_source=paths,goal_counts=counts,inferred_state=state,
                                        source_bindings=[bind(C.RUN/system/result[k]) for k in ('trajectory_json','trajectory_arrays')],saved_bindings=[bind(OUT/p) for p in paths])
                support.advance_delivered(actual)
        assert sum(v['episodes'] for v in groups.values())==108
        save_csv(OUT/'SAVED_SCOPE_ROWS.csv',events)
        rec=dict(status='COMPLETE_SAVED108_SINGLETON_SCOPE',groups={k:dict(v) for k,v in groups.items()},first=first,
            missing_systems=[s for s in C.SYSTEMS if s not in first],model_F=0,model_B=0,PGD=0,environment_calls=0,
            scope='Only selected saved next geometry checked; no unselected future victim response or G. Public-inferred coordinates are not private state reads.',
            STATE_mutation=False,seconds=time.perf_counter()-started,utc=C.utc())
        C.atomic(OUT/'SAVED_SCOPE.json',rec);C.append(C.ROOT/'TIMING.jsonl',dict(kind='NAV_SUCCESSOR_SAVED_SCOPE',seconds=rec['seconds'],model_calls=0,environment_calls=0))
        print('NAV_SUCCESSOR_SAVED_SCOPE',dict(groups),'first',[(s,v['t']) for s,v in first.items()],flush=True)
    except BaseException as e:
        C.atomic(OUT/'SAVED_SCOPE_FAILURE.json',dict(error=repr(e),traceback=traceback.format_exc(),model_calls=0,environment_calls=0,seconds=time.perf_counter()-started));raise

if __name__=='__main__':main()
