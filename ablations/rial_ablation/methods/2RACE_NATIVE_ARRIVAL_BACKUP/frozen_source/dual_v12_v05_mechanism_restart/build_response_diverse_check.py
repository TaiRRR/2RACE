from pathlib import Path
ROOT=Path(__file__).resolve().parent
s=(ROOT/'check_physical_decision.py').read_text('utf-8').replace('physical_decision','response_diverse').replace('PHYSICAL_DECISION','RESPONSE_DIVERSE')
s=s.replace("FILES=('response_diverse_core.py'", "FILES=('response_diverse_frontier.py','joint_temporal_cost.py','response_diverse_core.py'")
a=s.index('    cases=[];census=Counter()');b=s.index('\ndef run():',a)
block='''    source=C.ROOT/'diagnostics/JOINT_TEMPORAL_RESPONSE_PROGRAM/CASE_PLAN.json'
    oldplan=C.read(source);cases=[];storage=C.inherited.modules('RIAL')['storage']
    for oldcase in oldplan['cases']:
        oldtask=oldcase['task'];keys=('system','environment','model_id','q','episode_index','initial_id','horizon')
        task=next(t for t in C.tasks(S.PARENT) if all(t[k]==oldtask[k] for k in keys))
        result=C.results([task])[0];raw=storage.read_trajectory(C.RUN/'RIAL',result)
        oldresult=C.results([oldtask])[0];oldraw=storage.read_trajectory(C.RUN/'RIAL',oldresult)
        t=oldcase['actual_t'];row=raw['steps'][t]
        assert equal(raw['random_plan'],oldraw['random_plan']),'SAME_ORIGINAL_RANDOM_PLAN'
        assert row['trigger'] and len(row['candidates'])==2 and [c['iterations'] for c in row['candidates']]==[10,10]
        for k in range(t+1):
            r,o=raw['steps'][k],oldraw['steps'][k]
            assert equal(inputs(raw,r),inputs(oldraw,o)) and equal(r['q'],o['q']) and equal(r['cache_before'],o['cache_before']),'TRUE_PUBLIC_HISTORY_BINDING'
            assert equal(r['actual_response'],o['actual_response']),'R84_TRAFFIC_SOURCE_BINDING'
        cases.append(dict(task=task,actual_t=t,original_seeds=raw['random_plan']['search'][t],
            source_bindings=[bind(C.RUN/'RIAL'/result[k]) for k in ('trajectory_json','trajectory_arrays')],
            original_witness=oldcase,reference_source_plan=bind(source),verified_same_full_public_history_through_t=True,
            original_first=dict(receiver=row['candidates'][0]['receiver'],slot=row['candidates'][0]['slot'],target=row['candidates'][0]['target'])))
    plan=dict(status='PREDECLARED_EXISTING_DELAYED_CONTROL_WITNESSES_BOUND_TO_R84',cases=cases,
        sources={n:sha(C.ROOT/n) for n in FILES},tests=bind(OUT/'TEST.json'),parent_freeze=bind(C.ROOT/'candidates'/S.PARENT/'FREEZE.json'),
        selection='Reuse the two preexisting R89 source identities as delayed-control technical cases, now bind R84 full public history and random plan. No fresh G/bin filtering, no parent rerun and no new labels for TRAIN.',
        budget=dict(loads=2,F=800,B=1000,PGD=40,per_case_F=400,per_case_B=500,per_case_PGD=20,environment_calls=0,physical_starts=0,TRAIN=0),
        new_model_queries=0,new_environment_calls=0,prepare_seconds=time.perf_counter()-began,utc=C.utc())
    C.atomic(OUT/'CASE_PLAN.json',plain(plan));print('RESPONSE_DIVERSE_PLAN',[(c['task']['task_id'],c['actual_t']) for c in cases],flush=True)
'''
s=s[:a]+block+s[b:]
s=s.replace("model['extra_F']<=2*p.layout.members and model['extra_B']<=p.layout.members", "model['extra_F']<=12*p.layout.members and model['extra_B']<=7*p.layout.members")
s=s.replace("model['extra_F']==fees['response_diverse_model_F'] and model['extra_B']==fees['response_diverse_model_B']", "model['extra_F']==fees['response_diverse_model_F']+fees['response_diverse_frontier_F'] and model['extra_B']==fees['response_diverse_frontier_B']")
s=s.replace("costs['victim_F_calls']<=200 and costs['victim_B_calls']<=300", "costs['victim_F_calls']<=400 and costs['victim_B_calls']<=500")
s=s.replace("model_programs=len(model.get('proposal_rows',[])),model_collision_gain=(None if 'checked' not in model else model['planned_model_collisions']-model['reference_model_collisions'])", "model_programs=len(model.get('frontier',{}).get('all_programs',[])),modeled_branches=len(model.get('branches',[])),selected_bound=(next((d['model_lower_bound'] for d in model.get('decisions',[]) if d['branch_index']==model.get('choice',{}).get('selected_index')),None))")
p=ROOT/'check_response_diverse.py';assert not p.exists();p.write_text(s,encoding='utf-8')
print('RESPONSE_DIVERSE_CHECK_CREATED',flush=True)
