import hashlib
import context as C
from anchor_evidence import equal
from rial_eval.storage import read_trajectory
OUT=C.ROOT/'diagnostics/PUBLIC_AGE_BOUNDED_PROGRAM_COST'
def bind(p):return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def main():
    assert not (OUT/'CASE_PLAN.json').exists()
    assert C.read(OUT/'PROGRAM_TEST.json')['status']=='PASS'
    saved=C.read(OUT/'SAVED_CHECK.json');first=saved['first']['TJ-S'];task=first['task']
    result=C.results([task])[0];raw=read_trajectory(C.RUN/'RIAL',result);t=first['actual_t'];row=raw['steps'][t]
    frozen=C.read(C.ROOT/'candidates'/task['algorithm_id']/'FREEZE.json')
    files=('response_diverse_candidate.py','response_diverse_core.py','response_diverse_frontier.py','joint_temporal_cost.py')
    for n in files:assert bind(C.ROOT/n)['sha256']==frozen['source_sha256'][n]
    stored=read_trajectory(OUT,dict(trajectory_json=first['saved_raw'][0],trajectory_arrays=first['saved_raw'][1]))
    assert equal(stored['current_step'],row) and t>0
    own=('bounded_program_cost.py','bounded_age_program.py','public_traffic_age_support.py','test_bounded_age_program.py','check_bounded_age_program.py')
    case=dict(task=task,actual_t=t,original_seeds=raw['random_plan']['search'][t],
        source_bindings=[bind(C.RUN/'RIAL'/result[k]) for k in ('trajectory_json','trajectory_arrays')],
        public_age_bounds=stored['public_age_bounds'],old_choice=first['old'],history_choice=first['history'])
    C.atomic(OUT/'CASE_PLAN.json',dict(status='PREDECLARED_FIRST_SAVED_PROGRAM_CHANGE',cases=[case],
        sources={n:bind(C.ROOT/n)['sha256'] for n in own+files},tests=bind(OUT/'PROGRAM_TEST.json'),
        parent_freeze=bind(C.ROOT/'candidates'/task['algorithm_id']/'FREEZE.json'),
        saved_census=bind(OUT/'SAVED_CHECK.json'),
        selection='The first saved TJ-S program choice change, selected before native checks without G/WIN filtering. No TJ-L changed case exists in this census. No expansion to seek a positive result.',
        budget=dict(loads=1,F=400,B=500,PGD=20,per_case_F=400,per_case_B=500,per_case_PGD=20,environment_calls=0,physical_starts=0,TRAIN=0),utc=C.utc()))
    print('BOUNDED_AGE_PLAN_ONE',task['task_id'],t,flush=True)
if __name__=='__main__':main()
