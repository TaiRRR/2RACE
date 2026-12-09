from pathlib import Path
import hashlib,time
import context as C
import navigation_arrival_choice as S
from rial_eval.storage import read_trajectory,write_trajectory
OUT=C.ROOT/'diagnostics/NAVIGATION_ARRIVAL_CHOICE'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    start=time.perf_counter()
    with C.lock(C.ROOT/'WORKER.lock'):
        state=C.read(C.ROOT/'STATE.json');assert not state.get('experimental_worker_running') and not (C.ROOT/'STOP.json').exists()
        assert not (OUT/'CASE_PLAN.json').exists(),'Preserve frozen cases'
        from navigation_progress_main import preflight
        preflight();bindings={}
        for name in ('SCOPE_TEST.json','POSITIVE_DISPATCH_TEST.json'):
            rec=C.read(OUT/name);assert rec['status']=='PASS'
            for n,h in rec['sources'].items():assert sha(C.ROOT/n)==h;bindings[n]=h
        for n in ('prepare_navigation_arrival_checks.py','check_navigation_arrival_choices.py','honest_relay_diagnostic.py','scope_diagnostic.py','anchor_evidence.py'):
            bindings[n]=sha(C.ROOT/n)
        effect=C.read(C.ROOT/'analysis'/S.PARENT/'NAV_PROGRESS_EFFECTS.json');tasks={t['task_id']:t for t in C.tasks(S.PARENT)};cases=[]
        for i,system in enumerate(C.SYSTEMS):
            e=effect['first_choice_opportunity_by_system'][system];assert e is not None
            task=tasks[e['task_id']];assert task['system']==system and task['environment']=='Nav'
            result=C.existing(C.RUN/system,task);raw=read_trajectory(C.RUN/system,result);row=next(r for r in raw['steps'] if r['t']==e['t'])
            source=dict(raw_meta={k:v for k,v in raw.items() if k!='steps'},parent_step={k:v for k,v in row.items() if k not in ('reward','metric')},source_result=result)
            saved=write_trajectory(OUT,f'parent_{i:02d}',0,source)
            cases.append(dict(task=task,t=e['t'],saved_source=saved,expected=e,maximum_F=3,
                source_bindings=[dict(path=str(C.RUN/system/result[k]),sha256=sha(C.RUN/system/result[k])) for k in ('trajectory_json','trajectory_arrays')],
                saved_bindings=[dict(path=str(OUT/p),sha256=sha(OUT/p)) for p in saved]))
        C.atomic(OUT/'CASE_PLAN.json',dict(status='FROZEN_FIXED2_SAVED_ACTUAL_RESPONSE_CHOICES',cases=cases,
            selection='First eligible actual choice opportunity per system in original task/t order, from the completed R59 saved analysis. No fullG/bin/baseline filter. Implementation witnesses, not population efficacy estimates.',
            maximum_loads=2,maximum_F=6,new_B=0,new_PGD=0,new_environment=0,new_physical_starts=0,old_constructs_reused=True,utc=C.utc()))
        C.atomic(OUT/'CHECK_BINDINGS.json',dict(sources=bindings,parent_freeze=dict(path=str(C.ROOT/'candidates'/S.PARENT/'FREEZE.json'),sha256=sha(C.ROOT/'candidates'/S.PARENT/'FREEZE.json')),utc=C.utc()))
        C.update(research_stage='NECESSARY_MECHANISM_CHECK',active_diagnostic='NAVIGATION_ARRIVAL_CHOICE',next_action='CHECK_FIXED2_SAVED_REAL_NAV_CHOICES_THEN_FREEZE_ORIGINAL594')
        C.append(C.ROOT/'TIMING.jsonl',dict(kind='PREPARE_NAV_ARRIVAL_FIXED2',seconds=time.perf_counter()-start,model_calls=0,environment_calls=0))
        print('NAV_ARRIVAL_FIXED2_PLAN',[(c['task']['system'],c['t']) for c in cases])
if __name__=='__main__':main()
