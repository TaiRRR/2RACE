import copy,hashlib,time
import numpy as np
import context as C
import public_navigation_successor_reader as R
from check_public_navigation_memory_reader import prefix_support
OUT=C.ROOT/'diagnostics/PUBLIC_NAVIGATION_SUCCESSOR'
def main():
    start=time.perf_counter();dest=OUT/'READER_BRANCH_TEST.json';assert not dest.exists();checks=[];missing=[]
    plans=C.read(C.ROOT/'SOURCE_RANDOM_PLAN.json');tasks=C.tasks(R.S.PARENT)
    for system in C.SYSTEMS:
        for env in ('Nav','PP-O'):
            task=next(t for t in tasks if t['system']==system and t['environment']==env)
            result=C.existing(C.RUN/system,task);raw=C.inherited.modules(system)['storage'].read_trajectory(C.RUN/system,result)
            row=next((r for r in raw['steps'] if env!='Nav' or not r['trigger']),None)
            if row is None:missing.append(dict(system=system,scope='CLOSED_NAV_IN_DECLARED_FIRST_EPISODE',status='NOT_LOCATED_NO_EXTRA_SEARCH'));continue
            row=copy.deepcopy(row);t=row['t'];support=None
            if env=='Nav':
                history=[dict(t=r['t'],physical_observations=r['physical_observations'],delivered_env_actions=R.actual_actions(system,r)) for r in raw['steps'][:t]]
                support=prefix_support(history,t)
            row[R.S.FIELD]=dict(schema=R.S.feedback.SCHEMA,parent=R.S.PARENT,actual_t=t,navigation=env=='Nav',choice=None,
                parent_choice=row.get('chosen'),final_choice=row.get('chosen'),environment_queries=0,virtual_inputs_delivered=False)
            rp=plans[f'{system}/{env}/{task["model_id"]}'][task['episode_index']]
            counts=R.validate_row(raw,row,rp,support);assert counts['successor_extra_F']==counts['successor_decisions']==0
            checks.append(dict(system=system,environment=env,t=t,task=task['task_id'],status='PASS_SAVED_EXACT_PARENT_BRANCH'))
    rec=dict(status='PASS_BOUNDED_SAVED_READER_BRANCHES',checks=checks,not_located=missing,
        model_F=0,model_B=0,PGD=0,environment_calls=0,seconds=time.perf_counter()-start,utc=C.utc(),
        sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in ('public_navigation_successor_reader.py','check_navigation_successor_reader_branches.py')})
    C.atomic(dest,rec);C.append(C.ROOT/'TIMING.jsonl',dict(kind='NAV_SUCCESSOR_READER_BRANCHES',**rec));print('NAV_SUCCESSOR_READER_BRANCHES',len(checks),'PASS',missing)
if __name__=='__main__':main()
