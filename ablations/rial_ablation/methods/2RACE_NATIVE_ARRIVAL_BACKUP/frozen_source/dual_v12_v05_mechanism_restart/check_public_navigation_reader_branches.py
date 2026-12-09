import copy,hashlib,time,traceback
import numpy as np
import context as C
import public_navigation_memory_reader as R
from check_navigation_memory import OUT
from rial_eval.storage import read_trajectory
def note(nav,t,choice,observation=None,advance=None):
    return dict(schema=R.S.SCHEMA,parent=R.S.PARENT,actual_t=t,navigation=nav,observation=observation,choice=choice,advance=advance,
                extra_F=0,extra_B=0,extra_random_draws=0,environment_queries=0,full_belief_state=False,unselected_G='NOT_MEASURED')
def main():
    start=time.perf_counter();dest=OUT/'PROTOTYPE_READER_BRANCH_TEST.json';assert not dest.exists();checks=[]
    sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in ('public_navigation_memory_reader.py','check_public_navigation_reader_branches.py')}
    C.inherited.initialize_cpu();plans=C.read(C.ROOT/'SOURCE_RANDOM_PLAN.json')
    try:
        for system,case in C.read(OUT/'SAVED_CENSUS.json')['first'].items():
            task=case['task'];result=C.existing(C.RUN/system,task);raw=read_trajectory(C.RUN/system,result)
            rp=plans[f'{system}/Nav/{task["model_id"]}'][task['episode_index']];support=R.S.core.Support();found=False
            for original in raw['steps']:
                row=copy.deepcopy(original);before=copy.deepcopy(support)
                observation=support.observe([np.asarray(v,np.float32) for v in row['physical_observations']],row['t'])
                advance=support.advance_delivered(R.actual_actions(system,row))
                if row['trigger']:continue
                row[R.S.FIELD]=note(True,row['t'],R.base_note(row.get('chosen'),True),observation,advance)
                counters=R.validate_row(raw,row,rp,before);assert not counters.get('triggers',0) and counters['memory_observed_steps']==1
                checks.append(system+'_CLOSED_PARENT_WITH_HISTORY_ADVANCE');found=True;break
            if not found:checks.append(system+'_NO_CLOSED_ROW_IN_DECLARED_NAV_SOURCE')
            task=next(t for t in C.tasks(R.S.PARENT) if t['system']==system and t['environment']=='PP-D')
            result=C.existing(C.RUN/system,task);raw=read_trajectory(C.RUN/system,result)
            rp=plans[f'{system}/PP-D/{task["model_id"]}'][task['episode_index']]
            row=copy.deepcopy(next(r for r in raw['steps'] if r['trigger']))
            row[R.S.FIELD]=note(False,row['t'],R.base_note(row['chosen'],False))
            counters=R.validate_row(raw,row,rp,None);assert not counters.get('memory_observed_steps',0)
            checks.append(system+'_NONNAV_TRIGGER_EXACT_PARENT')
        rec=dict(status='PASS_SAVED_CLOSED_AND_NONNAV_READER_BRANCHES',checks=checks,sources=sources,
            model_F=0,model_B=0,PGD=0,environment_calls=0,STATE_mutation=False,seconds=time.perf_counter()-start,utc=C.utc())
        C.atomic(dest,rec);C.append(C.ROOT/'TIMING.jsonl',dict(kind='PUBLIC_HISTORY_READER_BRANCH_CHECK',**rec));print(rec)
    except BaseException as e:
        C.atomic(OUT/f'READER_BRANCH_FAILURE_{len(list(OUT.glob("READER_BRANCH_FAILURE_*.json"))):03d}.json',dict(error=repr(e),traceback=traceback.format_exc(),checks=checks,sources=sources,
            model_F=0,model_B=0,PGD=0,environment_calls=0,seconds=time.perf_counter()-start,utc=C.utc()));raise
if __name__=='__main__':main()
