import copy,hashlib,time,traceback
from types import SimpleNamespace
import importlib
import numpy as np
import context as C
import public_navigation_memory_reader as R
from check_navigation_memory import OUT
from honest_relay_diagnostic import restore
from anchor_evidence import inputs,equal
from rial_eval.storage import read_trajectory
def prefix_support(history,t):
    support=R.S.core.Support()
    for h in history[:t]:
        support.observe([np.asarray(v,np.float32) for v in h['physical_observations']],h['t'])
        support.advance_delivered(h['delivered_env_actions'])
    return support
def main():
    start=time.perf_counter();dest=OUT/'PROTOTYPE_READER_TEST.json';assert not dest.exists();checks=[]
    sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in ('public_navigation_memory_reader.py','check_public_navigation_memory_reader.py','public_navigation_memory_choice.py','public_navigation_belief.py')}
    C.inherited.initialize_cpu();plans=C.read(C.ROOT/'SOURCE_RANDOM_PLAN.json')
    try:
        for system,case in C.read(OUT/'SAVED_CENSUS.json')['first'].items():
            source=read_trajectory(OUT,dict(trajectory_json=case['saved_source'][0],trajectory_arrays=case['saved_source'][1]))
            raw=source['raw_meta'];row=copy.deepcopy(source['parent_step']);t=case['t'];x=inputs(raw,row)
            support=prefix_support(source['allowed_public_history'],t);working=copy.deepcopy(support)
            observation=working.observe([np.asarray(v,np.float32) for v in row['physical_observations']],t)
            obs,_,data=restore(system,raw,row);native=importlib.import_module('frozen_rial_v12.native' if system=='RIAL' else 'frozen_v12.native')
            public=SimpleNamespace(alias='Nav',agents=raw['agent_order'],layout=native.Layout(**raw['layout']))
            chosen,note=R.S.choose(public,obs,data,working);assert equal(note,case['expected'])
            row=R.set_delivery(system,row,raw,x,chosen);advance=working.advance_delivered(R.actual_actions(system,row))
            row[R.S.FIELD]=dict(schema=R.S.SCHEMA,parent=R.S.PARENT,actual_t=t,navigation=True,observation=observation,choice=note,advance=advance,
                extra_F=0,extra_B=0,extra_random_draws=0,environment_queries=0,full_belief_state=False,unselected_G='NOT_MEASURED')
            task=case['task'];rp=plans[f'{system}/Nav/{task["model_id"]}'][task['episode_index']]
            counts=R.validate_row(raw,row,rp,copy.deepcopy(support));assert counts['memory_choice_changes']==1 and counts['memory_observed_steps']==1
            checks.append(system+'_SAVED_PROSPECTIVE_CHANGED_CHOICE_PARENT_CONSTRUCTION_VALIDATED')
            mutators={
                'choice':lambda r:r[R.S.FIELD]['choice'].update(chosen=1-r['chosen']),
                'parent_choice':lambda r:r[R.S.FIELD]['choice'].update(original=r['chosen']),
                'bound':lambda r:r[R.S.FIELD]['choice']['bounds'][0].update(min_team_distance=999),
                'observation':lambda r:r[R.S.FIELD]['observation'].update(member_states=999),
                'advance':lambda r:r[R.S.FIELD]['advance'].update(propagated_member_states=999),
                'time':lambda r:r[R.S.FIELD].update(actual_t=t+1),
                'extra_query':lambda r:r[R.S.FIELD].update(extra_F=1),
                'payload':lambda r:r['outbound_payloads'][0].__setitem__(0,r['outbound_payloads'][0][0]+.125)}
            for name,mutate in mutators.items():
                broken=copy.deepcopy(row);mutate(broken)
                try:R.validate_row(raw,broken,rp,copy.deepcopy(support))
                except (ValueError,AssertionError):checks.append(system+'_REJECT_'+name)
                else:raise AssertionError('MISSED_TAMPER_'+system+'_'+name)
        receipt=dict(status='PASS_PROSPECTIVE_SAVED_ROW_ADAPTER',checks=checks,sources=sources,
            scope='Metadata adaptation of two preserved legal responses, never written to experiment raw or episode index; actual new delivery and G not measured.',
            model_F=0,model_B=0,PGD=0,environment_calls=0,STATE_mutation=False,seconds=time.perf_counter()-start,utc=C.utc())
        C.atomic(dest,receipt);C.append(C.ROOT/'TIMING.jsonl',dict(kind='PUBLIC_HISTORY_PROSPECTIVE_READER_CHECK',**receipt))
        print('PUBLIC_HISTORY_PROSPECTIVE_READER_PASS',len(checks))
    except BaseException as e:
        C.atomic(OUT/f'PROTOTYPE_READER_FAILURE_{len(list(OUT.glob("PROTOTYPE_READER_FAILURE_*.json"))):03d}.json',dict(error=repr(e),traceback=traceback.format_exc(),checks=checks,sources=sources,
            model_F=0,model_B=0,PGD=0,environment_calls=0,seconds=time.perf_counter()-start,utc=C.utc()));raise
if __name__=='__main__':main()
