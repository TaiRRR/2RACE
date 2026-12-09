import copy,time,traceback
from collections import Counter
from types import SimpleNamespace
import importlib
import context as C
import clearance_cost_readback as R
from prepare_contingent_witness import sha,bind
from rial_eval.storage import read_trajectory,write_trajectory
from honest_relay_diagnostic import restore
from anchor_evidence import inputs,equal
OUT=C.ROOT/'diagnostics/PUBLIC_TRAFFIC_CLEARANCE_COST'

def main():
    start=time.perf_counter();checks=[];results=[]
    with C.lock(C.ROOT/'WORKER.lock'):
        assert not C.read(C.ROOT/'STATE.json').get('experimental_worker_running') and not (C.ROOT/'STOP.json').exists()
        assert not (OUT/'TECHNICAL_RECEIPT.json').exists()
        from physical_relay_main import preflight
        preflight();census=C.read(OUT/'SUMMARY.json');plans=C.read(C.ROOT/'SOURCE_RANDOM_PLAN.json')
        scope=C.read(OUT/'REGISTERED_SCOPE/SCOPE_TEST.json');assert scope['status']=='PASS' and all(sha(C.ROOT/n)==h for n,h in scope['sources'].items())
        sources={n:sha(C.ROOT/n) for n in ('public_traffic_clearance_cost.py','public_clearance_cost_choice.py','clearance_cost_candidate.py','clearance_cost_readback.py','check_clearance_saved.py')}
        try:
            for system in ('OBS','RIAL'):
                case=census['first'][system]
                assert all(sha(b['path'])==b['sha256'] for b in case['source_bindings']+case['saved_bindings'])
                source=read_trajectory(OUT,dict(zip(('trajectory_json','trajectory_arrays'),case['saved_source'])))
                raw=source['raw_meta'];row=source['parent_step'];obs,normal,data=restore(system,raw,row)
                native=importlib.import_module('frozen_v12.native' if system=='OBS' else 'frozen_rial_v12.native')
                public=SimpleNamespace(alias=case['task']['environment'],layout=native.Layout(**raw['layout']),agents=raw['agent_order'])
                snapshot=copy.deepcopy((obs,normal,data));chosen,note=R.S.choose(public,obs,normal,data,case['t'])
                assert equal(snapshot,(obs,normal,data)) and note['changed'] and equal(note['calculation'],case['note'])
                row=dict(row,**{R.S.FIELD:dict(note,actual_t=case['t'])})
                row=R.set_delivery(system,row,raw,inputs(raw,row),chosen)
                task=case['task'];rp=plans[f'{system}/{task["environment"]}/{task["model_id"]}'][task['episode_index']]
                counts=R.validate_row(raw,row,rp);assert counts['clearance_choice_changes']==1
                checks.append(system+'_SAVED_PARENT_NATIVE_RECIPES_AND_CHANGED_LEGAL_DELIVERY')
                mutations={
                    'choice':lambda r:r[R.S.FIELD].update(chosen=1-chosen),
                    'parent_choice':lambda r:r[R.S.FIELD].update(original_chosen=chosen),
                    'cost':lambda r:r[R.S.FIELD]['calculation']['costs'][0].update(constant_hundredths=99999),
                    'age_bound':lambda r:r[R.S.FIELD]['calculation'].update(age_bounds=[]),
                    'interval':lambda r:r[R.S.FIELD]['calculation'].update(other_minus_parent_cost_interval_hundredths=[99999,99999]),
                    'time':lambda r:r[R.S.FIELD].update(actual_t=case['t']+1),
                    'query_count':lambda r:r[R.S.FIELD].update(extra_F=1),
                    'recipe':lambda r:r['candidates'][0].update(seed=r['candidates'][0]['seed']+1),
                    'payload':lambda r:r['outbound_payloads'][0].__setitem__(0,r['outbound_payloads'][0][0]+.125)}
                for name,fn in mutations.items():
                    broken=copy.deepcopy(row);fn(broken)
                    try:R.validate_row(raw,broken,rp)
                    except (ValueError,AssertionError):checks.append(system+'_REJECT_'+name)
                    else:raise AssertionError('MISSED_'+name)
                packet=write_trajectory(OUT,'saved_actual_choice_'+system,0,dict(source=source,chosen=chosen,note=note,prospective_row=row,
                    actual_trajectory='NOT_RUN',complete_G='NOT_MEASURED'))
                results.append(dict(task=task,t=case['t'],chosen=chosen,parent_chosen=data['chosen'],changed=True,
                    interval=note['calculation']['other_minus_parent_cost_interval_hundredths'],saved_raw=packet,
                    new_F=0,new_B=0,new_PGD=0,environment_calls=0,physical_starts=0,
                    actual_constructs_source='ALREADY_COMMITTED_FROZEN_R57',actual_new_trajectory='NOT_RUN'))
            receipt=dict(status='PASS_SAVED_ACTUAL_RESPONSE_SELECTION',results=results,sources=sources,checks=checks,
                costs={},model_loads=0,new_F=0,new_B=0,new_PGD=0,environment_calls=0,physical_starts=0,
                actual_new_trajectory='NOT_RUN',complete_G='NOT_MEASURED',seconds=time.perf_counter()-start,utc=C.utc())
            C.atomic(OUT/'TECHNICAL_RECEIPT.json',receipt)
            C.atomic(OUT/'READBACK_ADAPTER_TEST.json',dict(status='PASS',checks=checks,reader_sha256=sources['clearance_cost_readback.py'],sources=sources,
                model_calls=0,environment_calls=0,seconds=time.perf_counter()-start,utc=C.utc()))
            C.append(C.ROOT/'TIMING.jsonl',dict(kind='CLEARANCE_SAVED_RESPONSE_AND_READER_CHECK',seconds=receipt['seconds'],model_calls=0,environment_calls=0))
            print('CLEARANCE_SAVED_RESPONSE_AND_READER_PASS',len(checks),[(r['task']['system'],r['t'],r['interval']) for r in results])
        except BaseException as e:
            C.atomic(OUT/f'SAVED_CHECK_FAILURE_{len(list(OUT.glob("SAVED_CHECK_FAILURE_*.json"))):03d}.json',dict(error=repr(e),traceback=traceback.format_exc(),checks=checks,results=results,
                sources=sources,model_calls=0,environment_calls=0,seconds=time.perf_counter()-start));raise

if __name__=='__main__':main()
