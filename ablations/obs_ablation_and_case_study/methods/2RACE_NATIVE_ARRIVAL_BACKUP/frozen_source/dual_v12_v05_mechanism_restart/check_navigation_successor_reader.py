import copy,hashlib,time,traceback
import numpy as np
import context as C
import public_navigation_successor_reader as R
from check_public_navigation_memory_reader import prefix_support
from anchor_evidence import inputs,equal
from rial_eval.storage import read_trajectory
OUT=C.ROOT/'diagnostics/PUBLIC_NAVIGATION_SUCCESSOR'

def main():
    start=time.perf_counter();dest=OUT/'PROTOTYPE_READER_TEST.json';assert not dest.exists();checks=[]
    plans=C.read(C.ROOT/'SOURCE_RANDOM_PLAN.json');receipt=C.read(OUT/'TECHNICAL_RECEIPT.json')
    C.inherited.initialize_cpu()
    try:
        for result in receipt['results']:
            packet=read_trajectory(OUT,dict(trajectory_json=result['saved_raw'][0],trajectory_arrays=result['saved_raw'][1]))
            source=packet['source'];raw=source['raw_meta'];row=copy.deepcopy(source['parent_step']);task=result['task'];system=task['system'];t=result['t']
            support=prefix_support(source['allowed_public_history'],t);working=copy.deepcopy(support)
            observation=working.observe([np.asarray(v,np.float32) for v in row['physical_observations']],t)
            assert np.array_equal(working.mask,packet['support'])
            row=R.P.set_delivery(system,row,raw,inputs(raw,row),packet['chosen'])
            advance=working.advance_delivered(R.actual_actions(system,row));memory_note=packet['parent_note'];assert memory_note is not None
            row[R.S.MEMORY_FIELD]=dict(schema=R.S.SCHEMA,parent=R.S.BASE_PARENT,actual_t=t,navigation=True,
                observation=observation,choice=memory_note,advance=advance,extra_F=0,extra_B=0,extra_random_draws=0,
                environment_queries=0,full_belief_state=False,unselected_G='NOT_MEASURED')
            row[R.S.FIELD]=dict(schema=R.S.feedback.SCHEMA,parent=R.S.PARENT,actual_t=t,navigation=True,
                choice=packet['note'],parent_choice=memory_note['chosen'],final_choice=packet['chosen'],environment_queries=0,virtual_inputs_delivered=False)
            rp=plans[f'{system}/Nav/{task["model_id"]}'][task['episode_index']]
            counts=R.validate_row(raw,row,rp,copy.deepcopy(support))
            assert counts['successor_extra_F']==6 and counts['successor_choice_changes']==int(result['choice_changed'])
            checks.append(system+'_PAID_NATIVE_REFERENCE_COMPLETE_INPUT_AND_DELIVERY_RULE')
            mutators={
                'choice':lambda r:r[R.S.FIELD]['choice'].update(chosen=1-packet['chosen']),
                'reference_count':lambda r:r[R.S.FIELD]['choice'].update(extra_F=99),
                'predicted_arrival':lambda r:r[R.S.FIELD]['choice'].update(next_goal_counts=[99,99]),
                'virtual_input':lambda r:r[R.S.FIELD]['choice']['virtual_inputs'][0][0].__setitem__(0,99.),
                'memory_observation':lambda r:r[R.S.MEMORY_FIELD]['observation'].update(member_states=999),
                'actual_advance':lambda r:r[R.S.MEMORY_FIELD]['advance'].update(propagated_member_states=999),
                'time':lambda r:r[R.S.FIELD].update(actual_t=t+1),
                'virtual_delivery':lambda r:r[R.S.FIELD].update(virtual_inputs_delivered=True),
                'payload':lambda r:r['outbound_payloads'][0].__setitem__(0,r['outbound_payloads'][0][0]+.125)}
            for name,mutate in mutators.items():
                broken=copy.deepcopy(row);mutate(broken)
                try:R.validate_row(raw,broken,rp,copy.deepcopy(support))
                except (ValueError,AssertionError):checks.append(system+'_REJECT_'+name)
                else:raise AssertionError('MISSED_TAMPER_'+system+'_'+name)
        rec=dict(status='PASS_PAID_PACKET_SUCCESSOR_READER',checks=checks,model_F=0,model_B=0,PGD=0,environment_calls=0,
            scope='Local metadata adaptation and recorded-Q replay only; no actual new trajectory, environment delivery or G.',
            sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in ('public_navigation_successor_reader.py','public_navigation_successor_control.py','public_navigation_successor_choice.py','public_navigation_successor_geometry.py','check_navigation_successor_reader.py')},
            seconds=time.perf_counter()-start,utc=C.utc())
        C.atomic(dest,rec);C.append(C.ROOT/'TIMING.jsonl',dict(kind='NAV_SUCCESSOR_PAID_PACKET_READER',**rec));print('NAV_SUCCESSOR_READER',len(checks),'PASS',flush=True)
    except BaseException as e:
        dest=OUT/f'READER_FAILURE_{len(list(OUT.glob("READER_FAILURE_*.json"))):03d}.json'
        C.atomic(dest,dict(error=repr(e),traceback=traceback.format_exc(),checks=checks,model_calls=0,environment_calls=0,seconds=time.perf_counter()-start));raise
if __name__=='__main__':main()
