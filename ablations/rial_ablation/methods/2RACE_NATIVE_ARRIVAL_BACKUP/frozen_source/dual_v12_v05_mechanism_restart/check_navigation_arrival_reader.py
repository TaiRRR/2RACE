import copy,hashlib,time
import context as C
import navigation_arrival_readback as R
from prepare_navigation_arrival_checks import OUT
from rial_eval.storage import read_trajectory
from anchor_evidence import inputs
def main():
    assert not (OUT/'READBACK_ADAPTER_TEST.json').exists();start=time.perf_counter();C.inherited.initialize_cpu();checks=[]
    technical=C.read(OUT/'TECHNICAL_RECEIPT.json');plans=C.read(C.ROOT/'SOURCE_RANDOM_PLAN.json')
    try:
        for result in technical['results']:
            art=read_trajectory(OUT,dict(trajectory_json=result['saved_raw'][0],trajectory_arrays=result['saved_raw'][1]))
            raw=copy.deepcopy(art['source']['raw_meta']);raw['task']=dict(raw['task'],algorithm_id=R.S.PROPOSAL,algorithm_version=R.S.PROPOSAL)
            row=copy.deepcopy(art['source']['parent_step']);system=result['task']['system'];x=inputs(raw,row)
            row[R.S.FIELD]=dict(art['note'],actual_t=row['t']);row=R.set_delivery(system,row,raw,x,art['chosen'])
            task=result['task'];rp=plans[f'{system}/{task["environment"]}/{task["model_id"]}'][task['episode_index']]
            counts=R.validate_row(raw,row,rp)
            assert counts['arrival_selection_changes']==counts['arrival_goal_count_reduction']==1 and counts['arrival_public_view_checks']==6
            checks.append(system+'_SAVED_REAL_LEGAL_CHANGED_CHOICE_AND_PARENT_VALIDATION')
            mutators={
                'choice':lambda r:r[R.S.FIELD].update(chosen=1-r['chosen']),
                'parent_choice':lambda r:r[R.S.FIELD].update(original_chosen=r['chosen']),
                'flags':lambda r:r[R.S.FIELD]['candidate_goal_flags'][0].__setitem__(0,not r[R.S.FIELD]['candidate_goal_flags'][0][0]),
                'view_count':lambda r:r[R.S.FIELD].update(public_view_checks=7),
                'reduction':lambda r:r[R.S.FIELD].update(goal_count_reduction=2),
                'time':lambda r:r[R.S.FIELD].update(actual_t=r['t']+1),
                'parent':lambda r:r[R.S.FIELD].update(parent='R57_PUBLIC_PHYSICAL_RELAY_CHOICE'),
                'extra_F':lambda r:r[R.S.FIELD].update(extra_F=1),
                'payload':lambda r:r['outbound_payloads'][0].__setitem__(0,r['outbound_payloads'][0][0]+.125),
                'recipe':lambda r:r['candidates'][0].update(target=r['candidates'][0]['target']+1)}
            for name,mutate in mutators.items():
                broken=copy.deepcopy(row);mutate(broken)
                try:R.validate_row(raw,broken,rp)
                except (ValueError,AssertionError):checks.append(system+'_REJECT_'+name)
                else:raise AssertionError('MISSED_TAMPER_'+system+'_'+name)
            source_result=art['source']['source_result'];full=read_trajectory(C.RUN/system,source_result)
            closed=next((v for v in full['steps'] if not v['trigger']),None)
            if closed is not None:
                closed=copy.deepcopy(closed);closed[R.S.FIELD]=dict(R.S.note_base(closed.get('chosen'),'CLOSED_EXACT_PARENT'),actual_t=closed['t'])
                counts=R.validate_row(raw,closed,rp);assert counts.get('triggers',0)==0;checks.append(system+'_SAVED_CLOSED_PARENT_NO_NEW_ACTION')
        C.atomic(OUT/'READBACK_ADAPTER_TEST.json',dict(status='PASS',checks=checks,reader_sha256=hashlib.sha256((C.ROOT/'navigation_arrival_readback.py').read_bytes()).hexdigest(),
            script_sha256=hashlib.sha256((C.ROOT/'check_navigation_arrival_reader.py').read_bytes()).hexdigest(),new_model_F=0,new_model_B=0,new_PGD=0,environment_calls=0,seconds=time.perf_counter()-start,utc=C.utc()))
        print('NAV_ARRIVAL_READER_PASS',len(checks))
    except BaseException as error:
        C.atomic(OUT/f'READER_FAILURE_{len(list(OUT.glob("READER_FAILURE_*.json"))):03d}.json',dict(error=repr(error),checks=checks,new_model_F=0,environment_calls=0,seconds=time.perf_counter()-start));raise
if __name__=='__main__':main()
