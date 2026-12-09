import importlib,time
from types import SimpleNamespace
import context as C
import capture_consistency_candidate as A
from prepare_capture_request_checks import OUT,sha
from rial_eval.storage import read_trajectory
from honest_relay_diagnostic import restore
from anchor_evidence import inputs,normal_signature,signature,equal

def main():
    began=time.perf_counter();dest=OUT/'R65_ARBITRATION_ON_PAID_RESPONSES.json';assert not dest.exists()
    records=[]
    for i in range(2):
        rec=C.read(OUT/f'case_{i:02d}.json')
        saved=read_trajectory(OUT,dict(trajectory_json=rec['saved_raw'][0],trajectory_arrays=rec['saved_raw'][1]))
        raw=saved['public_source']['raw_meta'];system=raw['task']['system'];cases=[]
        native=importlib.import_module('frozen_v12.native' if system=='OBS' else 'frozen_rial_v12.native')
        public=SimpleNamespace(alias='PP-O',layout=native.Layout(**raw['layout']),agents=raw['agent_order'])
        for label,row in (('original_R31_constructions',saved['public_source']['parent_step']),('new_paid_priority_constructions',saved['child']['compact'])):
            obs,normal,data=restore(system,raw,row)
            selected,note=A.choose(public,obs,normal,data,row['t'])
            sig=signature(system,raw,row,row['candidates'][selected],normal_signature(system,raw,row,inputs(raw,row)))
            cases.append(dict(source=label,original_chosen=row['chosen'],r65_selected=selected,note=note,delivered=sig))
        records.append(dict(case=i,system=system,t=saved['case']['actual_t'],comparisons=cases,
            actual_paid_response_difference_under_R65=not equal(cases[0]['delivered'],cases[1]['delivered']),
            scope='Only frozen R65 final selector on already paid actual legal constructions at fixed input. Not a new executed episode or full constructor invocation.'))
    C.atomic(dest,dict(status='SAVED_FROZEN_SELECTOR_RECOMPUTATION',records=records,
        source_sha256={n:sha(C.ROOT/n) for n in ('inspect_capture_request_arbitration.py','capture_consistency_candidate.py','public_capture_consistency.py')},
        model_F=0,model_B=0,PGD=0,environment_calls=0,seconds=time.perf_counter()-began,utc=C.utc()))
    print('R65_SAVED_ARBITRATION',[(r['system'],r['actual_paid_response_difference_under_R65'],[(c['r65_selected'],c['note']['reason']) for c in r['comparisons']]) for r in records],flush=True)

if __name__=='__main__':main()
