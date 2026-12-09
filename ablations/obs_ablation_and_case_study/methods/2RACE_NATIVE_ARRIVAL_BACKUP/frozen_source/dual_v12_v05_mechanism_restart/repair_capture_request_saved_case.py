import time
import context as C
import check_capture_request_priority as K
from prepare_capture_request_checks import OUT,sha
from rial_eval.storage import read_trajectory

def main():
    began=time.perf_counter();target=OUT/'case_00.json'
    assert not target.exists()
    prior=C.read(OUT/'ATTEMPT_00.json')
    assert prior['status']=='FAILED' and prior['error']=="ValueError('REQUEST_COST_BINDING')"
    assert prior['costs']['pgd_iterations']==20 and prior['environment_queries']==0
    saved=read_trajectory(OUT,dict(trajectory_json=prior['saved_raw'][0],trajectory_arrays=prior['saved_raw'][1]))
    technical=K.validate(saved)


    record=dict(prior,status='PASS_REPAIRED_SAVED_READER',case=0,technical=technical,
        original_failure=sha(OUT/'ATTEMPT_00.json'),parent_replay=False,
        reader_sha256=sha(C.ROOT/'check_capture_request_priority.py'),new_model_F=0,new_model_B=0,new_PGD=0,
        error=None,reader_repair_seconds=time.perf_counter()-began,utc=C.utc())
    C.atomic(target,record)
    repair=dict(status='PASS_SAVED_ONLY',technical=technical,original_failure=str(OUT/'ATTEMPT_00.json'),
        original_failure_sha256=record['original_failure'],reader_sha256=record['reader_sha256'],
        original_checker_archive=str(OUT/'CHECKER_REVISION_000.py'),new_costs={},
        model_F=0,model_B=0,PGD=0,environment_queries=0,physical_starts=0,
        original_paid_costs_already_recorded=True,seconds=record['reader_repair_seconds'],utc=C.utc())
    C.atomic(OUT/'SAVED_REPAIR_00.json',repair)
    C.append(OUT/'COSTS.jsonl',dict(repair,costs={}))
    C.append(C.ROOT/'TIMING.jsonl',dict(kind='CAPTURE_REQUEST_SAVED_READER_REPAIR',seconds=repair['seconds'],model_calls=0,environment_calls=0))
    print('CAPTURE_REQUEST_SAVED_CASE_REPAIRED',technical,flush=True)

if __name__=='__main__':main()
