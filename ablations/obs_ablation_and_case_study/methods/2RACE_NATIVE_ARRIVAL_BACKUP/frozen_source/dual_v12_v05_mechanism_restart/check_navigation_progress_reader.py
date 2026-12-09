import copy,time
import context as C
import navigation_progress_candidate as S
from navigation_progress_readback import validate_row,BINDINGS
from prepare_navigation_progress_checks import OUT,sha
from rial_eval.storage import read_trajectory

def main():
    began=time.perf_counter();checks=[];totals=[]
    S.need(not (OUT/'READBACK_ADAPTER_TEST.json').exists(),'PRESERVE_SAVED_READER_TEST')
    for i in range(2):
        rec=C.read(OUT/f'case_{i:02d}.json');saved=read_trajectory(OUT,dict(trajectory_json=rec['saved_raw'][0],trajectory_arrays=rec['saved_raw'][1]))
        row=saved['child']['compact'];raw=saved['public_source']['raw_meta'];rp=dict(search={row['t']:saved['public_source']['seeds']})
        counts=validate_row(raw,row,rp);totals.append(dict(counts));checks.append(f'CASE{i}_ACTUAL_PRODUCTION_ROW')
        for a,b in BINDINGS.items():S.need(counts[a]==saved['child']['costs'].get('nav_progress_'+b,0),'ACTUAL_FEE_BINDING_'+a)
        checks.append(f'CASE{i}_ACTUAL_COSTS')
        for fault in ('progress','request','time','count'):
            bad=copy.deepcopy(row)
            if fault=='progress':bad[S.FIELD]['progress']['priority_requests']+=1
            elif fault=='request':bad[S.FIELD]['selected_requests'][0]['receiver_index']=-1
            elif fault=='time':bad[S.FIELD]['actual_t']+=1
            else:bad[S.FIELD]['count_changed']=not bad[S.FIELD]['count_changed']
            try:validate_row(raw,bad,rp)
            except ValueError:checks.append(f'CASE{i}_REJECTS_'+fault)
            else:raise ValueError('ACCEPTED_TAMPER_'+fault)
    C.atomic(OUT/'READBACK_ADAPTER_TEST.json',dict(status='PASS',checks=checks,cases=totals,reader_sha256=sha(C.ROOT/'navigation_progress_readback.py'),
        script_sha256=sha(C.ROOT/'check_navigation_progress_reader.py'),model_queries=0,environment_queries=0,PGD=0,seconds=time.perf_counter()-began,utc=C.utc()))
    print('NAV_PROGRESS_SAVED_READER_PASS',len(checks))
if __name__=='__main__':main()
