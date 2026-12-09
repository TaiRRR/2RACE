import copy,time
import context as C
import capture_request_priority as S
from capture_request_reader_header import validate_row,BINDINGS
from prepare_capture_request_checks import OUT,sha
from rial_eval.storage import read_trajectory

def main():
    began=time.perf_counter();checks=[];totals=[]
    S.need(not (OUT/'READBACK_HEADER_TEST.json').exists(),'PRESERVE_READER_TEST')
    for i in range(2):
        rec=C.read(OUT/f'case_{i:02d}.json')
        saved=read_trajectory(OUT,dict(trajectory_json=rec['saved_raw'][0],trajectory_arrays=rec['saved_raw'][1]))
        row=saved['child']['compact'];raw=saved['public_source']['raw_meta'];rp=dict(search={row['t']:saved['public_source']['seeds']})
        counts=validate_row(raw,row,rp);totals.append(dict(counts));checks.append(f'CASE{i}_ACTUAL_PRODUCTION_ROW')
        for a,b in BINDINGS.items():S.need(counts[a]==saved['child']['costs'].get('capture_request_'+b,0),'ACTUAL_FEE_BINDING_'+a)
        checks.append(f'CASE{i}_ACTUAL_COSTS')
        for fault in ('priority','bound','request','time','count','gradient','seed','payload'):
            bad=copy.deepcopy(row)
            if fault=='priority':bad[S.FIELD]['calculation']['priority_requests']+=1
            elif fault=='bound':bad[S.FIELD]['calculation']['request_scores'][0]['desired_minus_normal_twice_reward'][1]+=1
            elif fault=='request':bad[S.FIELD]['selected_requests'][0]['receiver_index']=-1
            elif fault=='time':bad[S.FIELD]['actual_t']+=1
            elif fault=='count':bad[S.FIELD]['count_changed']=not bad[S.FIELD]['count_changed']
            elif fault=='gradient':bad[S.FIELD]['direction_gradients'][0][0]+=1
            elif fault=='seed':bad['candidates'][0]['seed']+=1
            else:bad['outbound_payloads'][0][0]+=1
            try:validate_row(raw,bad,rp)
            except (ValueError,AssertionError):checks.append(f'CASE{i}_REJECTS_'+fault)
            else:raise ValueError('ACCEPTED_TAMPER_'+fault)
    C.atomic(OUT/'READBACK_HEADER_TEST.json',dict(status='PASS',checks=checks,cases=totals,
        reader_sha256=sha(C.ROOT/'capture_request_reader_header.py'),script_sha256=sha(C.ROOT/'check_capture_request_reader.py'),
        model_queries=0,environment_queries=0,PGD=0,seconds=time.perf_counter()-began,utc=C.utc()))
    print('CAPTURE_REQUEST_SAVED_READER_PASS',len(checks),flush=True)

if __name__=='__main__':main()
