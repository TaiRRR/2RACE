import time
import context as C
import capture_supply_candidate as S
import capture_supply_readback as R
import capture_supply_reader_header as H
from prepare_capture_request_checks import OUT as OLD,sha
from rial_eval.storage import read_trajectory
from anchor_evidence import equal
OUT=OLD/'revision_001'

def main():
    began=time.perf_counter();assert not (OUT/'READBACK_ADAPTER_TEST.json').exists()
    prototype=(C.ROOT/'capture_consistency_supply.py').read_text('utf-8')
    assert prototype.replace("PROPOSAL='UNREGISTERED_PUBLIC_CAPTURE_CONSISTENCY_SUPPLY'","PROPOSAL='R66_PUBLIC_CAPTURE_REQUEST_SUPPLY'")==(C.ROOT/'capture_supply_candidate.py').read_text('utf-8')
    header=(C.ROOT/'capture_supply_reader_header.py').read_text('utf-8').replace('import capture_consistency_supply as S','import capture_supply_candidate as S')
    assert (C.ROOT/'capture_supply_readback.py').read_text('utf-8').startswith(header+'\n\n')
    rec=C.read(OUT/'COMPOSITION_RECEIPT.json');cases=[]
    for c in rec['cases']:
        saved=read_trajectory(OUT,dict(trajectory_json=c['derived_raw'][0],trajectory_arrays=c['derived_raw'][1]))
        row=saved['row'];raw=saved['raw_meta'];original=C.read(OLD/'CASE_PLAN.json')['cases'][c['case']]
        rp=dict(search={row['t']:original['original_seeds']})
        a=R.validate_row(raw,row,rp);b=H.validate_row(raw,row,rp);assert equal(dict(a),dict(b))
        cases.append(dict(a))
    C.atomic(OUT/'READBACK_ADAPTER_TEST.json',dict(status='PASS',cases=cases,
        reader_sha256=sha(C.ROOT/'capture_supply_readback.py'),prototype_reader_sha256=sha(C.ROOT/'capture_supply_reader_header.py'),
        model_queries=0,environment_queries=0,PGD=0,seconds=time.perf_counter()-began,utc=C.utc()))
    print('CAPTURE_SUPPLY_FORMAL_READER_PASS',len(cases),flush=True)

if __name__=='__main__':main()
