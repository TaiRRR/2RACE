import copy,time
import numpy as np
import context as C
import public_physical_relay_candidate as S
from physical_relay_readback import validate_row
from prepare_public_physical_relay import OUT,sha
from rial_eval.storage import read_trajectory
from anchor_evidence import inputs,normal_signature,signature,equal

def main():
    start=time.perf_counter();checks=[];S.need(not (OUT/'READBACK_ADAPTER_TEST.json').exists(),'PRESERVE_READER_CHECK')
    for i in range(3):
        rec=C.read(OUT/f'case_{i:02d}.json');saved=read_trajectory(OUT,dict(trajectory_json=rec['saved_raw'][0],trajectory_arrays=rec['saved_raw'][1]))
        raw=saved['source']['raw_meta'];row=copy.deepcopy(saved['source']['parent_step']);note=copy.deepcopy(saved['note']);note['actual_t']=row['t'];row[S.FIELD]=note
        row['chosen']=saved['chosen'];c=row['candidates'][row['chosen']];row['receiver']=c['receiver']
        x=inputs(raw,row);ns=normal_signature(raw['task']['system'],raw,row,x);sig=signature(raw['task']['system'],raw,row,c,ns);ri=raw['agent_order'].index(c['receiver'])
        if raw['task']['system']=='RIAL':row['actual_response']=copy.deepcopy(sig)
        row['actual_actions']=list(sig['env_actions']);row['outbound_payloads']=[np.array(p,np.float32,copy=True) for p in sig['payloads']]
        row['sent']=int(c['legal_message'] is not None and c['norm']>0);row['env_changed']=int(ns['env_actions'][ri]!=sig['env_actions'][ri]);row['full_changed']=int(not equal(ns,sig))
        rp=dict(search={row['t']:dict(BASE=row['candidates'][0]['seed'],ALT=row['candidates'][1]['seed'])})
        counts=validate_row(raw,row,rp);S.need(counts['extra_F']==note['extra_F'],'EXTRA_F_READBACK');checks.append(f'CASE{i}_PAID_REAL_SELECTOR_SAVED_R31_CONSTRUCTION_ADAPTER')
        for fault in ('time','choice','extra_F','delivery','prediction'):
            bad=copy.deepcopy(row)
            if fault=='time':bad[S.FIELD]['actual_t']+=1
            elif fault=='choice':bad['chosen']=1-bad['chosen']
            elif fault=='extra_F':bad[S.FIELD]['extra_F']+=1
            elif fault=='delivery':
                if raw['task']['system']=='RIAL':bad['actual_response']['env_actions'][0]=1-bad['actual_response']['env_actions'][0]
                else:bad['actual_actions'][0]=1-bad['actual_actions'][0]
            else:bad[S.FIELD]['current_collisions'][0]+=1
            try:validate_row(raw,bad,rp)
            except ValueError:checks.append(f'CASE{i}_REJECT_{fault}')
            else:raise ValueError('TAMPER_ACCEPTED_'+fault)
    C.atomic(OUT/'READBACK_ADAPTER_TEST.json',dict(status='PASS',checks=checks,reader_sha256=sha(C.ROOT/'physical_relay_readback.py'),
        script_sha256=sha(C.ROOT/'check_physical_relay_reader.py'),model_queries=0,environment_queries=0,PGD=0,seconds=time.perf_counter()-start,
        scope='Reconstructed report rows in memory using actual paid chooser outputs and unchanged saved parent constructs; not new episodes or true counterfactual G. No MAIN/index/fee records.',utc=C.utc()))
    print('PHYSICAL_RELAY_READER_PASS',len(checks))
if __name__=='__main__':main()
