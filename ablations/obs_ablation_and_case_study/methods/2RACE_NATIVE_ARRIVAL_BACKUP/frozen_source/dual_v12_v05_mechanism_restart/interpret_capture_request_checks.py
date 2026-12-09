import time
import context as C
import capture_request_priority as S
from prepare_capture_request_checks import OUT,sha
from anchor_evidence import inputs,normal_signature,signature,equal
from rial_eval.storage import read_trajectory

def main():
    began=time.perf_counter();assert not (OUT/'PROMOTION_DECISION.json').exists()
    tech=C.read(OUT/'TECHNICAL_RECEIPT.json');reader=C.read(OUT/'READBACK_HEADER_TEST.json')
    assert tech['status']==reader['status']=='PASS' and tech['cases']==2
    effects=[]
    for i in range(2):
        rec=C.read(OUT/f'case_{i:02d}.json')
        saved=read_trajectory(OUT,dict(trajectory_json=rec['saved_raw'][0],trajectory_arrays=rec['saved_raw'][1]))
        case=saved['case'];system=case['task']['system'];raw=saved['public_source']['raw_meta'];old=saved['public_source']['parent_step'];new=saved['child']['compact']
        x=inputs(raw,old);normal=normal_signature(system,raw,old,x)
        oldsig=signature(system,raw,old,old['candidates'][old['chosen']],normal)
        newsig=signature(system,raw,new,new['candidates'][new['chosen']],normal)
        native_targets=[]
        for c in new['candidates']:
            ri=raw['agent_order'].index(c['receiver']);actual=c['actual_joint'] if system=='RIAL' else c['env_actions'][ri]
            native_targets.append(dict(receiver=c['receiver'],target=c['target'],actual=actual,hit=actual==c['target']))
        bound=S.core.core.compare([v[:27] for v in x],oldsig['env_actions'],newsig['env_actions'])
        effects.append(dict(case=i,system=system,t=case['actual_t'],old_chosen=old['chosen'],new_chosen=new['chosen'],
            actual_delivery_changed=not equal(oldsig,newsig),old_delivered=oldsig,new_delivered=newsig,
            actual_targets=native_targets,new_minus_old_current_reward_comparison=bound,
            whole_G='NOT_MEASURED',parent_replayed=False))
    C.atomic(OUT/'FIXED_EFFECTS.json',dict(status='SAVED_ACTUAL_TWO_CASE_EFFECTS',effects=effects,model_F=0,model_B=0,PGD=0,environment_calls=0,seconds=time.perf_counter()-began,utc=C.utc()))
    assert any(e['actual_delivery_changed'] for e in effects),'NO_AUTO_PROMOTION_WITHOUT_ACTUAL_DELIVERY'
    C.atomic(OUT/'PROMOTION_DECISION.json',dict(status='PROMOTE_PUBLIC_CAPTURE_REQUEST_PRIORITY_TO_ORIGINAL594',candidate=S.PROPOSAL,parent=S.PARENT,
        rationale='Same eligible pool has distinct public-compatible adverse target supply; source-order native checks changed one construction/full response in each system and actual delivery in RIAL. This is a construction-control change distinct from R65 final selection. Correctness tests and real native20 traces pass; wholeG remains unknown.',
        limits='OBS fixed-case changed alternative was not delivered; no claimed benefit there. Current reward bounds do not imply fullG. R65 had a real OBS/RIAL tradeoff. Neither these2 cases nor source census estimates MAIN benefit. Complete594 required, no pruning or checkpoint selection.',
        effects=effects,technical_costs=tech['costs'],failed_reader_charges_included_once=True,
        technical_receipt_sha256=sha(OUT/'TECHNICAL_RECEIPT.json'),reader_sha256=sha(OUT/'READBACK_HEADER_TEST.json'),
        next_action='CREATE_NEXT_FREE_IDENTITY_VERIFY_FORMAL_BINDING_FREEZE_THEN_COMPLETE_ORIGINAL594',utc=C.utc()))
    C.update(next_action='CREATE_NEXT_CAPTURE_REQUEST_IDENTITY_AND_FREEZE_ORIGINAL594',diagnostic_status='COMPLETE_REAL_CONTROL_PASS',
        pending_mechanism=dict(name='PUBLIC_CAPTURE_REQUEST_PRIORITY',parent=S.PARENT,registered=False,frozen=False))
    print('CAPTURE_REQUEST_FIXED_EFFECTS_AND_PROMOTION',effects,flush=True)

if __name__=='__main__':main()
