import copy,importlib,time
from types import SimpleNamespace
from collections import Counter
import context as C
import capture_request_priority as OLD
import capture_consistency_supply as S
import capture_consistency_candidate as A
import check_capture_request_priority as K
from capture_supply_reader_header import validate_row,BINDINGS,CAPTURE_BINDINGS
from prepare_capture_request_checks import OUT as SOURCE,sha
from rial_eval.storage import read_trajectory,write_trajectory
from honest_relay_diagnostic import restore
from anchor_evidence import inputs,equal
from navigation_arrival_readback import set_delivery
OUT=SOURCE/'revision_001'

def compose(raw,source_row,supply):
    row=copy.deepcopy(source_row)


    for key in ('reward','metric','metrics','terminated','truncated'):row.pop(key,None)
    system=raw['task']['system'];obs,normal,data=restore(system,raw,row)
    native=importlib.import_module('frozen_v12.native' if system=='OBS' else 'frozen_rial_v12.native')
    public=SimpleNamespace(alias='PP-O',layout=native.Layout(**raw['layout']),agents=raw['agent_order'])
    chosen,note=A.choose(public,obs,normal,data,row['t']);note['actual_t']=row['t']
    row=set_delivery(system,row,raw,inputs(raw,row),chosen);row[A.FIELD]=note
    if supply:
        old=row.pop(OLD.FIELD)
        row[S.FIELD]=dict(old,schema=S.SCHEMA,parent=S.PARENT)
    return row

def main():
    began=time.perf_counter();assert not (OUT/'COMPOSITION_RECEIPT.json').exists()
    scope=C.read(OUT/'SCOPE_TEST.json');plan=C.read(OUT/'PLAN.json')
    assert scope['status']=='PASS' and all(sha(C.ROOT/n)==v for n,v in scope['sources'].items())


    old=(C.ROOT/'capture_request_priority.py').read_text('utf-8')
    text=old.replace('import cold_live_logit_spread_margin as parent','import capture_consistency_candidate as parent')
    for a,b in [("PROPOSAL='UNREGISTERED_PUBLIC_CAPTURE_REQUEST_PRIORITY'","PROPOSAL='UNREGISTERED_PUBLIC_CAPTURE_CONSISTENCY_SUPPLY'"),
                ("FIELD='capture_request_priority'","FIELD='capture_consistency_supply'"),
                ("SCHEMA='PUBLIC_COMPATIBLE_CAPTURE_REQUEST_PRIORITY_NATIVE_V1'","SCHEMA='PUBLIC_COMPATIBLE_CAPTURE_SUPPLY_R65_V1'"),
                ("SCOPE='_capture_request_priority_scope'","SCOPE='_capture_consistency_supply_scope'"),
                ('_capture_request_previous_','_capture_supply_previous_'),('capture_request_','capture_supply_'),
                ('public_capture_supply_priority','public_capture_request_priority'),('Whole R31 draft:','Whole R65 draft:')]:text=text.replace(a,b)
    assert text==(C.ROOT/'capture_consistency_supply.py').read_text('utf-8'),'NO_UNTESTED_CONSTRUCTION_CHANGE'
    checks=['EXACT_PAID_WRAPPER_CONSTRUCTION_SOURCE_IDENTITY'];cases=[];arithmetic=Counter()
    for i in range(2):
        rec=C.read(SOURCE/f'case_{i:02d}.json')
        for name,h in rec['sources'].items():


            if name=='check_capture_request_priority.py' and i==0:assert sha(SOURCE/'CHECKER_REVISION_000.py')==h
            else:assert sha(C.ROOT/name)==h,(name,i)
        saved=read_trajectory(SOURCE,dict(trajectory_json=rec['saved_raw'][0],trajectory_arrays=rec['saved_raw'][1]))
        native_proof=K.validate(saved);checks.append(f'CASE{i}_ORIGINAL_ACTUAL_NATIVE20_TRACES_VALID')
        raw=saved['public_source']['raw_meta'];parent=compose(raw,saved['public_source']['parent_step'],False)
        row=compose(raw,saved['child']['compact'],True);rp=dict(search={row['t']:saved['public_source']['seeds']})
        counts=validate_row(raw,row,rp)
        for k,v in CAPTURE_BINDINGS.items():
            if k!='triggers':arithmetic[v]+=counts[k]

        for a,b in BINDINGS.items():assert counts[a]==saved['child']['costs'].get('capture_request_'+b,0),(a,b)
        checks.append(f'CASE{i}_R65_SELECTOR_WITH_ACTUAL_PAID_CONSTRUCTIONS_VALID')
        for fault in ('priority','bound','request','time','count','gradient','seed','payload','parent_selector'):
            bad=copy.deepcopy(row)
            if fault=='priority':bad[S.FIELD]['calculation']['priority_requests']+=1
            elif fault=='bound':bad[S.FIELD]['calculation']['request_scores'][0]['desired_minus_normal_twice_reward'][1]+=1
            elif fault=='request':bad[S.FIELD]['selected_requests'][0]['receiver_index']=-1
            elif fault=='time':bad[S.FIELD]['actual_t']+=1
            elif fault=='count':bad[S.FIELD]['count_changed']=not bad[S.FIELD]['count_changed']
            elif fault=='gradient':bad[S.FIELD]['direction_gradients'][0][0]+=1
            elif fault=='seed':bad['candidates'][0]['seed']+=1
            elif fault=='payload':bad['outbound_payloads'][0][0]+=1
            else:bad[A.FIELD]['chosen']=1-bad[A.FIELD]['chosen']
            try:validate_row(raw,bad,rp)
            except (ValueError,AssertionError):checks.append(f'CASE{i}_REJECTS_'+fault)
            else:raise ValueError('ACCEPTED_TAMPER_'+fault)
        system=raw['task']['system'];ps=parent['actual_response'] if system=='RIAL' else dict(env_actions=parent['actual_actions'],payloads=parent['outbound_payloads'])
        cs=row['actual_response'] if system=='RIAL' else dict(env_actions=row['actual_actions'],payloads=row['outbound_payloads'])
        delta=A.core.compare([v[:27] for v in inputs(raw,row)],ps['env_actions'],cs['env_actions'])
        data=dict(raw_meta=raw,row=row,parent_same_input_row=parent,original_paid_source=rec['saved_raw'],original_native_proof=native_proof,
            status='DERIVED_ROW_FROM_PAID_CONSTRUCTIONS_AND_PURE_SELECTOR_NOT_NEW_PRODUCTION',new_G='NOT_MEASURED')
        paths=write_trajectory(OUT,f'composed_case_{i:02d}',0,data)
        cases.append(dict(case=i,system=system,t=row['t'],derived_raw=paths,counts=dict(counts),
            delivered_difference=not equal(ps,cs),new_minus_parent_current_reward=delta,
            original_paid_source_bindings=[dict(path=str(SOURCE/p),sha256=sha(SOURCE/p)) for p in rec['saved_raw']]))
    receipt=dict(status='PASS_SOURCE_BOUND_COMPOSITION_NO_NEW_MODEL_CALLS',cases=cases,checks=checks,
        original_paid_technical=sha(SOURCE/'TECHNICAL_RECEIPT.json'),original_paid_costs=C.read(SOURCE/'TECHNICAL_RECEIPT.json')['costs'],
        reused_costs_not_new_charges=True,additional_model_F=0,additional_model_B=0,additional_PGD=0,additional_loads=0,environment_calls=0,
        reference_selector_arithmetic=dict(arithmetic),seconds=time.perf_counter()-began,
        sources={n:sha(C.ROOT/n) for n in ('capture_consistency_supply.py','public_capture_request_priority.py','capture_supply_reader_header.py','check_capture_supply_composition.py','capture_consistency_candidate.py','public_capture_consistency.py')},utc=C.utc())
    C.atomic(OUT/'COMPOSITION_RECEIPT.json',receipt)
    C.append(C.ROOT/'TIMING.jsonl',dict(kind='CAPTURE_SUPPLY_SAVED_COMPOSITION',seconds=receipt['seconds'],model_calls=0,environment_calls=0))
    print('CAPTURE_SUPPLY_COMPOSITION_PASS',len(checks),[(r['system'],r['delivered_difference'],r['new_minus_parent_current_reward']['other_minus_parent_twice_reward']) for r in cases],flush=True)

if __name__=='__main__':main()
