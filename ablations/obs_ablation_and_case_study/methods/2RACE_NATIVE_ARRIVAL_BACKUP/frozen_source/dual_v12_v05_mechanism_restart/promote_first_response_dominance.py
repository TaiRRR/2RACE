import ast,hashlib,re
import context as C
from anchor_evidence import equal,inputs,normal_signature,signature
from rial_eval.storage import read_trajectory
OUT=C.ROOT/'diagnostics/FIRST_RESPONSE_DOMINANCE_PROGRAM'
OLD=C.ROOT/'diagnostics/FIRST_RESPONSE_RETREAT_PROGRAM'
NAME='R84_FIRST_RESPONSE_DOMINANCE_PROGRAM'
def load(folder,record):return read_trajectory(folder,dict(zip(('trajectory_json','trajectory_arrays'),record['saved_raw'])))
def new(name,s):
    assert not (C.ROOT/name).exists();ast.parse(s);C.atomic_bytes(C.ROOT/name,s.encode('utf-8'))

def main():
    tech=C.read(OUT/'TECHNICAL_RECEIPT.json');assert tech['status']=='PASS' and tech['primary_PGD']==40 and tech['environment_calls']==0
    assert max(int(re.match(r'R(\d+)',p.name)[1]) for p in (C.ROOT/'candidates').iterdir() if p.is_dir() and re.match(r'R\d+',p.name))==83
    rows=[]
    for i in range(2):
        p=load(OLD,C.read(OLD/f'case_{i:02d}.json'));c=load(OUT,C.read(OUT/f'case_{i:02d}.json'))
        assert equal(p['public_source'],c['public_source'])
        task=c['case']['task'];system=task['system'];meta=c['public_source']['raw_meta'];old=c['public_source']['parent_step'];x=inputs(meta,old)
        normal=normal_signature(system,meta,old,x)
        a=p['child']['compact'];b=c['child']['compact']
        ps=signature(system,meta,a,a['candidates'][a['chosen']],normal)
        cs=signature(system,meta,b,b['candidates'][b['chosen']],normal)
        for k in ('receiver','slot','seed','iterations','initial','legal_message','norm'):assert equal(a['candidates'][0][k],b['candidates'][0][k])
        rows.append(dict(system=system,t=c['case']['actual_t'],same_public_input_and_history=True,first_recipe_unchanged=True,
            old_selected_env=ps['env_actions'],new_selected_env=cs['env_actions'],delivery_changed=not equal(ps,cs),
            second_native_response_changed=not equal(signature(system,meta,a,a['candidates'][1],normal),signature(system,meta,b,b['candidates'][1],normal)),
            parent_accepted=p['child']['data']['first_response_retreat_program']['accepted_second'],
            new_accepted=c['child']['data']['first_response_dominance_program']['accepted_second'],
            parent_actual_bound=p['child']['data']['first_response_retreat_program']['actual_team_difference_bound'],
            new_actual_bound=c['child']['data']['first_response_dominance_program']['actual_team_difference_bound'],G='NOT_MEASURED'))
    assert any(r['delivery_changed'] for r in rows)
    C.atomic(OUT/'PAIRED_PAID_EFFECTS.json',dict(status='SAME_FIXED_PUBLIC_HISTORY_SAVED_PARENT_VS_NEW_CHILD',rows=rows,parent_replay=False,
        parent='R83_FIRST_RESPONSE_RETREAT_PROGRAM',parent_source='Original paid prototype differs from frozen R83 only identity/import and duplicate counter correction, as saved FORMAL_SOURCE_EQUIVALENCE.',
        new_analysis_queries=0,environment_calls=0,utc=C.utc()))
    s=(C.ROOT/'first_response_dominance_program.py').read_text('utf-8').replace("PROPOSAL='UNREGISTERED_FIRST_RESPONSE_DOMINANCE_PROGRAM'",f"PROPOSAL='{NAME}'")
    new('first_response_dominance_candidate.py',s)
    s=(C.ROOT/'first_response_dominance_diagnostic.py').read_text('utf-8').replace('import first_response_dominance_program as S','import first_response_dominance_candidate as S')
    new('first_response_dominance_formal_diagnostic.py',s)
    s=(C.ROOT/'test_first_response_dominance_dispatch.py').read_text('utf-8').replace('first_response_dominance_program','first_response_dominance_candidate').replace('first_response_dominance_diagnostic','first_response_dominance_formal_diagnostic').replace('test_first_response_dominance_dispatch','test_first_response_dominance_candidate')
    s=s.replace("OUT=C.ROOT/'diagnostics/FIRST_RESPONSE_DOMINANCE_PROGRAM'","OUT=C.ROOT/'diagnostics/FIRST_RESPONSE_DOMINANCE_PROGRAM/REGISTERED_SCOPE'")
    s=s.replace('began=time.perf_counter();assert','began=time.perf_counter();OUT.mkdir(exist_ok=True);assert')
    new('test_first_response_dominance_candidate.py',s)
    C.atomic(OUT/'HYPOTHESIS_CARD.json',dict(candidate=NAME,parent='R83_FIRST_RESPONSE_RETREAT_PROGRAM',registered=False,
        factor='First-response strict team-distance dominance instead of absolute receiver retreat. All-output groups use old per-receiver retreat group.',
        motivation='Actual R83 complete Nav improvement supports first-response conditioning, but its absolute-retreat admission excludes stopping despite strict relative control. Fixed RIAL remains a miss; broader groups may sacrifice retreat magnitude.',
        hypothesis='A less restrictive behavior region can be attained by native20 under the same domain more often; real G is unknown and could regress.',
        nearest=['R82 normal-relative absolute retreat20','R83 actual-first conditional absolute retreat10','R62/63 postconstruction support scoring'],
        parameters=dict(primary_PGD=20,first_PGD=10,second_PGD=10,step_size=.1,L2=1,receiver_count=1,message_slots=1,gate='ORIGINAL_PHI',TRAIN=False,
            region='min_shared_support_team_distance_vs_paid_first>0 AND immediate_goal_count<=first',
            universal_group='original_R83_per_receiver_group',loss='min(max_desired_Q-max_complement_Q,0)',selection='original minimum nonnegative group gap / maximum slot gradient L2',
            deployment='actual group hit and original strict team bound/goal guard; otherwise paid first; original base fallback when no usable program'),
        evidence=rows,technical_costs=tech['costs'],main='original594 including180, no pruning, no new roots',utc=C.utc()))
    C.atomic(OUT/'PROMOTION_DECISION.json',dict(status='PROMOTE_DOMINANCE_PROGRAM_FOR_ORIGINAL594',parent='R83_FIRST_RESPONSE_RETREAT_PROGRAM',candidate=NAME,
        basis='Source-level one-factor change and real OBS delivery difference; fixed RIAL still fails. A full controlled test of broader feasible behavior regions is warranted, without claiming proxy or guaranteed RIAL gain.',
        risks='OBS fixed response has smaller distance bound (2 to 1); RIAL two technical responses do not establish added control. Complete results, not local tests, decide effectiveness.',
        goal_reached=False,utc=C.utc()))
    print('R84_FORMAL_SOURCE_READY',rows,flush=True)
if __name__=='__main__':main()
