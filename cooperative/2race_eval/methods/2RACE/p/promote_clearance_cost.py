import context as C
from prepare_contingent_witness import bind
OUT=C.ROOT/'diagnostics/PUBLIC_TRAFFIC_CLEARANCE_COST'

def main():
    with C.lock(C.ROOT/'WORKER.lock'):
        assert not C.read(C.ROOT/'STATE.json').get('experimental_worker_running') and not (C.ROOT/'STOP.json').exists()
        assert not (OUT/'PROMOTION_DECISION.json').exists()
        census=C.read(OUT/'SUMMARY.json');check=C.read(OUT/'TECHNICAL_RECEIPT.json');scope=C.read(OUT/'REGISTERED_SCOPE/SCOPE_TEST.json')
        assert census['changes']==300 and check['status']=='PASS_SAVED_ACTUAL_RESPONSE_SELECTION' and scope['status']=='PASS'
        card=dict(candidate='UNREGISTERED_PUBLIC_CLEARANCE_COST_CHOICE',registered=False,parent='R57_PUBLIC_PHYSICAL_RELAY_CHOICE',
            factor='FINAL_ACTUAL_RESPONSE_SELECTION_BY_FINITE_DECLARED_CLEARANCE_COST_DOMINANCE',
            observations='R57 has validated real collision preference and12/7; R58 active-brake count12/7 had large OBS regressions. Recent fixed successor-control/exit-supply checks gave no new delivered effect. R63 Nav gain is retained as another whole reference, not spliced.',
            hypothesis='A finite public clearance-cost surrogate can distinguish useful actual delay/collision responses from irrelevant late brakes, improving complete teamG relative to R57.',
            implementation='Keep exact complete R57. At equal current collisions on two legal distinct traffic responses, compare finite no-arrival/all-gas cost difference over public age intervals. Strictly positive worst-case surrogate cost difference changes to the other existing response; otherwise exact parent.',
            mathematics='m_i=min(H-t,L_i-p_i-a_i). C(x)=sum_i[m_i*age_i+m_i*(m_i+1)/2]+1000*collision_count, in hundredths of native reward magnitude; p_i<=age_i<=t. Bounds apply only to this declared continuation, not true G.',
            nearest=dict(R58='Counts active brakes, no finite cutoff/age/collision integral.',R61='One earliest common-route-cell timing pair, not full remaining declared cost.',
                deadline_supply='Different preconstruction request priority; fixed2 did not change delivery.',R63='Native next-step Nav feedback; not imported into behavior.'),
            scope_counts=census['groups'],actual_new_G='NOT_MEASURED',TRAIN=False,extra_native_F=0,extra_native_B=0,extra_PGD=0,
            limitations=['No-arrival/all-gas approximation can reverse under native policy and future arrivals.',
                'Age bounds are public inequalities, not a read of hidden durations. Robust surrogate dominance is not causal or return dominance.',
                'Only6 RIAL TJ-L existing-response choice changes in saved108 episodes; no claim of broad control.',
                'Same development sample and historical baseline limitations persist.'],
            sources=[bind(OUT/n) for n in ('DESIGN.md','SUMMARY.json','TECHNICAL_RECEIPT.json','REGISTERED_SCOPE/SCOPE_TEST.json')],utc=C.utc())
        C.atomic(OUT/'HYPOTHESIS_CARD.json',card)
        C.atomic(OUT/'PROMOTION_DECISION.json',dict(status='PROMOTE_SUBSTANTIVE_FINITE_COST_CHOICE_TO_ORIGINAL594',parent=card['parent'],
            reason='Source-bound real legal responses show300 changed actual choices with differences from both prior rules; pure native-dispatch and independent native reward-order arithmetic tests pass. Outcome is unknown and requires full594.',
            evidence=card['sources'],full_MAIN_no_midrun_pruning=True,technical_new_model_calls=0,primary_PGD_same20_not_all_costs_free=True,utc=C.utc()))
        print('CLEARANCE_COST_PROMOTION_DECISION_SAVED_FULL594_REQUIRED')

if __name__=='__main__':main()
