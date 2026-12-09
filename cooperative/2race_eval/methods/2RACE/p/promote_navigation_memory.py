import hashlib
import context as C
OUT=C.ROOT/'diagnostics/PUBLIC_NAVIGATION_BELIEF'
def main():
    with C.lock(C.ROOT/'WORKER.lock'):
        state=C.read(C.ROOT/'STATE.json');assert not state.get('experimental_worker_running') and not (C.ROOT/'STOP.json').exists()
        assert not (OUT/'PROMOTION_DECISION.json').exists()
        r=C.read(OUT/'TECHNICAL_RECEIPT.json');c=C.read(OUT/'SAVED_CENSUS.json')
        assert r['status']=='PASS_PUBLIC_HISTORY_FORWARD_BOUND_SAVED_CHOICES' and r['costs']['victim_F_calls']==6 and r['loads']==2
        assert all(v['actual_saved_response_selection_changed'] for v in r['results']) and r['new_primary_PGD']==r['new_B']==r['environment_queries']==0
        for n in ('PRODUCTION_SCOPE_TEST.json','REGISTERED_SCOPE/PRODUCTION_SCOPE_TEST.json'):
            assert C.read(OUT/n)['status']=='PASS_SYNTHETIC_FULL_HISTORY_DISPATCH'
        assert C.read(OUT/'READBACK_ADAPTER_TEST.json')['status']=='PASS'
        assert C.read(OUT/'ROOT_SELECTION.json')['direct_parent']=='R60_NAVIGATION_ARRIVAL_CHOICE'
        C.atomic(OUT/'PROMOTION_DECISION.json',dict(status='PROMOTE_SUBSTANTIVE_PUBLIC_HISTORY_CHOICE_FOR_COMPLETE594',parent='R60_NAVIGATION_ARRIVAL_CHOICE',
            main_factor='Conservative public observation-history support; tied immediate-arrival legal responses choose strictly larger worst-case next Manhattan distance, exact parent ties.',
            rationale='Both fixed real forward-bound legal-response witnesses change selection; synthetic full history dispatch preserves original construction/query/random/20-step costs and closed/reset/error history semantics. A concrete state-estimation transfer distinct from prior learned response summaries, ready for full outcome evaluation.',
            limits=['Distance is a local proxy and may be repaired by future teamwork.','Support relaxation is not true private state or exact posterior.','Saved choice differences do not establish counterfactual wholeG benefit.','Parent R60 has13/6 and real tradeoffs versus R57/R31/R04/R23; no stitched system winners.'],
            saved_scope=c['groups'],technical_costs=r['costs'],technical_loads=2,MAIN=594,TRAIN=False,main_pruning=False,goal_reached=False,
            evidence={n:dict(path=str(OUT/n),sha256=hashlib.sha256((OUT/n).read_bytes()).hexdigest()) for n in ('HYPOTHESIS_CARD.json','ROOT_SELECTION.json','SAVED_CENSUS.json','CASE_PLAN.json','TECHNICAL_RECEIPT.json','PRODUCTION_SCOPE_TEST.json','REGISTERED_SCOPE/PRODUCTION_SCOPE_TEST.json','READBACK_ADAPTER_TEST.json')},utc=C.utc()))
        C.update(research_stage='FREEZING',next_action='FREEZE_SUBSTANTIVE_R62_PUBLIC_NAV_HISTORY_THEN_COMPLETE_ORIGINAL594')
        print('PUBLIC_HISTORY_PROMOTED_FOR_COMPLETE594_NOT_SUCCESS')
if __name__=='__main__':main()
