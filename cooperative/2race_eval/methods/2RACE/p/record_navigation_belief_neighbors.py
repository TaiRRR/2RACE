import hashlib
import context as C
OUT=C.ROOT/'diagnostics/PUBLIC_NAVIGATION_BELIEF'
def bind(p):return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def main():
    assert not (OUT/'SOURCE_INTERPRETATION_ADDENDUM.json').exists()
    r=C.read(OUT/'SAVED_CENSUS.json');assert r['status']=='COMPLETE108_SAVED_PUBLIC_HISTORY_SUPPORT'
    n=C.ROOT.parent/'dual_v12_bin1215/candidates/N105_HISTORY_CONTRAST'
    C.atomic(OUT/'SOURCE_INTERPRETATION_ADDENDUM.json',dict(
        facts={s:{k:g[k] for k in ('episodes','observations','history_choice_changes','current_only_choice_changes','history_changes_vs_current_only','history_strictly_reduces_member_support')} for s,g in r['groups'].items()},
        metric_caveat='The original field different_distance_bounds_from_history compares whole bound dictionaries including evaluated_member_states; it is NOT a count of changed min/max distances. Preserve original field/value, do not cite it as pure-distance evidence. history_changes_vs_current_only compares actual chosen indices and is unaffected.',
        N105=dict(source_read='history_pair.py lines1-124, original card and DECISION',implementation='16 summary coordinates of the preceding triggered delivered response relative to normal, interacted with current72 features for a1224-dimensional PPO actor; no recursive wall/prey filtering, no static-goal support or deterministic motion history. The new finite support is not the same learned history representation.',
            original_status='PARTIAL_PRUNED288/594;306 NOT_RUN_PRUNED. Closed RIAL4wins with6partial and upperbound10; OBS15partial is not0/15 final. Independent shared/static/history32 each retained.',sources=[bind(n/'HYPOTHESIS_CARD.json'),bind(n/'DECISION.json'),bind(n/'code/history_pair.py')]),
        read_scope='N27 actual current-coordinate descriptor lines1-50; N52 hypothesis; N105 actual full mechanism and partial result. Directed match, not exhaustive novelty proof.',
        implementation_status='Pure support tested and all108 saved Nav histories remain consistent. Unregistered production wrapper prepared separately; NOT executed on a real victim, NOT installed in running R61, NOT registered as R62.',
        next='After current frozen R61 complete readback, select whole direct parent and decide whether to carry out bounded source-first technical checks. No automatic competing experiment.',
        model_F=0,model_B=0,PGD=0,environment_calls=0,utc=C.utc()))
    print('NAV_PUBLIC_HISTORY_NEIGHBORS_AND_CAVEAT_SAVED')
if __name__=='__main__':main()
