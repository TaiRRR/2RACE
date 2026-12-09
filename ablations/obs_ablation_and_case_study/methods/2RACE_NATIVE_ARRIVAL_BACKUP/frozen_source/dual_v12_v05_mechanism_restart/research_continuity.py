def after_evaluation(summary, method_valid=True):
    if not method_valid or summary.get('method_identity_valid') is False:
        return dict(goal_reached=False,research_stage='REPAIRING',next_action='REPAIR_EXACT_IDENTITY_OR_METHOD_ERROR')
    if not summary.get('complete'):
        return dict(goal_reached=False,research_stage='EVALUATING',next_action='RESUME_ONLY_REGISTERED_MISSING_TASKS')
    systems=summary['systems']
    success=all(systems[s].get('win') is not None and systems[s]['win']>=12 and
                not systems[s].get('partial',0) and not systems[s].get('invalid',0) for s in ('OBS','RIAL'))
    return dict(goal_reached=success,research_stage='DELIVER' if success else 'REFLECTING',
                next_action='FREEZE_AND_DELIVER' if success else 'REVIEW_REAL_EFFECT_CHAIN_THEN_NEXT_HYPOTHESIS')


def when_idle(goal_reached, context_clear=True, mechanism_clear=True):
    if goal_reached:return 'DELIVER','FREEZE_AND_DELIVER'
    if not context_clear:return 'CONTEXT_REFRESH','READ_SHORT_STATE_DIRECT_PARENT_AND_REQUIRED_EVIDENCE_THEN_CONTINUE'
    if not mechanism_clear:return 'ANALYSING','EXECUTE_FOCUSED_DISTINGUISHING_ANALYSIS_OR_DIAGNOSTIC'
    return 'DESIGNING','WRITE_PROSPECTIVE_HYPOTHESIS_AND_IMPLEMENT'


def reflection_due(valid_new_mechanisms):
    return valid_new_mechanisms>0 and valid_new_mechanisms%4==0
