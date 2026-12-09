from research_continuity import after_evaluation

def next_step(summary, *, worker_active=False, user_stop=False, method_valid=True,
              report_complete=False, report_failed=False, reflection_action=None):
    if user_stop:return dict(stage='PAUSED_USER_STOP',action='PRESERVE_EXPLICIT_USER_STOP',launch=False,goal_reached=False)
    if worker_active:return dict(stage='MAIN',action='KEEP_EXISTING_WORKER',launch=False,goal_reached=False)
    base=after_evaluation(summary,method_valid=method_valid)
    if not method_valid:return dict(stage='REPAIRING',action='REPAIR_METHOD_IDENTITY_WITH_NEW_REVISION',launch=False,goal_reached=False)
    if not summary.get('complete'):return dict(stage='EVALUATING',action='RESUME_REGISTERED_MISSING_ONLY',launch=True,goal_reached=False)
    if report_failed or not report_complete:return dict(stage='READBACK',action='REPAIR_OR_FINISH_SAVED_REPORT_ONLY',launch=False,goal_reached=False)
    if base['goal_reached']:return dict(stage='DELIVER',action='FREEZE_AND_DELIVER',launch=False,goal_reached=True)
    if reflection_action:return dict(stage='DESIGNING',action=reflection_action,launch=False,goal_reached=False)
    return dict(stage='REFLECTING',action='REVIEW_REAL_EFFECT_CHAIN_THEN_SELECT_ONE_ACTION',launch=False,goal_reached=False)
