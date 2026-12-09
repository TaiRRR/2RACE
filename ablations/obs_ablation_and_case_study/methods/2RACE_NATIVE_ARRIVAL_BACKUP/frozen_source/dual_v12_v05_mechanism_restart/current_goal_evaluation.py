from active_research_goal import assess, load_policy


def provisional_evaluate(*args, **kwargs):
    from evaluation import evaluate
    result = evaluate(*args, **kwargs)
    policy = load_policy()
    result['historical_12_12_pass_goal'] = result['pass_goal']
    result.update(goal_revision=policy['goal_revision'], required_wins=policy['required_wins'],
                  pass_goal=False, method_identity_valid=None,
                  status='COMPLETE_PENDING_NATIVE_AUDIT' if result['complete'] else 'EVALUATING')
    return result


def finalize(summary, evidence):
    decision = assess(summary, evidence)
    summary.update(goal_revision=decision['goal_revision'], required_wins=decision['required_wins'],
                   pass_goal=decision['goal_reached'], method_identity_valid=evidence.get('method_valid'),
                   current_goal_evidence=evidence, goal_decision=decision,
                   status=decision['status'])
    defects = [r for r in decision['reasons'] if not r.endswith('_BELOW_USER_THRESHOLD')]
    if defects:
        incomplete_only = set(defects) <= {'VALID_COMMITS_INCOMPLETE', 'ORIGINAL_MAIN_INCOMPLETE',
                                           'OBS_INCOMPLETE_CELLS', 'RIAL_INCOMPLETE_CELLS'}
        stage = 'EVALUATING' if incomplete_only else 'REPAIRING'
        action = 'RESUME_ONLY_REGISTERED_MISSING_TASKS' if incomplete_only else 'REPAIR_EXACT_IDENTITY_OR_METHOD_ERROR'
    else:
        stage = 'DELIVER' if decision['goal_reached'] else 'REFLECTING'
        action = 'SAVE_SUCCESS_UNDER_OBS12_RIAL11' if decision['goal_reached'] else 'REFLECT_AND_IMPLEMENT_NEXT_R84_LINE_MECHANISM'
    return dict(goal_reached=decision['goal_reached'], goal_revision=decision['goal_revision'],
                research_stage=stage, next_action=action)


def install_for_new_finite_runner(runner, goal_revision):
    if goal_revision != load_policy()['goal_revision']:
        raise ValueError('CURRENT_GOAL_REVISION_BINDING')
    if hasattr(runner, '_historical_goal_evaluate'):
        raise ValueError('NO_DUPLICATE_GOAL_ADAPTER')
    runner._historical_goal_evaluate = runner.evaluate
    runner.evaluate = provisional_evaluate
