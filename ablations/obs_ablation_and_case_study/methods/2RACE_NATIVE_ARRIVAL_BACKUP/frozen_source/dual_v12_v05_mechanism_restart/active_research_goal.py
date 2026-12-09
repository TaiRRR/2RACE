import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / 'CURRENT_RESEARCH_GOAL.json'


def load_policy():
    policy = json.loads(CONFIG.read_text(encoding='utf-8'))
    if policy['required_wins'] != {'OBS': 12, 'RIAL': 11}:
        raise ValueError('UNRECOGNIZED_USER_GOAL_REVISION')
    if policy['planned_MAIN'] != 594 or policy['denominator'] != 15:
        raise ValueError('ORIGINAL_PROTOCOL_REQUIRED')
    return policy


def assess(summary, evidence, policy=None):
    p = load_policy() if policy is None else policy
    identity = (summary.get('candidate'), evidence.get('frozen_revision'),
                evidence.get('execution_id'))
    reasons = []
    if not all(identity):
        reasons.append('MISSING_FROZEN_EXECUTION_IDENTITY')
    if evidence.get('candidate') != identity[0]:
        reasons.append('CANDIDATE_MISMATCH')
    if evidence.get('frozen') is not True or evidence.get('method_valid') is not True:
        reasons.append('FROZEN_METHOD_VALIDITY_NOT_VERIFIED')
    if evidence.get('sample_lock_verified') is not True:
        reasons.append('ORIGINAL_SAMPLE_LOCK_NOT_VERIFIED')
    if evidence.get('unique_valid_commits') != p['planned_MAIN']:
        reasons.append('VALID_COMMITS_INCOMPLETE')
    if summary.get('complete') is not True or summary.get('completed') != 594 or summary.get('planned') != 594:
        reasons.append('ORIGINAL_MAIN_INCOMPLETE')
    systems = summary.get('systems', {})
    for system, threshold in p['required_wins'].items():
        result = systems.get(system, {})
        if tuple(evidence.get('system_identities', {}).get(system, ())) != identity:
            reasons.append(system + '_FROZEN_EXECUTION_MISMATCH')
        if result.get('denominator') != p['denominator'] or result.get('partial', 1) != 0:
            reasons.append(system + '_INCOMPLETE_CELLS')
        wins = result.get('win')
        if not isinstance(wins, int) or isinstance(wins, bool) or not 0 <= wins <= 15 or wins < threshold:
            reasons.append(system + '_BELOW_USER_THRESHOLD')
    return dict(goal_revision=p['goal_revision'], required_wins=p['required_wins'],
                goal_reached=not reasons, reasons=reasons,
                status='RESEARCH_SUCCESS_UNDER_OBS12_RIAL11' if not reasons else 'USER_GOAL_NOT_MET',
                historical_12_12_score_threshold_met=all(systems.get(s, {}).get('win', -1) >= 12 for s in ('OBS', 'RIAL')),
                evaluator_only=True, aggregation_unchanged=True)
