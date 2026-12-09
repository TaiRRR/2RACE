import numpy as np
from public_navigation_belief import tables, need
from public_navigation_arrival import next_goal_flags


def visibility_difference(support, alternative, original):
    need(support.observed and len(alternative) == len(original) == 3, 'CURRENT_PUBLIC_SUPPORT')
    need(all(isinstance(a, (int, np.integer)) and 0 <= a < 5 for a in list(alternative)+list(original)), 'NATIVE_ACTIONS')
    positions, goals, _, transitions, _ = tables()
    bounds = []
    evaluated = 0
    for g in range(25):
        if not support.mask[g].any():
            continue
        low = high = 0
        for i, (a, b) in enumerate(zip(alternative, original)):
            pp = np.flatnonzero(support.mask[g, i])
            need(len(pp) > 0, 'COMMON_GOAL_SUPPORTED_BY_ALL_MEMBERS')
            after_a = positions[transitions[g, int(a), pp]]
            after_b = positions[transitions[g, int(b), pp]]
            da, db = np.abs(after_a-goals[g]), np.abs(after_b-goals[g])
            va = (da.max(axis=1) <= 1) & (da.sum(axis=1) != 0)
            vb = (db.max(axis=1) <= 1) & (db.sum(axis=1) != 0)
            diff = va.astype(np.int64)-vb.astype(np.int64)
            low += int(diff.min()); high += int(diff.max()); evaluated += len(pp)
        bounds.append((g, low, high))
    need(bool(bounds), 'NONEMPTY_PUBLIC_SUPPORT')
    return dict(min_difference=min(b[1] for b in bounds), max_difference=max(b[2] for b in bounds),
                evaluated_member_states=evaluated, supported_goals=len(bounds))


def choice(support, physical, actions, original):
    need(len(actions) == 2 and original in (0, 1), 'TWO_ACTUAL_RESPONSES')
    counts = [sum(next_goal_flags(physical, a)) for a in actions]
    note = dict(original=original, chosen=original, changed=False, current_goal_counts=counts,
                difference=None, reason='UNEQUAL_IMMEDIATE_ARRIVALS_PARENT')
    if counts[0] != counts[1]:
        return original, note
    bound = visibility_difference(support, actions[1-original], actions[original])
    chosen = 1-original if bound['max_difference'] < 0 else original
    note.update(chosen=chosen, changed=chosen != original, difference=bound,
                reason='STRICT_ALL_SUPPORT_ACTIVE_GOAL_VISIBILITY_LOSS' if chosen != original else 'NO_STRICT_VISIBILITY_LOSS_PARENT')
    return chosen, note
