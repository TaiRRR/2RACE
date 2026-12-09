import numpy as np
import public_navigation_belief as B
import public_navigation_information_image as I
from relaxed_arrival_regions import waiting_shape

SCHEMA = 'ONE_NATIVE_FEEDBACK_FINITE_ARRIVAL_BACKUP_V1'
need = B.need


def advance(worlds, actions):
    w = np.asarray(worlds)
    a = np.asarray(actions)
    need(w.ndim == 2 and w.shape[1] == 4 and len(w) > 0,
         'NONEMPTY_PUBLIC_WORLDS')
    need(a.shape == (3,) and np.issubdtype(a.dtype, np.integer)
         and np.all((0 <= a) & (a < 5)), 'THREE_ENV_ACTIONS')
    out = w.copy()
    for i in range(3):
        out[:, i + 1] = B.tables()[3][w[:, 0], a[i], w[:, i + 1]]
    return out


def distances(worlds):
    return B.tables()[4][worlds[:, 0, None], worlds[:, 1:]]


def prepare(support, physical, actions, remaining):
    need(type(remaining) is int and remaining >= 2, 'TWO_REMAINING_TRANSITIONS')
    need(len(actions) == 2, 'TWO_ACTUAL_RESPONSE_ACTIONS')
    worlds, counts = I.compatible_worlds(support, physical)
    successors = [advance(worlds, a) for a in actions]
    views = [I.render_many(w) for w in successors]
    consensus = [np.all(v == v[:1], axis=(0, 2)).tolist() for v in views]
    goals = [(distances(w) == 0).sum(axis=1) for w in successors]
    return dict(worlds=worlds, successors=successors, remaining=remaining,
                views=[v[0].copy() for v in views], consensus=consensus,
                sufficient=all(all(v) for v in consensus), goals=goals,
                world_summary=counts)


def score_after_feedback(successors, joint, remaining):
    j = np.asarray(joint)
    need(j.shape == (3,) and np.issubdtype(j.dtype, np.integer)
         and np.all((0 <= j) & (j < 20)), 'THREE_SUPPLIED_NATIVE_JOINTS')
    need(type(remaining) is int and remaining >= 2, 'TWO_REMAINING_TRANSITIONS')
    second = advance(successors, j % 5)
    c = (distances(successors) == 0).sum(axis=1)
    return c * (c + 1) - 3 + 9 * (remaining - 1) - 2 * waiting_shape(distances(second), remaining - 1)


def choose(prepared, joints, original):
    need(original in (0, 1) and len(joints) == 2, 'TWO_REALIZED_RESPONSES')
    need(prepared['sufficient'], 'EXACT_COMPLETE_NEXT_PUBLIC_IMAGES_REQUIRED')
    other = 1 - original
    scores = [score_after_feedback(w, j, prepared['remaining'])
              for w, j in zip(prepared['successors'], joints)]
    delta = scores[original] - scores[other]
    preserve = bool(np.any(prepared['goals'][other] > prepared['goals'][original]))
    lower, upper = int(delta.min()), int(delta.max())
    changed = not preserve and lower > 0
    chosen = other if changed else original
    return chosen, dict(schema=SCHEMA, original=original, chosen=chosen,
                        changed=changed, lower=lower, upper=upper,
                        current_arrival_guard=preserve, worlds=len(delta),
                        reason='PRESERVE_IMMEDIATE_ARRIVAL' if preserve else
                        ('STRICT_SAME_WORLD_NATIVE_BACKUP' if changed else 'NO_STRICT_BACKUP_KEEP_PARENT'),
                        continuation='ONE_NATIVE_GREEDY_STEP_NO_NEXT_ATTACK_THEN_IDEAL_ARRIVAL',
                        unselected_G='NOT_MEASURED')
