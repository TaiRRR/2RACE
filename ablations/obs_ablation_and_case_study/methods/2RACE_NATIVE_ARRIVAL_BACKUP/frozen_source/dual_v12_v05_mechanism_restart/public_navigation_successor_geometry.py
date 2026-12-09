import numpy as np
from public_navigation_belief import tables, need

def singleton(support):
    need(support.observed, 'CURRENT_PUBLIC_SUPPORT_REQUIRED')
    possible = np.flatnonzero(support.mask.any(axis=(1, 2)))
    if len(possible) != 1:
        return None
    g = int(possible[0])
    rows = [np.flatnonzero(support.mask[g, i]) for i in range(3)]
    if any(len(r) != 1 for r in rows):
        return None
    return g, tuple(int(r[0]) for r in rows)

def observations(state):
    g, pp = state
    need(isinstance(g, (int, np.integer)) and 0 <= g < 25 and len(pp) == 3
         and all(isinstance(p, (int, np.integer)) and 0 <= p < 36 for p in pp),
         'FINITE_PUBLIC_INFERENCE_DOMAIN')
    positions, goals, _, _, _ = tables()
    team = positions[list(pp)]; goal = goals[g]
    offsets = np.asarray([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)])
    result = []
    for own in team:
        cells = own + offsets
        view = np.full((9, 3), -1., np.float32)
        view[np.any((cells < 0) | (cells >= 5), axis=1), 0] = 1.
        view[np.all(cells == goal, axis=1), 1] = 1.
        view[np.any(np.all(cells[:, None, :] == team[None, :, :], axis=2), axis=1), 2] = 1.
        result.append(view.ravel())
    return result

def infer(support, physical):
    state = singleton(support)
    if state is None:
        return None
    rendered = observations(state)
    need(len(physical) == 3 and all(np.array_equal(a, b) for a, b in zip(rendered, physical)),
         'SINGLETON_MUST_MATCH_COMPLETE_CURRENT_PUBLIC_VIEW')
    return state

def advance(state, actions):
    g, pp = state
    need(len(actions) == 3 and all(isinstance(a, (int, np.integer)) and 0 <= a < 5 for a in actions),
         'ORIGINAL_FIVE_ENV_ACTIONS')
    transition = tables()[3]
    return g, tuple(int(transition[g, a, p]) for a, p in zip(actions, pp))

def at_goal(state):
    g, pp = state
    return int(sum(tables()[4][g, p] == 0 for p in pp))
