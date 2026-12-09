from .runtime import equal

def select_actual(q, normal_actions, agents, cs):
    values = []
    for c in cs:
        r = c['receiver']
        i = agents.index(r)
        values.append(float(q[i, int(normal_actions[r][0])] - q[i, int(c['actions'][r][0])]))
    merged = len(cs) == 2 and equal(cs[0]['signature'], cs[1]['signature'])
    valid_second = len(cs) == 2 and cs[1]['point'] is not None and (not merged)
    chosen = 1 if valid_second and values[1] > values[0] else 0
    return (chosen, values, merged, valid_second)
