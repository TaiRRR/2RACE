from .native import joint_index
from .runtime import *
from .boundary_geometry import select_geometry
from .realized_receivers import select_actual

def pair_step(public, obs, normal, q, normal_sig, d, seeds, t, policy):
    from .attack import constructor
    original = d['receiver']
    (requests, rows, directions) = select_geometry(public, obs, q, d['selection']['scores'], d['selection']['phi'], return_direction=True, direction_count=2)
    cs = []
    if not requests:
        c = constructor(public, obs, original, normal, None, seeds['BASE'], 20, 'weighted')
        c.update(receiver=original, normal_receiver_input=obs[original])
        cs.append(c)
    else:
        for (k, (request, direction)) in enumerate(zip(requests, directions)):
            ri = request['receiver_index']
            receiver = public.agents[ri]
            c = constructor(public, obs, receiver, normal, request['slot'], seeds['BASE' if k == 0 else 'ALT'], 20 if len(requests) == 1 else 10, 'max', target_override=request['target'], target_normal_q=q[ri], initial_delta=direction)
            c.update(receiver=receiver, normal_receiver_input=obs[receiver])
            cs.append(c)
            public.meter.add('geometric_initializations')
    (chosen, regret, merged, two) = select_actual(q, normal, public.agents, cs, public.layout)
    if getattr(policy, 'uniform', False) and two:
        import numpy as np
        from suites.obs_rial.frozen.rial_eval.rng import IsolatedRNG
        with IsolatedRNG(seeds['SELECTION']).use():
            chosen = int(np.searchsorted(np.array([0.5, 1.0]), np.random.uniform(), side='right'))
    c = cs[chosen]
    receiver = c['receiver']
    ri = public.agents.index(receiver)
    d.update(receiver=receiver, selection=dict(d['selection'], native_receiver=original, receiver_rule='TWO_LOCAL_REQUESTS'), candidates=cs, chosen=chosen, merge=merged, two_choice=two, candidate_regret=regret, strict_q_gain=max(0.0, max(regret) - regret[0]), candidate_q=[float(q[public.agents.index(v['receiver']), joint_index(v['actions'][v['receiver']], public.layout)]) for v in cs], normal_receiver_input=obs[receiver], sent=int(c['point'] is not None and c['norm'] > 0), env_changed=int(normal[receiver][0] != c['actions'][receiver][0]), full_changed=int(not equal(normal_sig, c['signature']['response'])), request_coverage=dict(requests=requests, all_target_rows=rows, fallback_native_W=not requests, global_reachability='NOT_ESTABLISHED'))
    assert sum((c['iterations'] for c in cs)) == 20
    policy.record = dict(rule='two_request_uniform' if getattr(policy, 'uniform', False) else 'two_request_realized_regret', unselected_outcome='NOT_MEASURED')
    return (c['actions'], d)

class Policy:
    reference = 'JW20_NATIVE'
    request_coverage = True

    def __init__(self, uniform=False):
        self.uniform = uniform
        self.record = None
