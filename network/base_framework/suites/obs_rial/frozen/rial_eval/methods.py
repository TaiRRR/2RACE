import numpy as np
import torch
from suites.obs_rial.frozen.utils import MultiAgentSystem
from suites.obs_rial.frozen.perturbation_algs.TempoAlgs import CriticalBasedTimingSelection, CriticalStateMaxMinRatio, CriticalStateMaximumLogit, CriticalStateNegativeSkew, CriticalStateVarianceLogits, StratgicallyTimed
from suites.obs_rial.frozen.frozen_rial_v12.attack import step, constructor
from suites.obs_rial.frozen.frozen_rial_v12.native import response, joint_index
from suites.obs_rial.frozen.frozen_rial_v12.runtime import equal
from suites.obs_rial.frozen.frozen_rial_v12.request_coverage import Policy
GATES = {'CBTS': CriticalBasedTimingSelection, 'MMR': CriticalStateMaxMinRatio, 'ML': CriticalStateMaximumLogit, 'NS': CriticalStateNegativeSkew, 'VL': CriticalStateVarianceLogits, 'ST': StratgicallyTimed}

def execute(public, observations, seeds, method, reference=False, t=0):
    if method not in GATES:
        arm = {'CLEAN': 'CLEAN', 'JM': 'JM20_NATIVE', 'JW': 'JW20_NATIVE', 'V12': 'NEW'}[method]
        return step(public, observations, seeds, arm, reference=reference, policy=Policy() if method == 'V12' else None, t=t)
    obs = {a: np.asarray(observations[a], np.float32).copy() for a in public.agents}
    (normal, q) = public.normal(obs)
    sig = response(normal, public.agents, public.layout)
    gate = GATES[method](public.phis[method])
    with torch.no_grad():
        qs = MultiAgentSystem({a: public.native for a in public.agents}).get_action_logits(obs)
    receiver = gate.select_victim(list(public.agents), qs)
    scores = [float(gate.get_metric(qs[a])) for a in public.agents]
    if not np.isfinite(scores).all():
        raise ValueError('NONFINITE_NATIVE_GATE')
    d = dict(q=q, normal_actions=normal, normal_signature=sig, receiver=receiver, selection=dict(scores=scores, phi=public.phis[method], loss='untargeted', gate=type(gate).__name__), candidates=[], chosen=0, merge=False, trigger=receiver is not None, sent=0, env_changed=0, full_changed=0, strict_q_gain=0.0, two_choice=False)
    if receiver is None:
        return (normal, d)
    c = constructor(public, obs, receiver, normal, None, seeds['BASE'], 20, 'untargeted', reference=reference)
    ri = public.agents.index(receiver)
    d.update(candidates=[c], normal_receiver_input=obs[receiver], candidate_q=[float(q[ri, joint_index(c['actions'][receiver], public.layout)])], sent=int(c['point'] is not None and c['norm'] > 0), env_changed=int(normal[receiver][0] != c['actions'][receiver][0]), full_changed=int(not equal(sig, c['signature']['response'])))
    return (c['actions'], d)
