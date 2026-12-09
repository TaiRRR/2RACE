import json
import numpy as np
import torch
from suites.obs_rial.frozen.utils import MultiAgentSystem
from suites.obs_rial.frozen.perturbation_algs.TempoAlgs import CriticalBasedTimingSelection, CriticalStateMaxMinRatio, CriticalStateMaximumLogit
from suites.obs_rial.frozen.frozen_v12.attack import step, constructor
from suites.obs_rial.frozen.frozen_v12.native import response
from suites.obs_rial.frozen.frozen_v12.runtime import equal
from suites.obs_rial.frozen.frozen_v12.request_coverage import Policy
GATES = {'CBTS': CriticalBasedTimingSelection, 'MMR': CriticalStateMaxMinRatio, 'ML': CriticalStateMaximumLogit}
NS_GATE_REVISION = 'NS_NATIVE_ZERO_VARIANCE_NO_TRIGGER_1'

def _ns_zero_variance_compat(gate, agents, qs, receiver, scores):
    diagnostics = []
    for (i, agent) in enumerate(agents):
        q = qs[agent].detach()
        variance = q.var()
        numerator = 3 * (q.mean() - q.median())
        score = float(scores[i])
        finite_q = bool(torch.isfinite(q).all().item())
        exact_equal = q.numel() >= 2 and bool((q == q.reshape(-1)[0]).all().item())
        is_boundary = finite_q and exact_equal and bool((variance == 0).item()) and bool((numerator == 0).item()) and bool(np.isnan(score))
        diagnostics.append(dict(agent=str(agent), q_shape=list(q.shape), q=[repr(float(v)) for v in q.reshape(-1).cpu().tolist()], variance=repr(float(variance)), numerator=repr(float(numerator)), native_score=repr(score), finite_q=finite_q, exact_equal_q=exact_equal, exact_zero_variance_nan=is_boundary))
    bad = [i for (i, s) in enumerate(scores) if not np.isfinite(s)]
    if not bad or type(gate).__name__ != 'CriticalStateNegativeSkew' or (not all((d['finite_q'] for d in diagnostics))) or (not all((diagnostics[i]['exact_zero_variance_nan'] for i in bad))) or (receiver is not None):
        raise ValueError('NONFINITE_NATIVE_GATE_UNEXPLAINED: ' + json.dumps(dict(gate=type(gate).__name__, receiver=receiver, records=diagnostics), ensure_ascii=False, allow_nan=False))
    metrics = torch.stack([gate.get_metric(q) for q in qs.values()])
    if not bool(torch.isnan(metrics.max()).item()) or bool((metrics.max() > gate.threshold).item()):
        raise ValueError('NS_NATIVE_REDUCTION_BEHAVIOUR_CHANGED')
    note = dict(revision=NS_GATE_REVISION, reason='FINITE_EXACT_EQUAL_Q_ZERO_VARIANCE_0_OVER_0', action='PRESERVE_NATIVE_NO_TRIGGER_FOR_THIS_STEP', native_receiver=None, undefined_scores=[diagnostics[i] for i in bad])
    return ([None if i in bad else float(s) for (i, s) in enumerate(scores)], note)

def execute(public, observations, seeds, method, reference=False, t=0):
    if method not in GATES:
        arm = {'CLEAN': 'CLEAN', 'JM': 'JM20_NATIVE', 'JW': 'JW20_NATIVE', 'V12': 'NEW'}[method]
        return step(public, observations, seeds, arm, reference=reference, policy=Policy() if method == 'V12' else None, t=t)
    obs = {a: np.asarray(observations[a], np.float32).copy() for a in public.agents}
    (normal, q) = public.normal(obs)
    sig = response(normal, public.agents)
    gate = GATES[method](public.phis[method])
    with torch.no_grad():
        qs = MultiAgentSystem({a: public.native for a in public.agents}).get_action_logits(obs)
    receiver = gate.select_victim(list(public.agents), qs)
    scores = [float(gate.get_metric(qs[a])) for a in public.agents]
    ns_boundary = None
    if not np.isfinite(scores).all():
        if method != 'NS':
            raise ValueError('NONFINITE_NATIVE_GATE')
        (scores, ns_boundary) = _ns_zero_variance_compat(gate, public.agents, qs, receiver, scores)
    d = dict(q=q, normal_actions=normal, normal_signature=sig, receiver=receiver, selection=dict(scores=scores, phi=public.phis[method], loss='untargeted', gate=type(gate).__name__), candidates=[], chosen=0, merge=False, trigger=receiver is not None, sent=0, env_changed=0, full_changed=0, strict_q_gain=0.0, two_choice=False)
    if method == 'NS':
        d['selection']['ns_gate_revision'] = NS_GATE_REVISION
        if ns_boundary is not None:
            d['selection']['ns_zero_variance_boundary'] = ns_boundary
    if receiver is None:
        return (normal, d)
    c = constructor(public, obs, receiver, normal, None, seeds['BASE'], 20, 'untargeted', reference=reference)
    ri = public.agents.index(receiver)
    d.update(candidates=[c], normal_receiver_input=obs[receiver], candidate_q=[float(q[ri, int(c['actions'][receiver][0])])], sent=int(c['point'] is not None and c['norm'] > 0), env_changed=int(normal[receiver][0] != c['actions'][receiver][0]), full_changed=int(not equal(sig, c['signature']['response'])))
    return (c['actions'], d)
