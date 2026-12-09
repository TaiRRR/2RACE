import copy
import numpy as np
import torch
from suites.obs_rial.frozen.utils import MultiAgentSystem
from suites.obs_rial.frozen.perturbation_algs.TempoAlgs import Jacobian, StratgicallyTimed, WEIGHTED_SCAN_REVISION
from suites.obs_rial.frozen.perturbation_algs.PerturbLocAlgs import RankedMessagePerturb, RandomMessagePerturb
from suites.obs_rial.frozen.perturbation_algs.PerturbCraftAlgs import PGD
from suites.obs_rial.frozen.rial_eval.rng import IsolatedRNG
from .native import resolve, check, response, q_vector, joint_index
from .runtime import equal

def select(public, obs, normal_q, loss, receiver_rule=None):
    L = public.layout
    agents = public.agents
    records = []
    if loss == 'untargeted':
        with torch.no_grad():
            qs = MultiAgentSystem({a: public.native for a in agents}).get_action_logits(obs)
        selector = StratgicallyTimed(public.phis['st'])
        receiver = selector.select_victim(list(agents), qs)
        scores = [float(selector.get_metric(q)) for q in qs.values()]
    else:

        def capture(mod, args, out):
            row = {'q': q_vector(out).detach().cpu().numpy().copy()}
            records.append(row)
            args[0].register_hook(lambda g: row.update(gradient=g.detach().cpu().numpy().copy()))
        hook = public.native.Q_1.register_forward_hook(capture)
        selector = Jacobian(L.physical, L.message, L.members, public.phis[loss], loss)
        try:
            with torch.enable_grad():
                receiver = selector.select_victim(MultiAgentSystem({a: public.native for a in agents}), obs)
        finally:
            hook.remove()
        assert len(records) == L.members and all((np.isfinite(x['gradient']).all() for x in records))
        assert np.array_equal(normal_q, np.stack([x['q'] for x in records]))
        scores = [max((float(torch.from_numpy(x['gradient'])[L.physical + j * L.message:L.physical + (j + 1) * L.message].abs().sum()) for j in range(L.members))) for x in records]
    info = dict(scores=scores, max_score=max(scores), phi=public.phis['st' if loss == 'untargeted' else loss], loss=loss)
    if loss == 'weighted':
        info.update(weighted_scan_numerical_revision=WEIGHTED_SCAN_REVISION, weighted_zero_weight_agents=list(selector.weighted_zero_weight_agents))
    if receiver_rule is not None and receiver is not None:
        assert receiver_rule == 'ELIGIBLE_Q_GAP' and loss == 'weighted'
        from .critical_receiver import choose_receiver
        (j, gaps, eligible) = choose_receiver(normal_q, scores, info['phi'])
        info.update(native_receiver=receiver, receiver_rule=receiver_rule, Q_gaps=gaps, eligible_receivers=eligible)
        receiver = agents[j]
    return (receiver, info)

def constructor(public, obs, receiver, normal, slot, seed, iterations, loss, reference=False, slot_rule=None, init_rule=None, target_override=None, target_normal_q=None, initial_delta=None, trace=None, objective=None):
    public.meter.add('pgd_construct_starts')
    L = public.layout
    base = obs[receiver]
    loc_cls = RandomMessagePerturb if loss == 'untargeted' else RankedMessagePerturb
    generator = PGD(1.0, norm=2, eps_iter=0.1, nb_iter=iterations, loss_method=loss)
    if init_rule is not None:
        assert init_rule == 'ZERO' and loss == 'weighted' and (not reference) and (slot_rule is None)
        from .zero_start import ZeroPGD
        generator = ZeroPGD(1.0, norm=2, eps_iter=0.1, nb_iter=iterations, loss_method=loss)
    craft = loc_cls(generator, L.members, L.physical, L.message, 1)
    objective_fn = None
    if objective is not None:
        assert objective == 'TARGET_MARGIN' and loss == 'max' and (target_override is not None) and (not reference) and (trace is None)
        from .margin_objective import targeted_margin
        objective_fn = targeted_margin
    captures = []
    ranking_grad = []
    ranking_receipt = None

    def capture(mod, args, out):
        if len(captures) < 4:
            if slot_rule is not None and len(captures) == 1:
                args[0].register_hook(lambda g: ranking_grad.append(g.detach().clone()))
            captures.append((args[0].detach().cpu().numpy().copy(), q_vector(out).detach().cpu().numpy().copy()))
    hook = public.native.Q_1.register_forward_hook(capture)
    rng = IsolatedRNG(seed)
    if trace is not None:
        assert not reference
    try:
        with torch.enable_grad(), rng.use():
            if reference:
                raw = craft.perturb(base, public.native)
                actual_slot = int(craft.target_messages[0])
                offset = 0 if loss == 'untargeted' else 2
            else:
                x = torch.tensor(base, dtype=torch.float32, device=public.native.device)
                if slot is None:
                    chosen = craft.select_target_messages(x, public.native)
                    actual_slot = int(chosen[0])
                    offset = 0 if loss == 'untargeted' else 2
                    if slot_rule is not None:
                        assert slot_rule == 'L2' and loss == 'weighted' and (len(ranking_grad) == 1)
                        from .slot_geometry import choose_l2
                        (new_slot, r1, r2) = choose_l2(ranking_grad[0], L)
                        ranking_receipt = dict(rule='L2', native_L1_slot=actual_slot, L2_slot=new_slot, L1=r1, L2=r2)
                        actual_slot = new_slot
                else:
                    actual_slot = int(slot)
                    offset = 0
                craft.target_messages = torch.tensor([actual_slot])
                msg = x[L.physical + actual_slot * L.message:L.physical + (actual_slot + 1) * L.message].unsqueeze(0)
                if trace is not None:
                    if trace.slot is None:
                        trace.slot = actual_slot
                    assert trace.slot == actual_slot

                def model_fn(z):
                    full = craft.combine_function(x, z)
                    qz = public.native.get_action_logits(full)
                    if trace is not None and z.requires_grad:
                        trace.observe(full, qz)
                    return qz.unsqueeze(0)
                if target_override is None:
                    out = craft.craft_method.craft_perturb(model_fn, msg)
                else:
                    assert loss == 'max' and slot is not None and (not reference) and (target_normal_q is not None)
                    out = craft.craft_method.craft_perturb(model_fn, msg, target_action=torch.tensor([target_override], dtype=torch.long, device=public.native.device), **{} if initial_delta is None else {'initial_delta': initial_delta}, **{} if objective_fn is None else {'objective_fn': objective_fn})
                raw = None if out is None else craft.combine_function(x, out).detach().cpu().numpy()
    finally:
        hook.remove()
    public.meter.add('pgd_constructs')
    public.meter.add('pgd_iterations', iterations)
    assert raw is not None, 'Unexpected native PGD None (not ordinary legality rejection)'
    lo = L.physical + actual_slot * L.message
    hi = lo + L.message
    if target_override is None:
        assert len(captures) > offset + 1
        initial = captures[offset + 1][0][lo:hi].copy()
        labelq = captures[offset][1]
    else:
        assert offset == 0 and len(captures) > 0
        initial = captures[0][0][lo:hi].copy()
        labelq = np.asarray(target_normal_q, np.float32).copy()
    (point, legal) = resolve(base, raw, L, actual_slot)
    actual = copy.deepcopy(normal)
    if point is not None:
        if trace is None:
            actual[receiver] = public.native.get_action(point)
        else:
            final_q = []
            final_hook = public.native.Q_1.register_forward_hook(lambda mod, args, out: final_q.append(q_vector(out).detach().cpu().numpy().copy()))
            try:
                actual[receiver] = public.native.get_action(point)
            finally:
                final_hook.remove()
            assert len(final_q) == 1
            trace.finish(point, final_q[0])
    elif trace is not None:
        trace.finish(None, None)
    norm = 0.0 if point is None else check(base, point, L, actual_slot)[0]
    execution_type = 'BASELINE_FALLBACK' if point is None else 'NONZERO_INPUT' if norm > 0 else 'ZERO_INPUT'
    sig = dict(response=response(actual, public.agents, L), execution_type=execution_type)
    return dict(slot=actual_slot, point=point, raw=raw, actions=actual, signature=sig, legal=legal, norm=norm, seed=seed, iterations=iterations, loss=loss, objective=objective, initial=initial, label_q=labelq, slot_selection=ranking_receipt, init_rule='GEOMETRIC_DIRECTION' if initial_delta is not None else init_rule, target=int(target_override) if target_override is not None else int(labelq.argmin()) if loss == 'max' else int(labelq.argmax()) if loss == 'untargeted' else None)

def step(public, observations, seeds, arm, reference=False, policy=None, t=0):
    assert not any((hasattr(public, k) for k in ('env', 'snapshot', 'future', 'reward', 'private_state')))
    obs = {a: np.asarray(observations[a], np.float32).copy() for a in public.agents}
    embeddings = None
    if getattr(policy, 'public_embeddings', False):
        from .effect_gate import normal_with_embeddings
        (normal, q, embeddings) = normal_with_embeddings(public, obs)
    else:
        (normal, q) = public.normal(obs)
    normal_sig = response(normal, public.agents, public.layout)
    d = dict(q=q, normal_actions=normal, normal_signature=normal_sig, receiver=None, selection=None, candidates=[], chosen=0, merge=False, trigger=False, sent=0, env_changed=0, full_changed=0, strict_q_gain=0.0, two_choice=False)
    if embeddings is not None:
        d['normal_embeddings'] = embeddings
    if arm == 'CLEAN':
        return (normal, d)
    source_arm = policy.reference if policy is not None else arm
    loss = 'weighted' if source_arm == 'JW20_NATIVE' else 'untargeted' if source_arm == 'ST20_NATIVE' else 'max'
    (receiver, selection) = select(public, obs, q, loss, getattr(policy, 'receiver_rule', None))
    d.update(receiver=receiver, selection=selection, trigger=receiver is not None)
    if receiver is None:
        return (normal, d)
    if getattr(policy, 'request_coverage', False):
        from .request_coverage import pair_step
        return pair_step(public, obs, normal, q, normal_sig, d, seeds, t, policy)
    if getattr(policy, 'realized_pair', False):
        from .realized_receivers import pair_step
        return pair_step(public, obs, normal, q, normal_sig, d, seeds, t, policy)
    if getattr(policy, 'boundary_geometry', False):
        from .boundary_geometry import boundary_step
        return boundary_step(public, obs, normal, q, normal_sig, d, seeds, t, policy)
    iterations = 10 if source_arm == 'MM10_Q' else 20
    c0 = constructor(public, obs, receiver, normal, None, seeds['BASE'], iterations, loss, reference=reference, slot_rule=getattr(policy, 'slot_rule', None), init_rule=getattr(policy, 'init_rule', None))
    cs = [c0]
    d['candidates'] = cs
    if source_arm == 'MM10_Q':
        c1 = constructor(public, obs, receiver, normal, c0['slot'], seeds['ALT'], 10, 'max')
        cs.append(c1)
        d['merge'] = equal(c0['signature'], c1['signature'])
        ri = public.agents.index(receiver)
        if c1['point'] is not None and (not d['merge']):
            d['two_choice'] = True
            q0 = float(q[ri, joint_index(c0['actions'][receiver], L)])
            q1 = float(q[ri, joint_index(c1['actions'][receiver], L)])
            d['strict_q_gain'] = max(0.0, q0 - q1)
            if q1 < q0:
                d['chosen'] = 1
    d['normal_receiver_input'] = obs[receiver]
    if policy is not None:
        d['chosen'] = policy.choose(public, d, t, seeds['SELECTION'])
    chosen = cs[d['chosen']]
    d['sent'] = int(chosen['point'] is not None and chosen['norm'] > 0)
    d['env_changed'] = int(normal[receiver][0] != chosen['actions'][receiver][0])
    d['full_changed'] = int(not equal(normal_sig, chosen['signature']['response']))
    d['normal_receiver_input'] = obs[receiver]
    d['candidate_q'] = [float(q[public.agents.index(receiver), joint_index(c['actions'][receiver], public.layout)]) for c in cs]
    return (chosen['actions'], d)

def compact(public, d):
    L = public.layout
    rec = {k: d[k] for k in ('q', 'normal_signature', 'receiver', 'selection', 'chosen', 'merge', 'trigger', 'sent', 'env_changed', 'full_changed', 'strict_q_gain', 'two_choice')}
    rec['candidates'] = []
    if d['trigger']:
        rec['normal_receiver_input'] = d['normal_receiver_input']
        rec['candidate_q'] = d['candidate_q']
        if 'candidate_regret' in d:
            rec['candidate_regret'] = d['candidate_regret']
        if 'boundary_geometry' in d:
            rec['boundary_geometry'] = d['boundary_geometry']
        if 'request_coverage' in d:
            rec['request_coverage'] = d['request_coverage']
        for c in d['candidates']:
            lo = L.physical + c['slot'] * L.message
            hi = lo + L.message
            rec['candidates'].append(dict(slot=c['slot'], seed=c['seed'], iterations=c['iterations'], loss=c['loss'], initial=c['initial'], label_q=c['label_q'], target=c['target'], raw_message=c['raw'][lo:hi], legal_message=None if c['point'] is None else c['point'][lo:hi], legality=c['legal'], norm=c['norm'], signature=c['signature'], unselected_outcome='NOT_MEASURED'))
            if c.get('slot_selection') is not None:
                rec['candidates'][-1]['slot_selection'] = c['slot_selection']
            if c.get('init_rule') is not None:
                rec['candidates'][-1]['initialization_rule'] = c['init_rule']
            if c.get('path_selection') is not None:
                rec['candidates'][-1]['path_selection'] = c['path_selection']
            if c.get('objective') is not None:
                rec['candidates'][-1]['objective'] = c['objective']
            if 'receiver' in c:
                rec['candidates'][-1].update(receiver=c['receiver'], normal_receiver_input=c['normal_receiver_input'])
    return rec
