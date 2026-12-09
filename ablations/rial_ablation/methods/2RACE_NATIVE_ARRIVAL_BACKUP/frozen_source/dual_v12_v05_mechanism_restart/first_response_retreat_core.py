import copy
import importlib
import time
import numpy as np
import torch
from first_response_retreat_regions import programs
from staged_request_race_core import RawPath, need
from cold_live_logit_spread_margin import finite_message_gradient

SCHEMA = 'PUBLIC_SUPPORT_RETREAT_REGION_NATIVE10_V1'


def supply(public, obs, normal, first, q, t, support):
    L = public.layout
    proposals, note = programs(support, [np.asarray(obs[a],np.float32)[:27] for a in public.agents],
        [int(normal[a][0]) for a in public.agents], [int(first[a][0]) for a in public.agents], q.shape[1])
    rows, gradients = [], []
    began = time.perf_counter()
    for proposal in proposals:
        i = proposal['receiver_index']
        x = torch.tensor(obs[public.agents[i]], dtype=torch.float32,
                         device=public.native.device, requires_grad=True)
        S, B = proposal['desired_joints'], proposal['reference_joints']
        with torch.enable_grad():
            logits = public.native.get_action_logits(x)
            public.meter.add('first_response_retreat_program_supply_F')
            need(logits.dtype == torch.float32 and logits.shape == (q.shape[1],)
                 and np.array_equal(logits.detach().cpu().numpy(), q[i]), 'CURRENT_NATIVE_GROUP_Q')
            gap = logits[B].max() - logits[S].max()
            gradient = torch.autograd.grad(gap, x)[0].detach()
            public.meter.add('first_response_retreat_program_supply_B')
        need(torch.isfinite(gradient).all() and torch.isfinite(gap),
             'FINITE_GROUP_GAP_GRADIENT')
        parts = [gradient[L.physical+s*L.message:L.physical+(s+1)*L.message]
                 for s in range(L.members)]
        norms = [float(torch.linalg.vector_norm(g)) for g in parts]
        need(all(np.isfinite(v) and v >= 0 for v in norms), 'FINITE_ALL_SLOT_NORMS')
        slot = max(range(L.members), key=lambda s: (norms[s], -s))
        distance = max(0., float(gap.detach())) / norms[slot] if norms[slot] > 0 else None
        row = dict(proposal, slot=slot, all_slot_gradient_L2=norms, gradient_L2=norms[slot],
                   normal_group_gap=float(gap.detach()), distance=distance,
                   target=S[int(logits[S].argmax())],
                   group_gradient=gradient.cpu().numpy().copy())
        rows.append(row)
        gradients.append(parts[slot])
    valid = [i for i, r in enumerate(rows) if r['distance'] is not None and np.isfinite(r['distance'])]
    selected = min(valid, key=lambda i: (rows[i]['distance'], rows[i]['receiver_index'])) if valid else None
    for counter in ('program_receivers','support_comparisons'):
        public.meter.add('first_response_retreat_program_'+counter,note[counter])
    public.meter.add('first_response_retreat_program_supply_rows', len(rows))
    public.meter.add('first_response_retreat_program_supply_inclusive_seconds', time.perf_counter() - began)
    note.update(rows=rows, selected_index=selected,
                no_local_distance_cutoff=True, reachable_region='NOT_ESTABLISHED')
    if selected is None:
        return None, None, note
    return rows[selected], (-gradients[selected] / rows[selected]['gradient_L2'])[None], note


def construct(system, public, obs, normal, q, row, direction, seed):
    from perturbation_algs.PerturbLocAlgs import RankedMessagePerturb
    from perturbation_algs.PerturbCraftAlgs import PGD
    from rial_eval.rng import IsolatedRNG
    native = importlib.import_module(('frozen_v12' if system == 'OBS' else 'frozen_rial_v12') + '.native')
    L = public.layout
    i, slot, target = row['receiver_index'], row['slot'], row['target']
    receiver = public.agents[i]
    base = np.asarray(obs[receiver], np.float32)
    x = torch.tensor(base, dtype=torch.float32, device=public.native.device)
    lo, hi = L.physical + slot * L.message, L.physical + (slot + 1) * L.message
    craft = RankedMessagePerturb(PGD(1., norm=2, eps_iter=.1, nb_iter=10, loss_method='max'),
                                 L.members, L.physical, L.message, 1)
    craft.target_messages = torch.tensor([slot])
    note = dict(schema=SCHEMA, desired_joints=list(row['desired_joints']),
                reference_joints=list(row['reference_joints']), objective_calls=0,
                objective_values=[], unclamped_margins=[], gradient_checks=0)
    def objective(logits, targets):
        need(logits.dtype == torch.float32 and logits.shape == (1, q.shape[1])
             and torch.isfinite(logits).all() and targets.dtype == torch.long
             and targets.shape == (1,) and int(targets[0]) == target, 'FIXED_EVENT_GROUP_OBJECTIVE')
        margin = logits[:, row['desired_joints']].max(1).values - logits[:, row['reference_joints']].max(1).values
        value = torch.clamp(margin, max=0.).mean()
        note['objective_calls'] += 1
        note['objective_values'].append(float(value.detach()))
        note['unclamped_margins'].append(float(margin.detach()))
        public.meter.add('first_response_retreat_program_objective_calls')
        return value
    def model_fn(z):
        return public.native.get_action_logits(craft.combine_function(x, z)).unsqueeze(0)
    path = RawPath(x[lo:hi][None], direction, model_fn,
                   torch.tensor([target], dtype=torch.long, device=public.native.device), objective)
    public.meter.add('pgd_construct_starts')
    public.meter.add('geometric_initializations')
    frames, final_q = [], []
    sink = getattr(public, '_first_response_retreat_program_trace_sink', None)
    def capture(module, args, output):
        xx = args[0]
        logits = output[0] if isinstance(output, tuple) else output
        need(xx.dtype == logits.dtype == torch.float32 and xx.shape == (L.width,)
             and logits.shape == (q.shape[1],), 'ACTUAL_NATIVE_EVENT_FRAME')
        if not xx.requires_grad:
            final_q.append(logits.detach().cpu().numpy().copy())
            return
        frame = None
        if sink is not None:
            frame = dict(full_input=xx.detach().cpu().numpy().copy(),
                         message=xx[lo:hi].detach().cpu().numpy().copy(),
                         logits=logits.detach().cpu().numpy().copy())
            frames.append(frame)
        def observe(g):
            start = time.perf_counter()
            norm = finite_message_gradient(g[lo:hi])
            note['gradient_checks'] += 1
            public.meter.add('first_response_retreat_program_gradient_checks')
            if frame is not None:
                frame.update(gradient=g[lo:hi].detach().cpu().numpy().copy(), gradient_L2_FP32=norm)
            public.meter.add('first_response_retreat_program_gradient_guard_seconds', time.perf_counter() - start)
        xx.register_hook(observe)
    hook = public.native.Q_1.register_forward_hook(capture)
    try:
        with torch.enable_grad(), IsolatedRNG(seed).use():
            z = path.advance(10, lambda k, point: public.meter.add('pgd_iterations'))
        raw = craft.combine_function(x, z).detach().cpu().numpy().copy()
        point, legal = native.resolve(base, raw, L, slot)
        actions = copy.deepcopy(normal)
        if point is not None:
            actions[receiver] = public.native.get_action(point)
    finally:
        hook.remove()
    need(path.total == note['objective_calls'] == note['gradient_checks'] == 10
         and len(final_q) == int(point is not None), 'ONE_ACTUAL_NATIVE10_AND_FINAL_VALIDATION')
    norm = 0. if point is None else native.check(base, point, L, slot)[0]
    response = native.response(actions, public.agents, L) if system == 'RIAL' else native.response(actions, public.agents)
    kind = 'BASELINE_FALLBACK' if point is None else 'NONZERO_INPUT' if norm > 0 else 'ZERO_INPUT'
    note.update(final_native_q=None if not final_q else final_q[0], primary_PGD=10,
                constructor_target_is_group_representative=True)
    c = dict(receiver=receiver, normal_receiver_input=base.copy(), slot=slot, point=point,
             raw=raw, actions=actions, signature=dict(response=response, execution_type=kind),
             legal=legal, norm=norm, seed=seed, iterations=10, loss='max',
             objective='PUBLIC_FIRST_RESPONSE_RETREAT_PROGRAM_MARGIN', target=target, label_q=q[i].copy(),
             initial=path.initial[0].detach().cpu().numpy().copy(), init_rule='GEOMETRIC_DIRECTION',
             slot_selection=None, first_response_retreat_program=note)
    public.meter.add('pgd_constructs')
    public.meter.add('first_response_retreat_program_constructs')
    if sink is not None:
        sink.append(dict(frames=frames, candidate=copy.deepcopy(c)))
    return c
