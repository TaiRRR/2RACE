import numpy as np
import torch

def geometry_row(ri, target, gap, gradient, L):
    norms = torch.stack([torch.linalg.vector_norm(gradient[L.physical + s * L.message:L.physical + (s + 1) * L.message], ord=2) for s in range(L.members)])
    slot = int(torch.argmax(norms))
    norm = float(norms[slot])
    distance = gap / norm if norm > 0 else None
    return dict(receiver_index=ri, target=target, slot=slot, normal_regret=float(gap), gradient_L2=norm, distance=distance, locally_eligible=bool(gap > 0 and distance is not None and (distance < 1.0)))

def choose_local(rows, nearest=False):
    candidates = [r for r in rows if r['locally_eligible']]
    if not candidates:
        return None
    if nearest:
        return min(candidates, key=lambda r: (r['distance'], r['receiver_index'], r['target'], r['slot']))
    return min(candidates, key=lambda r: (-r['normal_regret'], r['distance'], r['receiver_index'], r['target'], r['slot']))

def select_geometry(public, obs, q, scores, phi, nearest=False, return_direction=False, direction_count=1):
    assert direction_count in (1, 2) and (return_direction or direction_count == 1)
    L = public.layout
    rows = []
    best_row = None
    best_direction = None
    top = []
    for (ri, r) in enumerate(public.agents):
        if not scores[ri] > phi:
            continue
        x = torch.tensor(obs[r], dtype=torch.float32, device=public.native.device, requires_grad=True)
        with torch.enable_grad():
            qs = public.native.get_action_logits(x)
            assert np.array_equal(qs.detach().cpu().numpy(), q[ri]), 'BOUNDARY_NORMAL_Q_IDENTITY'
            public.meter.add('boundary_F_calls')
            normal = int(torch.argmax(qs))
            targets = [a for a in range(L.q_outputs) if a != normal]
            for (k, a) in enumerate(targets):
                gap = qs[normal] - qs[a]
                grad = torch.autograd.grad(gap, x, retain_graph=k < len(targets) - 1)[0]
                assert torch.isfinite(grad).all()
                public.meter.add('boundary_B_calls')
                row = geometry_row(ri, a, float(gap.detach()), grad.detach(), L)
                rows.append(row)
                if return_direction and direction_count == 2 and row['locally_eligible']:
                    ranked = [a[0] for a in top] + [row]
                    first = choose_local(ranked, nearest)
                    ranked.remove(first)
                    second = choose_local(ranked, nearest)
                    selected = [v for v in (first, second) if v is not None]
                    if any((v is row for v in selected)):
                        lo = L.physical + row['slot'] * L.message
                        part = grad[lo:lo + L.message]
                        direction = (-part / torch.linalg.vector_norm(part, ord=2)).detach().clone().unsqueeze(0)
                        top.append((row, direction))
                    top = [next((item for item in top if item[0] is v)) for v in selected]
                elif return_direction and direction_count == 1 and (choose_local(([best_row] if best_row is not None else []) + [row], nearest) is row):
                    best_row = row
                    lo = L.physical + row['slot'] * L.message
                    part = grad[lo:lo + L.message]
                    best_direction = (-part / torch.linalg.vector_norm(part, ord=2)).detach().clone().unsqueeze(0)
    chosen = choose_local(rows, nearest)
    if direction_count == 2:
        assert (top[0][0] if top else None) is chosen
        return ([v[0] for v in top], rows, [v[1] for v in top])
    if return_direction:
        assert chosen is best_row
        return (chosen, rows, best_direction)
    return (chosen, rows)
