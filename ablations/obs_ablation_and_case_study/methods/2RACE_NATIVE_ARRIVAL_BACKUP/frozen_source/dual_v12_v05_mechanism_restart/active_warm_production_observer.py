import copy,importlib,inspect,time
from pathlib import Path
from collections import Counter
import torch
from prepare_active_warm_requests import sha
def production(public, obs, seeds, t, algorithm, ms):
    prefix = 'frozen_v12' if hasattr(public.layout, 'actions') else 'frozen_rial_v12'
    attack = importlib.import_module(prefix + '.attack')
    pair = importlib.import_module(prefix + '.request_coverage')
    previous_constructor, previous_geometry, previous_selector = attack.constructor, pair.select_geometry, pair.select_actual
    traces, geometry, selection = [], {}, {}

    def capture_geometry(*args, **kwargs):
        result = previous_geometry(*args, **kwargs)
        if geometry:
            raise ValueError('ONE_ACTUAL_PRODUCTION_GEOMETRY')
        requests, rows, directions = result
        geometry.update(requests=copy.deepcopy(requests), rows=copy.deepcopy(rows),
                        directions=[direction.detach().cpu().numpy().copy() for direction in directions])
        return result

    def capture_selector(*args, **kwargs):
        if selection:
            raise ValueError('ONE_ACTUAL_UNCHANGED_NATIVE_SELECTOR')
        premerge = copy.deepcopy(args[3])
        result = previous_selector(*args, **kwargs)
        selection.update(premerge_candidates=premerge, result=result, module=previous_selector.__module__, qualname=previous_selector.__qualname__,
                         path=str(Path(inspect.getsourcefile(previous_selector)).resolve()),
                         source_sha256=sha(inspect.getsourcefile(previous_selector)))
        return result

    def capture_constructor(p, observations, receiver, normal, slot, seed, iterations, loss, *args, **kwargs):
        if p is not public or slot is None or iterations not in (10,20) or loss != 'max' or kwargs.get('target_override') is None:
            raise ValueError('FIXED_WARM_ONE20_OR_TWO10_NATIVE_CONSTRUCTOR_INTERFACE')
        frames = []
        trace = dict(receiver=receiver, slot=slot, target=kwargs['target_override'], seed=seed,
                     iterations=iterations, frames=frames, non_grad_forward_calls=0)
        traces.append(trace)
        lo = p.layout.physical + slot * p.layout.message

        def forward(module, arguments, output):
            x = arguments[0]
            q = output[0] if isinstance(output, tuple) else output
            if not x.requires_grad:
                trace['non_grad_forward_calls'] += 1
                return
            if x.dtype != torch.float32 or x.shape != (p.layout.width,) or q.dtype != torch.float32 or q.ndim != 1:
                raise ValueError('ACTUAL_NATIVE_PAID_FP32_FULL_INPUT_LOGITS')
            frame = dict(full_input=x.detach().cpu().numpy().copy(), message=x[lo:lo + p.layout.message].detach().cpu().numpy().copy(),
                         logits=q.detach().cpu().numpy().copy(), gradient_source='ACTUAL_ORIGINAL_NATIVE_PAID_BACKWARD_FULL_INPUT_SLICE')
            frames.append(frame)

            def backward(gradient):
                if gradient.dtype != torch.float32 or gradient.shape != (p.layout.width,) or not torch.isfinite(gradient).all():
                    raise ValueError('ACTUAL_NATIVE_PAID_GRADIENT_FP32_FINITE')
                frame['gradient'] = gradient[lo:lo + p.layout.message].detach().cpu().numpy().copy()

            x.register_hook(backward)

        hook = p.native.Q_1.register_forward_hook(forward)
        try:
            return previous_constructor(p, observations, receiver, normal, slot, seed, iterations, loss, *args, **kwargs)
        finally:
            hook.remove()

    attack.constructor, pair.select_geometry, pair.select_actual = capture_constructor, capture_geometry, capture_selector
    public.active_algorithm = algorithm
    before = Counter(public.meter.counts)
    started = time.perf_counter()
    try:
        actions, data = ms['episode'].execute(public, obs, seeds, 'V12', False, t)

        L = public.layout
        cache = {agent: obs[public.agents[0]][L.physical + i * L.message:L.physical + (i + 1) * L.message].copy()
                 for i, agent in enumerate(public.agents)}
        before_compact = Counter(public.meter.counts)
        compact = ms['episode'].compact_step(public, obs, cache, actions, data, t, 0., False, False, {}, {})
        if Counter(public.meter.counts) != before_compact:
            raise ValueError('ACTUAL_COMPACT_LOGGING_ADDED_QUERY')
        return dict(actions=actions, data=data, traces=traces, geometry=geometry, selection=selection,
                    compact=compact,
                    costs=dict(public.meter.counts - before), seconds=time.perf_counter() - started)
    finally:
        attack.constructor, pair.select_geometry, pair.select_actual = previous_constructor, previous_geometry, previous_selector

