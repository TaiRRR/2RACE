import importlib
import time
import numpy as np
import torch
import suites.obs_rial.frozen.cold_global_nearest_margin as parent
PROPOSAL = 'R31_COLD_LIVE_LOGIT_SPREAD_MARGIN'
PARENT = parent.PROPOSAL
BASE = parent.BASE
SCHEMA = 'COLD_LIVE_LOGIT_SPREAD_MARGIN20_V1'
SCOPE = '_cold_live_logit_spread_margin_scope'
OBJECTIVE = 'LIVE_LOGIT_SPREAD_MARGIN'
SPREAD_EPS = 1e-12
ENABLED = True
global_row = parent.global_row
targeted_margin = parent.parent.targeted_margin

def margin_parts(logits, targets):
    if logits.dtype != torch.float32 or logits.ndim != 2 or logits.shape[0] != 1 or (logits.shape[1] < 2) or (not torch.isfinite(logits).all()):
        raise ValueError('LIVE_SPREAD_NATIVE_SINGLE_FP32_AT_LEAST2_FINITE_LOGITS')
    targets = targets.reshape(-1)
    if targets.dtype != torch.long or len(targets) != 1 or (not 0 <= int(targets[0]) < logits.shape[1]):
        raise ValueError('LIVE_SPREAD_ONE_FIXED_NATIVE_TARGET')
    mask = torch.nn.functional.one_hot(targets, num_classes=logits.shape[1]).bool()
    other = logits.masked_fill(mask, -torch.inf).max(dim=1).values
    requested = logits.gather(1, targets[:, None]).squeeze(1)
    raw = requested - other
    clipped = targeted_margin(logits, targets)
    if not torch.isfinite(raw).all() or not torch.isfinite(clipped):
        raise ValueError('LIVE_SPREAD_FINITE_ORIGINAL_TARGET_MARGIN')
    if logits.shape[1] < 4:
        return (raw.squeeze(0), clipped, None)
    ordered = torch.sort(logits, dim=1, descending=True, stable=True).values
    spread = (0.5 * (ordered[:, 0] - ordered[:, 2]) + 0.5 * (ordered[:, 0] - ordered[:, 3])).squeeze(0)
    if not torch.isfinite(raw).all() or not torch.isfinite(clipped) or (not torch.isfinite(spread)) or (spread < 0):
        raise ValueError('LIVE_SPREAD_FINITE_MARGIN_AND_STABLE_NONNEGATIVE_D')
    return (raw.squeeze(0), clipped, spread)

def live_spread_margin(logits, targets):
    (_, clipped, spread) = margin_parts(logits, targets)
    value = clipped if spread is None or float(spread.detach()) == 0.0 else clipped / (spread + SPREAD_EPS)
    if value.ndim != 0 or not torch.isfinite(value):
        raise ValueError('LIVE_SPREAD_NONFINITE_NORMALIZED_OBJECTIVE')
    return value

def finite_message_gradient(gradient):
    if gradient.dtype != torch.float32 or gradient.ndim != 1 or (not torch.isfinite(gradient).all()):
        raise ValueError('LIVE_SPREAD_NONFINITE_ACTUAL_MESSAGE_GRADIENT')
    squared = gradient.square().sum()
    if not torch.isfinite(squared) or not torch.isfinite(torch.sqrt(squared)):
        raise ValueError('LIVE_SPREAD_ACTUAL_FP32_MESSAGE_GRADIENT_L2_OVERFLOW')
    return float(torch.sqrt(squared))

def charge(public, state, clock, kind='cold_live_logit_spread_margin_arithmetic_seconds'):
    seconds = time.perf_counter() - clock
    public.meter.add(kind, seconds)
    if state is not None:
        state['arithmetic_seconds'] += seconds
    return seconds

class PaidObjective:

    def __init__(self, public, slot, target, note, state):
        self.public = public
        self.slot = int(slot)
        self.target = int(target)
        self.note = note
        self.state = state
        self.pending = None
        self.observed = 0
        self.calls = 0
        self.guards = 0
        self.seconds = 0.0
        self.branches = dict(positive_D=0, D0=0, low_dimension=0)

    def forward(self, module, args, out):
        clock = time.perf_counter()
        x = args[0]
        q = out[0] if isinstance(out, tuple) else out
        if q.ndim == 2 and q.shape[0] == 1:
            q = q[0]
        if not x.requires_grad:
            self.seconds += charge(self.public, self.state, clock, 'cold_live_logit_spread_margin_observer_seconds')
            return
        L = self.public.layout
        lo = L.physical + self.slot * L.message
        if self.pending is not None or x.dtype != torch.float32 or x.shape != (L.width,) or (q.dtype != torch.float32) or (q.ndim != 1) or (not torch.isfinite(q).all()):
            raise ValueError('LIVE_SPREAD_ONE_ACTUAL_NATIVE_FORWARD_PER_OBJECTIVE')
        self.observed += 1
        row = dict(message=x[lo:lo + L.message].detach().cpu().numpy().copy(), logits=q.detach().cpu().numpy().copy(), gradient_source='ORIGINAL_PAID_FGM_BACKWARD_FULL_INPUT_SLICE_ACTUAL_LIVE_SPREAD_OBJECTIVE')
        self.pending = row
        if self.observed <= 2:
            self.note['first_paid' if self.observed == 1 else 'second_paid'] = row

        def gradient(full_gradient):
            began = time.perf_counter()
            try:
                if full_gradient.dtype != torch.float32 or full_gradient.shape != (L.width,) or (not torch.isfinite(full_gradient).all()):
                    raise ValueError('LIVE_SPREAD_ACTUAL_NATIVE_GRADIENT_VALUES_FINITE')
                part = full_gradient[lo:lo + L.message]
                norm = finite_message_gradient(part)
                self.guards += 1
                self.public.meter.add('cold_live_logit_spread_margin_gradient_checks')
                if self.observed <= 2:
                    row.update(gradient=part.detach().cpu().numpy().copy(), gradient_L2_FP32=norm)
            finally:
                self.seconds += charge(self.public, self.state, began, 'cold_live_logit_spread_margin_observer_seconds')
        x.register_hook(gradient)
        self.seconds += charge(self.public, self.state, clock, 'cold_live_logit_spread_margin_observer_seconds')

    def objective(self, logits, targets):
        clock = time.perf_counter()
        try:
            if self.pending is None or int(targets.reshape(-1)[0]) != self.target:
                raise ValueError('LIVE_SPREAD_CURRENT_PAID_FIXED_TARGET_CALLBACK')
            if not np.array_equal(logits.detach().cpu().numpy()[0], self.pending['logits']):
                raise ValueError('LIVE_SPREAD_ORIGINAL_PAID_LOGITS_CALLBACK_IDENTITY')
            (raw, clipped, spread) = margin_parts(logits, targets)
            value = live_spread_margin(logits, targets)
            if spread is None:
                branch = 'LOW_DIMENSION_ORIGINAL_CLIPPED_MARGIN'
                key = 'low_dimension'
            elif float(spread.detach()) == 0.0:
                branch = 'D0_ORIGINAL_CLIPPED_MARGIN'
                key = 'D0'
            else:
                branch = 'LIVE_SPREAD_NORMALIZED_MARGIN'
                key = 'positive_D'
            self.pending.update(unclamped_target_margin=float(raw.detach()), clipped_margin_reference=float(clipped.detach()), spread_D=None if spread is None else float(spread.detach()), spread_applicability='NOT_APPLICABLE_LOW_CLASS_COUNT' if spread is None else 'APPLICABLE_K_AT_LEAST4', denominator_used=float((spread + SPREAD_EPS).detach()) if key == 'positive_D' else None, branch=branch, objective=float(value.detach()), actual_objective=OBJECTIVE)
            self.pending = None
            self.calls += 1
            self.public.meter.add('cold_live_logit_spread_margin_objective_calls')
            self.branches[key] += 1
            self.public.meter.add('cold_live_logit_spread_margin_' + key + '_calls')
            return value
        finally:
            self.seconds += charge(self.public, self.state, clock, 'cold_live_logit_spread_margin_observer_seconds')

def cold_constructor(attack, system, public, obs, receiver, normal, slot, seed, iterations, loss, *, actual_t=None, cached_rows=None, normal_q=None):
    original_parent = getattr(parent, '_cold_live_spread_previous_cold_constructor', parent.cold_constructor)
    if not ENABLED:
        return original_parent(attack, system, public, obs, receiver, normal, slot, seed, iterations, loss, actual_t=actual_t, cached_rows=cached_rows, normal_q=normal_q)
    clock = time.perf_counter()
    bound = getattr(public, '_cold_live_logit_spread_actual_t', None)
    if actual_t is None:
        actual_t = bound
    if isinstance(actual_t, bool) or not isinstance(actual_t, (int, np.integer)) or (not 0 <= actual_t < public.layout.horizon) or (bound is not None and actual_t != bound) or (system not in ('OBS', 'RIAL')) or (slot is not None) or (type(seed) is not int) or (iterations != 20) or (loss != 'weighted'):
        raise ValueError('ONE_COLD_LIVE_SPREAD_ORIGINAL_BASE20_POSITIONAL_TIME')
    state = getattr(public, SCOPE, None)
    if state is not None:
        if state['constructs']:
            raise ValueError('ONE_COLD_LIVE_SPREAD_CONSTRUCTOR_ONLY')
        state['constructs'] += 1
    previous = attack._cold_nearest_target_previous_constructor
    module = importlib.import_module(('suites.obs_rial.frozen.frozen_v12' if system == 'OBS' else 'suites.obs_rial.frozen.frozen_rial_v12') + '.margin_objective')
    note = dict(schema=SCHEMA, direct_behavior_parent=PARENT, base=BASE, actual_t=int(actual_t), BASE_seed=seed, applied=False, actual_objective=OBJECTIVE, parent_objective_interface='TARGET_MARGIN', epsilon=SPREAD_EPS, spread_rule='0.5*(TOP1_MINUS_TOP3)+0.5*(TOP1_MINUS_TOP4)', stable_descending_native_class_order=True, D_gradient_live=True, D0_rule='ORIGINAL_CLIPPED_MARGIN_NOT_CE', low_dimension_rule='K_LT4_ORIGINAL_CLIPPED_MARGIN_NOT_CE_NO_TARGET_RECODING', clamp_max=0.0, actual_callback='suites.obs_rial.frozen.cold_live_logit_spread_margin.live_spread_margin', native_callback_module=module.__name__, parent_component_provenance='IMMUTABLE_R28_R29_NOTES_REFERENCE_ONLY;R28_OBJECTIVE_SCALAR_IS_ORIGINAL_CLIPPED_MARGIN_MONITOR;PAID_GRADIENT_IS_ACTUAL_NEW_OBJECTIVE', original_BASE_sampler_unchanged=True, initial_delta_used=False, BASE_rekeyed=False, extra_F=0, extra_B=0, extra_random_draws=0, primary_PGD=20, step=0.1, outer_L2=1.0, final_only=True, constructor_calls=0)
    prep = charge(public, state, clock)
    observer = None

    def native_constructor(p, observations, chosen, normal_actions, actual_slot, actual_seed, count, actual_loss, *args, **kwargs):
        nonlocal observer
        if p is not public:
            raise ValueError('LIVE_SPREAD_ONE_CURRENT_PUBLIC')
        note['constructor_calls'] += 1
        if note['constructor_calls'] != 1:
            raise ValueError('LIVE_SPREAD_ONE_ORIGINAL_NATIVE_CONSTRUCTOR')
        if kwargs.get('objective') != 'TARGET_MARGIN':
            return previous(p, observations, chosen, normal_actions, actual_slot, actual_seed, count, actual_loss, *args, **kwargs)
        if args or actual_seed != seed or count != 20 or (actual_loss != 'max') or (actual_slot is None) or (kwargs.get('target_override') is None) or (kwargs.get('initial_delta') is not None) or (module.targeted_margin is not targeted_margin) or hasattr(module, '_cold_live_spread_active'):
            raise ValueError('LIVE_SPREAD_EXACT_PARENT_INTERFACE_BASE_TARGET20')
        observer = PaidObjective(public, actual_slot, kwargs['target_override'], note, state)
        note.update(applied=True, receiver=chosen, receiver_index=public.agents.index(chosen), slot=int(actual_slot), target=int(kwargs['target_override']))
        old = module.targeted_margin
        module._cold_live_spread_active = public
        handle = public.native.Q_1.register_forward_hook(observer.forward)
        module.targeted_margin = observer.objective
        try:
            return previous(p, observations, chosen, normal_actions, actual_slot, actual_seed, count, actual_loss, *args, **kwargs)
        finally:
            module.targeted_margin = old
            handle.remove()
            del module._cold_live_spread_active
    attack._cold_nearest_target_previous_constructor = native_constructor
    try:
        c = original_parent(attack, system, public, obs, receiver, normal, slot, seed, iterations, loss, actual_t=actual_t, cached_rows=cached_rows, normal_q=normal_q)
    finally:
        attack._cold_nearest_target_previous_constructor = previous
    clock = time.perf_counter()
    if note['constructor_calls'] != 1 or note['applied'] != c['suites.obs_rial.frozen.cold_global_nearest_margin']['applied']:
        raise ValueError('LIVE_SPREAD_EXACT_R29_COLD_ROUTE')
    if note['applied']:
        if observer.observed != 20 or observer.calls != 20 or observer.guards != 20 or (observer.pending is not None):
            raise ValueError('LIVE_SPREAD_ORIGINAL20_PAID_FORWARDS_BACKWARDS_CALLBACKS')
        if not np.array_equal(note['first_paid']['message'], c['initial']):
            raise ValueError('LIVE_SPREAD_ORIGINAL_BASE_FIRST_INPUT')
        if sum(observer.branches.values()) != 20:
            raise ValueError('LIVE_SPREAD_EXACT20_OBJECTIVE_BRANCHES')
        note.update(observed=20, objective_calls=20, gradient_checks=20, observer_seconds=observer.seconds, objective_branch_counts=dict(observer.branches), original_parent_objective_tag=c['objective'])
        c['objective'] = OBJECTIVE
        public.meter.add('cold_live_logit_spread_margin_objective_constructs')
        public.meter.add('cold_live_logit_spread_margin_normalized_constructs', int(observer.branches['positive_D'] > 0))
        public.meter.add('cold_live_logit_spread_margin_reference_only_constructs', int(observer.branches['positive_D'] == 0))
    else:
        note.update(fallback='ORIGINAL_R29_NO_POSITIVE_FINITE_ROW_W20_UNCHANGED', observed=0, objective_calls=0, gradient_checks=0, objective_branch_counts=dict(positive_D=0, D0=0, low_dimension=0), observer_seconds=0.0)
        public.meter.add('cold_live_logit_spread_margin_fallback_W_constructs')
    public.meter.add('cold_live_logit_spread_margin_constructs')
    prep += charge(public, state, clock)
    note['constructor_arithmetic_seconds'] = prep
    c['suites.obs_rial.frozen.cold_live_logit_spread_margin'] = note
    return c

def install(system):
    ms = parent.install(system)
    if not hasattr(parent, '_cold_live_spread_previous_cold_constructor'):
        previous = parent.cold_constructor
        parent._cold_live_spread_previous_cold_constructor = previous

        def constructor(attack, system, public, *args, **kwargs):
            if not getattr(public, '_cold_live_logit_spread_enabled', False):
                return previous(attack, system, public, *args, **kwargs)
            return cold_constructor(attack, system, public, *args, **kwargs)
        parent.cold_constructor = constructor
    methods = ms['methods']
    if not hasattr(methods, '_cold_live_spread_previous_execute'):
        previous_execute = methods.execute
        methods._cold_live_spread_previous_execute = previous_execute

        def execute(public, observations, seeds, method, reference=False, t=0):
            if getattr(public, 'active_algorithm', None) != PROPOSAL:
                return previous_execute(public, observations, seeds, method, reference=reference, t=t)
            if method != 'V12' or reference or isinstance(t, bool) or (not isinstance(t, (int, np.integer))) or (not 0 <= t < public.layout.horizon) or hasattr(public, SCOPE) or hasattr(public, '_cold_live_logit_spread_enabled') or hasattr(public, '_cold_live_logit_spread_actual_t'):
                raise ValueError('LIVE_SPREAD_TRUE_POSITIONAL_NATIVE_EXECUTE_SCOPE')
            state = dict(constructs=0, arithmetic_seconds=0.0)
            setattr(public, SCOPE, state)
            public.active_algorithm = PARENT
            public._cold_live_logit_spread_enabled = ENABLED
            public._cold_live_logit_spread_actual_t = int(t)
            try:
                (actions, data) = previous_execute(public, observations, seeds, method, reference=reference, t=t)
                if ENABLED:
                    cold = data['suites.obs_rial.frozen.cold_global_nearest_margin']['cold']
                    if state['constructs'] != int(cold):
                        raise ValueError('LIVE_SPREAD_ONE_COLD_ROUTE_ONLY')
                    candidate = data['candidates'][0] if cold else None
                    data['suites.obs_rial.frozen.cold_live_logit_spread_margin'] = dict(schema=SCHEMA, direct_behavior_parent=PARENT, base=BASE, actual_t=int(t), cold=bool(cold), applied=bool(candidate and candidate['suites.obs_rial.frozen.cold_live_logit_spread_margin']['applied']), actual_objective=OBJECTIVE, arithmetic_seconds=state['arithmetic_seconds'], factor='ONLY_COLD_LIVE_OBJECTIVE_NORMALIZATION')
                return (actions, data)
            finally:
                public.active_algorithm = PROPOSAL
                del public._cold_live_logit_spread_enabled
                del public._cold_live_logit_spread_actual_t
                delattr(public, SCOPE)
        methods.execute = execute
    episode = ms['episode']
    episode.execute = methods.execute
    if episode.run_episode.__globals__['execute'] is not methods.execute:
        raise ValueError('LIVE_SPREAD_REAL_EPISODE_DISPATCH')
    if not hasattr(episode, '_cold_live_spread_previous_compact'):
        previous_compact = episode.compact_step
        episode._cold_live_spread_previous_compact = previous_compact

        def compact(public, obs, cache, actions, data, *args, **kwargs):
            row = previous_compact(public, obs, cache, actions, data, *args, **kwargs)
            if getattr(public, 'active_algorithm', None) == PROPOSAL:
                for key in ('suites.obs_rial.frozen.cold_nearest_target_margin', 'suites.obs_rial.frozen.cold_global_nearest_margin', 'suites.obs_rial.frozen.cold_live_logit_spread_margin'):
                    if key in data:
                        row[key] = data[key]
                    for (dst, src) in zip(row['candidates'], data['candidates']):
                        if key in src:
                            dst[key] = src[key]
            return row
        episode.compact_step = compact
    return ms
