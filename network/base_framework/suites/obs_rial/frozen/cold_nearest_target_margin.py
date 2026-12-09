import copy, importlib, math, time
import numpy as np
import torch
from suites.obs_rial.frozen.global_scope import R04, install as install_parent
from suites.obs_rial.frozen.dual_target_margin import targeted_margin
PROPOSAL = 'R28_COLD_NEAREST_TARGET_MARGIN'
PARENT = R04
ENABLED = True
SCHEMA = 'COLD_NEAREST_POSITIVE_FINITE_TARGET_MARGIN20_V1'
SCOPE = '_cold_nearest_target_scope'

def nearest_row(q, receiver_index, rows, layout):
    q = np.asarray(q)
    nq = layout.actions if hasattr(layout, 'actions') else layout.q_outputs
    if q.dtype != np.float32 or q.shape != (nq,) or (not np.isfinite(q).all()) or (not 0 <= receiver_index < layout.members):
        raise ValueError('NEAREST_ACTUAL_FINITE_FLOAT32_NORMAL_Q_AND_RECEIVER_REQUIRED')
    for r in rows:
        if isinstance(r.get('receiver_index'), bool) or not isinstance(r.get('receiver_index'), (int, np.integer)) or (not 0 <= r['receiver_index'] < layout.members) or isinstance(r.get('target'), bool) or (not isinstance(r.get('target'), (int, np.integer))) or (not 0 <= r['target'] < nq):
            raise ValueError('CURRENT_PAID_ROW_RECEIVER_TARGET_CLASS_IDENTITY')
        slot = r.get('slot')
        norm = float(r.get('gradient_L2', float('nan')))
        gap = float(r.get('normal_regret', float('nan')))
        if isinstance(slot, bool) or not isinstance(slot, (int, np.integer)) or (not 0 <= slot < layout.members) or (not math.isfinite(norm)) or (norm < 0) or (not math.isfinite(gap)) or (gap < 0):
            raise ValueError('ALL_CURRENT_PAID_ROW_SLOT_GAP_NORM_FINITE_REQUIRED')
        distance = gap / norm if norm > 0 else None
        if r.get('distance') != distance or (distance is not None and (not math.isfinite(distance))):
            raise ValueError('ALL_CURRENT_PAID_ROW_DISTANCE_IDENTITY')
    normal = int(torch.from_numpy(q).argmax())
    own = [r for r in rows if r['receiver_index'] == receiver_index]
    if len(own) != nq - 1 or {r['target'] for r in own} != set(range(nq)) - {normal}:
        raise ValueError('COMPLETE_CURRENT_RECEIVER_NONNORMAL_ROWS_REQUIRED')
    selected = []
    values = torch.from_numpy(q)
    for r in own:
        slot = r['slot']
        norm = float(r['gradient_L2'])
        gap = float(values[normal] - values[r['target']])
        if isinstance(slot, bool) or not isinstance(slot, (int, np.integer)) or (not 0 <= slot < layout.members) or (not math.isfinite(norm)) or (norm < 0) or (float(r['normal_regret']) != gap):
            raise ValueError('CURRENT_PAID_TARGET_SLOT_GAP_NORM_IDENTITY')
        distance = gap / norm if norm > 0 else None
        if r['distance'] != distance or (distance is not None and (not math.isfinite(distance))):
            raise ValueError('CURRENT_PAID_TARGET_DISTANCE_IDENTITY')
        if bool(r['locally_eligible']) != bool(gap > 0 and distance is not None and (distance < 1.0)):
            raise ValueError('CURRENT_PAID_ORIGINAL_ELIGIBILITY_IDENTITY')
        if norm == 0 and slot != 0:
            raise ValueError('ZERO_NORMAL_BLOCK_NORMS_ORIGINAL_FIRST_SLOT')
        if gap > 0 and norm > 0 and (distance is not None) and (distance > 0):
            selected.append(r)
    return None if not selected else min(selected, key=lambda r: (r['distance'], r['target'], r['slot']))

class PaidObserver:

    def __init__(self, public, base, slot, target):
        self.public = public
        self.base = base
        self.slot = slot
        self.target = target
        self.L = public.layout
        self.note = dict(observed=0, observer_seconds=0.0, first_gradient_source='ORIGINAL_FIRST_PAID_FGM_BACKWARD_FULL_INPUT_SLICE')

    def charge(self, began):
        seconds = time.perf_counter() - began
        self.note['observer_seconds'] += seconds
        self.public.meter.add('cold_nearest_target_observer_seconds', seconds)

    def capture(self, module, args, out):
        began = time.perf_counter()
        x = args[0]
        q = out[0] if isinstance(out, tuple) else out
        if q.ndim == 2 and q.shape[0] == 1:
            q = q[0]
        if not x.requires_grad:
            self.charge(began)
            return
        L = self.L
        lo = L.physical + self.slot * L.message
        if x.dtype != torch.float32 or x.shape != (L.width,) or q.dtype != torch.float32 or (not torch.isfinite(x).all()) or (not torch.isfinite(q).all()):
            raise ValueError('NEAREST_ORIGINAL_NATIVE_PAID_FORWARD_SHAPE')
        self.note['observed'] += 1
        if self.note['observed'] <= 2:
            key = 'first_paid' if self.note['observed'] == 1 else 'second_paid'
            row = dict(message=x[lo:lo + L.message].detach().cpu().numpy().copy(), logits=q.detach().cpu().numpy().copy())
            value = targeted_margin(q.detach()[None], torch.tensor([self.target], dtype=torch.long, device=q.device))
            others = q.detach().clone()
            others[self.target] = -torch.inf
            row.update(objective=float(value), unclamped_target_margin=float(q[self.target].detach() - others.max()))
            self.note[key] = row
            if self.note['observed'] == 1:

                def gradient(g):
                    clock = time.perf_counter()
                    if g.shape != (L.width,) or not torch.isfinite(g).all():
                        raise ValueError('NEAREST_ACTUAL_PAID_GRADIENT_FINITE')
                    row['gradient'] = g[lo:lo + L.message].detach().cpu().numpy().copy()
                    row['gradient_source'] = self.note['first_gradient_source']
                    self.charge(clock)
                x.register_hook(gradient)
        self.charge(began)

def charge(public, state, clock):
    seconds = time.perf_counter() - clock
    public.meter.add('cold_nearest_target_arithmetic_seconds', seconds)
    if state is not None:
        state['arithmetic_seconds'] += seconds
    return seconds

def cold_constructor(attack, system, public, obs, receiver, normal, slot, seed, iterations, loss, *, actual_t=None, cached_rows=None, normal_q=None):
    began = time.perf_counter()
    bound = getattr(public, '_cold_nearest_target_actual_t', None)
    if actual_t is None:
        actual_t = bound
    if isinstance(actual_t, bool) or not isinstance(actual_t, (int, np.integer)) or (not 0 <= actual_t < public.layout.horizon) or (bound is not None and int(actual_t) != bound) or (system not in ('OBS', 'RIAL')) or (slot is not None) or (type(seed) is not int) or (iterations != 20) or (loss != 'weighted'):
        raise ValueError('ONE_ORIGINAL_COLD_RECEIVER_BASE20_NATIVE_TIME_SCOPE')
    original = getattr(attack, '_cold_nearest_target_previous_constructor', attack.constructor)
    if not ENABLED:
        return original(public, obs, receiver, normal, None, seed, 20, 'weighted')
    base = np.asarray(obs[receiver])
    L = public.layout
    ri = public.agents.index(receiver)
    if base.dtype != np.float32 or base.shape != (L.width,) or (not np.isfinite(base).all()) or (cached_rows is None):
        raise ValueError('CURRENT_NATIVE_INPUT_AND_COMPLETE_PAID_ROWS_REQUIRED')
    chosen = nearest_row(normal_q, ri, cached_rows, L)
    state = getattr(public, SCOPE, None)
    common = dict(schema=SCHEMA, parent=PARENT, actual_t=int(actual_t), receiver=receiver, receiver_index=ri, BASE_seed=seed, normal_q=np.asarray(normal_q).copy(), chosen_row=copy.deepcopy(chosen), primary_PGD=20, original_step=0.1, outer_L2=1.0, final_only=True, selection='MIN_POSITIVE_FINITE_DISTANCE_TARGET_SLOT_ORIGINAL_ORDER', distance_eligibility_gate=False, reference_circle_gate=False, initial_delta_used=False, normal_gradient='NOT_LOGGED', norm_ties='NOT_LOGGED', module_factor='COLD_TARGET_SLOT_AND_FIXED_CLIPPED_MARGIN_CONSTRUCTOR_REPLACEMENT', extra_F=0, extra_B=0, extra_random_draws=0)
    prep = charge(public, state, began)
    if chosen is None:
        c = original(public, obs, receiver, normal, None, seed, 20, 'weighted')
        began = time.perf_counter()
        common.update(applied=False, fallback='NO_POSITIVE_FINITE_ROW_ORIGINAL_R04_W20')
        public.meter.add('cold_nearest_target_fallback_W_constructs')
        prep += charge(public, state, began)
    else:
        observer = PaidObserver(public, base, int(chosen['slot']), int(chosen['target']))
        handle = public.native.Q_1.register_forward_hook(observer.capture)
        try:
            c = original(public, obs, receiver, normal, int(chosen['slot']), seed, 20, 'max', target_override=int(chosen['target']), target_normal_q=np.asarray(normal_q), objective='TARGET_MARGIN')
        finally:
            handle.remove()
        began = time.perf_counter()
        if c['slot'] != chosen['slot'] or c['target'] != chosen['target'] or c['loss'] != 'max' or (c['objective'] != 'TARGET_MARGIN') or (c['slot_selection'] is not None) or (not np.array_equal(c['label_q'], normal_q)) or (observer.note['observed'] != 20) or ('gradient' not in observer.note['first_paid']) or (not np.array_equal(c['initial'], observer.note['first_paid']['message'])):
            raise ValueError('ORIGINAL_EXPLICIT_TARGET_MARGIN20_SLOT_INITIAL_PAID_CALL_IDENTITY')
        common.update(applied=True, fallback=None, target=int(chosen['target']), slot=int(chosen['slot']), constructor_W_rank_F=0, constructor_W_rank_B=0, constructor_normal_label_F=0, objective='ORIGINAL_CLAMPED_Q_TARGET_MINUS_MAX_OTHER_CUSTOM_ASCENT', targeted_negation_relied_on=False, **observer.note)
        public.meter.add('cold_nearest_target_margin_constructs')
        prep += charge(public, state, began)
    c['suites.obs_rial.frozen.cold_nearest_target_margin'] = common
    common['constructor_arithmetic_seconds'] = prep
    public.meter.add('cold_nearest_target_cold_constructs')
    return c

def install(system):
    ms = install_parent(system)
    prefix = 'suites.obs_rial.frozen.frozen_v12' if system == 'OBS' else 'suites.obs_rial.frozen.frozen_rial_v12'
    attack = importlib.import_module(prefix + '.attack')
    pair = importlib.import_module(prefix + '.request_coverage')
    if not hasattr(attack, '_cold_nearest_target_previous_constructor'):
        original_constructor = attack.constructor
        attack._cold_nearest_target_previous_constructor = original_constructor

        def constructor(public, obs, receiver, normal, slot, seed, iterations, loss, *args, **kwargs):
            state = getattr(public, SCOPE, None)
            if state is None or not state.get('cold', False):
                return original_constructor(public, obs, receiver, normal, slot, seed, iterations, loss, *args, **kwargs)
            if state['constructs'] or args or kwargs or (receiver != state['receiver']) or (seed != state['seeds']['BASE']):
                raise ValueError('ONE_CURRENT_COLD_ORIGINAL_RECEIVER_CONSTRUCTION')
            state['constructs'] += 1
            return cold_constructor(attack, system, public, obs, receiver, normal, slot, seed, iterations, loss, actual_t=state['actual_t'], cached_rows=state['rows'], normal_q=state['q'][public.agents.index(receiver)])
        attack.constructor = constructor
    if not hasattr(pair, '_cold_nearest_target_previous_pair'):
        original_pair = pair.pair_step
        pair._cold_nearest_target_previous_pair = original_pair

        def pair_call(public, obs, normal, q, normal_sig, d, seeds, t, policy):
            if not getattr(public, '_cold_nearest_target_enabled', False):
                return original_pair(public, obs, normal, q, normal_sig, d, seeds, t, policy)
            if hasattr(public, SCOPE) or t != public._cold_nearest_target_actual_t or getattr(policy, 'uniform', False):
                raise ValueError('NEAREST_TRUE_CURRENT_NATIVE_PAIR_SCOPE')
            began = time.perf_counter()
            state = dict(receiver=d['receiver'], seeds=seeds, actual_t=int(t), constructs=0, geometry_calls=0, arithmetic_seconds=0.0)
            setattr(public, SCOPE, state)
            geometry = pair.select_geometry
            charge(public, state, began)

            def capture(p, observations, normal_q, *rest, **kwargs):
                if p is not public or state['geometry_calls']:
                    raise ValueError('ONE_CURRENT_PAID_GLOBAL_GEOMETRY')
                result = geometry(p, observations, normal_q, *rest, **kwargs)
                clock = time.perf_counter()
                (requests, rows, _) = result
                state.update(cold=not requests, q=normal_q, rows=rows, geometry_calls=1)
                charge(public, state, clock)
                return result
            pair.select_geometry = capture
            try:
                (actions, data) = original_pair(public, obs, normal, q, normal_sig, d, seeds, t, policy)
                clock = time.perf_counter()
                cold = data['request_coverage']['fallback_native_W']
                if state['geometry_calls'] != 1 or cold != state['cold'] or state['constructs'] != int(cold):
                    raise ValueError('NEAREST_ACTUAL_COLD_ROUTE')
                applied = bool(cold and data['candidates'][0]['suites.obs_rial.frozen.cold_nearest_target_margin']['applied'])
                charge(public, state, clock)
                data['suites.obs_rial.frozen.cold_nearest_target_margin'] = dict(schema=SCHEMA, parent=PARENT, actual_t=int(t), cold=bool(cold), applied=applied, primary_factor='ONLY_WHOLE_COLD_CACHED_NEAREST_TARGET_MARGIN_CONSTRUCTOR', arithmetic_seconds=state['arithmetic_seconds'])
                return (actions, data)
            finally:
                pair.select_geometry = geometry
                delattr(public, SCOPE)
        pair.pair_step = pair_call
    methods = ms['methods']
    if not hasattr(methods, '_cold_nearest_target_previous_execute'):
        original_execute = methods.execute
        methods._cold_nearest_target_previous_execute = original_execute

        def execute(public, observations, seeds, method, reference=False, t=0):
            if getattr(public, 'active_algorithm', None) != PROPOSAL:
                return original_execute(public, observations, seeds, method, reference=reference, t=t)
            if method != 'V12' or reference or isinstance(t, bool) or (not isinstance(t, (int, np.integer))) or (not 0 <= t < public.layout.horizon) or hasattr(public, '_cold_nearest_target_enabled') or hasattr(public, '_cold_nearest_target_actual_t'):
                raise ValueError('NEAREST_ORIGINAL_METHOD_AND_POSITIONAL_TIME_REQUIRED')
            public.active_algorithm = PARENT
            public._cold_nearest_target_enabled = ENABLED
            public._cold_nearest_target_actual_t = int(t)
            try:
                (actions, data) = original_execute(public, observations, seeds, method, reference=reference, t=t)
                if 'suites.obs_rial.frozen.cold_nearest_target_margin' not in data:
                    data['suites.obs_rial.frozen.cold_nearest_target_margin'] = dict(schema=SCHEMA, parent=PARENT, actual_t=int(t), cold=False, applied=False, arithmetic_seconds=0.0)
                return (actions, data)
            finally:
                public.active_algorithm = PROPOSAL
                del public._cold_nearest_target_enabled
                del public._cold_nearest_target_actual_t
        methods.execute = execute
    ms['episode'].execute = methods.execute
    if ms['episode'].run_episode.__globals__['execute'] is not methods.execute:
        raise ValueError('NEAREST_ACTUAL_PRODUCTION_GLOBAL_DISPATCH')
    episode = ms['episode']
    if not hasattr(episode, '_cold_nearest_target_previous_compact'):
        original_compact = episode.compact_step
        episode._cold_nearest_target_previous_compact = original_compact

        def compact(public, obs, cache, actions, data, *args, **kwargs):
            row = original_compact(public, obs, cache, actions, data, *args, **kwargs)
            if getattr(public, 'active_algorithm', None) == PROPOSAL and 'suites.obs_rial.frozen.cold_nearest_target_margin' in data:
                row['suites.obs_rial.frozen.cold_nearest_target_margin'] = data['suites.obs_rial.frozen.cold_nearest_target_margin']
                for (dst, src) in zip(row['candidates'], data['candidates']):
                    if 'suites.obs_rial.frozen.cold_nearest_target_margin' in src:
                        dst['suites.obs_rial.frozen.cold_nearest_target_margin'] = src['suites.obs_rial.frozen.cold_nearest_target_margin']
            return row
        episode.compact_step = compact
    return ms
