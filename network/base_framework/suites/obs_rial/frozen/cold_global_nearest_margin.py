import copy, importlib, time
import numpy as np
import suites.obs_rial.frozen.cold_nearest_target_margin as parent
PROPOSAL = 'R29_COLD_GLOBAL_NEAREST_MARGIN'
PARENT = parent.PROPOSAL
BASE = parent.PARENT
SCHEMA = 'COLD_GLOBAL_NEAREST_MARGIN20_V1'
SCOPE = '_cold_global_nearest_scope'
ENABLED = True

def global_row(q, rows, L):
    q = np.asarray(q)
    nq = L.actions if hasattr(L, 'actions') else L.q_outputs
    if q.dtype != np.float32 or q.shape != (L.members, nq) or (not np.isfinite(q).all()):
        raise ValueError('ORIGINAL_ALL_RECEIVER_FLOAT32_NORMAL_Q_REQUIRED')
    candidates = [parent.nearest_row(q[ri], ri, rows, L) for ri in range(L.members)]
    candidates = [row for row in candidates if row is not None]
    return None if not candidates else min(candidates, key=lambda r: (r['distance'], r['receiver_index'], r['target'], r['slot']))

def charge(public, state, clock):
    seconds = time.perf_counter() - clock
    public.meter.add('cold_global_nearest_margin_arithmetic_seconds', seconds)
    if state is not None:
        state['arithmetic_seconds'] += seconds
    return seconds

def cold_constructor(attack, system, public, obs, receiver, normal, slot, seed, iterations, loss, *, actual_t=None, cached_rows=None, normal_q=None):
    began = time.perf_counter()
    bound = getattr(public, '_cold_global_nearest_actual_t', None)
    if actual_t is None:
        actual_t = bound
    if isinstance(actual_t, bool) or not isinstance(actual_t, (int, np.integer)) or (not 0 <= actual_t < public.layout.horizon) or (bound is not None and int(actual_t) != bound) or (system not in ('OBS', 'RIAL')) or (receiver not in public.agents) or (slot is not None) or (type(seed) is not int) or (iterations != 20) or (loss != 'weighted'):
        raise ValueError('ONE_ORIGINAL_COLD_BASE20_AND_TRUE_NATIVE_TIME_REQUIRED')
    q = np.asarray(normal_q)
    ri = public.agents.index(receiver)
    if not ENABLED:
        return parent.cold_constructor(attack, system, public, obs, receiver, normal, None, seed, 20, 'weighted', actual_t=actual_t, cached_rows=cached_rows, normal_q=q[ri])
    selected = global_row(q, cached_rows, public.layout)
    original = parent.nearest_row(q[ri], ri, cached_rows, public.layout)
    chosen_ri = ri if selected is None else int(selected['receiver_index'])
    chosen = public.agents[chosen_ri]
    state = getattr(public, SCOPE, None)
    note = dict(schema=SCHEMA, direct_behavior_parent=PARENT, base=BASE, actual_t=int(actual_t), BASE_seed=seed, original_W_receiver=receiver, original_W_receiver_index=ri, chosen_receiver=chosen, chosen_receiver_index=chosen_ri, original_same_receiver_row=copy.deepcopy(original), global_row=copy.deepcopy(selected), selected_normal_q=q[chosen_ri].copy(), all_receiver_q_source='CURRENT_ORIGINAL_PAID_NORMAL_FLOAT32_MATRIX', selection='MIN_POSITIVE_FINITE_DISTANCE_RECEIVER_INDEX_TARGET_SLOT', receiver_changed=chosen != receiver, applied=selected is not None, global_distance_tied_rows=0 if selected is None else sum((row['normal_regret'] > 0 and row['gradient_L2'] > 0 and (row['distance'] == selected['distance']) for row in cached_rows)), primary_PGD=20, step=0.1, outer_L2=1.0, final_only=True, single_receiver=True, single_slot=True, distance_eligibility_gate=False, receiver_phi_gate=False, reference_circle_gate=False, initial_delta_used=False, extra_F=0, extra_B=0, extra_random_draws=0, BASE_rekeyed_by_receiver=False, factor='ONLY_COLD_RECEIVER_CACHED_NEAREST_SEARCH_DOMAIN_ALL_ALLOWED_MEMBERS', parent_component='IMMUTABLE_R28_CONSTRUCTOR_RECIPE_NOTE_PARENT_R04_IS_COMPONENT_PROVENANCE')
    prep = charge(public, state, began)
    c = parent.cold_constructor(attack, system, public, obs, chosen, normal, None, seed, 20, 'weighted', actual_t=actual_t, cached_rows=cached_rows, normal_q=q[chosen_ri])
    began = time.perf_counter()
    component = c['suites.obs_rial.frozen.cold_nearest_target_margin']
    if component['receiver'] != chosen or component['receiver_index'] != chosen_ri or component['actual_t'] != actual_t or (component['BASE_seed'] != seed) or (not np.array_equal(component['normal_q'], q[chosen_ri])) or (component['chosen_row'] != selected) or (component['applied'] != (selected is not None)):
        raise ValueError('IMMUTABLE_R28_RECIPE_GLOBAL_RECEIVER_TARGET_SLOT_IDENTITY')
    note['fallback'] = 'ALL_ALLOWED_ROWS_NO_POSITIVE_FINITE_ORIGINAL_R04_W20' if selected is None else None
    if selected is not None and (c['target'] != selected['target'] or c['slot'] != selected['slot']):
        raise ValueError('GLOBAL_SELECTED_NATIVE_TARGET_SLOT_REQUIRED')
    public.meter.add('cold_global_nearest_margin_constructs')
    public.meter.add('cold_global_nearest_margin_decisions')
    public.meter.add('cold_global_nearest_margin_receiver_changes', int(chosen != receiver))
    if selected is None:
        public.meter.add('cold_global_nearest_margin_fallback_W_constructs')
    else:
        public.meter.add('cold_global_nearest_margin_margin_constructs')
    prep += charge(public, state, began)
    note['constructor_arithmetic_seconds'] = prep
    c['suites.obs_rial.frozen.cold_global_nearest_margin'] = note
    c.update(receiver=chosen, normal_receiver_input=obs[chosen])
    return c

def install(system):
    ms = parent.install(system)
    prefix = 'suites.obs_rial.frozen.frozen_v12' if system == 'OBS' else 'suites.obs_rial.frozen.frozen_rial_v12'
    attack = importlib.import_module(prefix + '.attack')
    pair = importlib.import_module(prefix + '.request_coverage')
    if not hasattr(attack, '_cold_global_nearest_previous_constructor'):
        parent_constructor = attack.constructor
        attack._cold_global_nearest_previous_constructor = parent_constructor

        def constructor(public, obs, receiver, normal, slot, seed, iterations, loss, *args, **kwargs):
            state = getattr(public, SCOPE, None)
            if state is None or not state.get('cold', False):
                return parent_constructor(public, obs, receiver, normal, slot, seed, iterations, loss, *args, **kwargs)
            inherited = getattr(public, parent.SCOPE, None)
            if state['constructs'] or args or kwargs or (receiver != state['original_receiver']) or (seed != state['seeds']['BASE']) or (inherited is None) or (not inherited['cold']) or inherited['constructs'] or (inherited['receiver'] != receiver):
                raise ValueError('ONE_COLD_PARENT_R28_SCOPE_AND_ORIGINAL_BASE_CALL')
            state['constructs'] += 1
            inherited['constructs'] += 1
            c = cold_constructor(attack, system, public, obs, receiver, normal, slot, seed, iterations, loss, actual_t=state['actual_t'], cached_rows=state['rows'], normal_q=state['q'])
            state['candidate'] = c
            return c
        attack.constructor = constructor
    if not hasattr(pair, '_cold_global_nearest_previous_pair'):
        parent_pair = pair.pair_step
        pair._cold_global_nearest_previous_pair = parent_pair

        def pair_call(public, obs, normal, q, normal_sig, d, seeds, t, policy):
            if not getattr(public, '_cold_global_nearest_enabled', False):
                return parent_pair(public, obs, normal, q, normal_sig, d, seeds, t, policy)
            if hasattr(public, SCOPE) or t != public._cold_global_nearest_actual_t or getattr(policy, 'uniform', False):
                raise ValueError('ONE_CURRENT_GLOBAL_NEAREST_PAIR_AND_TRUE_TIME')
            began = time.perf_counter()
            state = dict(original_receiver=d['receiver'], seeds=seeds, actual_t=int(t), constructs=0, geometry_calls=0, selector_calls=0, arithmetic_seconds=0.0)
            setattr(public, SCOPE, state)
            geometry = pair.select_geometry
            selector = pair.select_actual
            charge(public, state, began)

            def capture(p, observations, normal_q, *args, **kwargs):
                if p is not public or state['geometry_calls']:
                    raise ValueError('ONE_ORIGINAL_PAID_GLOBAL_GEOMETRY')
                result = geometry(p, observations, normal_q, *args, **kwargs)
                clock = time.perf_counter()
                (requests, rows, _) = result
                state.update(cold=not requests, q=normal_q, rows=rows, geometry_calls=1)
                charge(public, state, clock)
                return result

            def select(normal_q, normal_actions, agents, cs, *args, **kwargs):
                clock = time.perf_counter()
                if state['selector_calls']:
                    raise ValueError('ONE_ORIGINAL_NATIVE_ACTUAL_SELECTOR')
                state['selector_calls'] += 1
                if state['cold']:
                    if len(cs) != 1 or cs[0] is not state['candidate'] or cs[0]['receiver'] != state['original_receiver']:
                        raise ValueError('NATIVE_COLD_OVERWRITE_MUST_BE_RESTORED_BEFORE_SELECTOR')
                    chosen = cs[0]['suites.obs_rial.frozen.cold_global_nearest_margin']['chosen_receiver']
                    cs[0].update(receiver=chosen, normal_receiver_input=obs[chosen])
                    cs[0]['suites.obs_rial.frozen.cold_global_nearest_margin']['native_receiver_restored_before_selector'] = True
                charge(public, state, clock)
                return selector(normal_q, normal_actions, agents, cs, *args, **kwargs)
            pair.select_geometry = capture
            pair.select_actual = select
            try:
                (actions, data) = parent_pair(public, obs, normal, q, normal_sig, d, seeds, t, policy)
                clock = time.perf_counter()
                cold = data['request_coverage']['fallback_native_W']
                if state['geometry_calls'] != 1 or state['selector_calls'] != 1 or cold != state['cold'] or (state['constructs'] != int(cold)):
                    raise ValueError('ACTUAL_GLOBAL_NEAREST_ONE_COLD_ROUTE')
                note = data['candidates'][0]['suites.obs_rial.frozen.cold_global_nearest_margin'] if cold else None
                if cold and (data['receiver'] != note['chosen_receiver'] or data['selection']['native_receiver'] != state['original_receiver'] or (not note['native_receiver_restored_before_selector']) or (not np.array_equal(data['normal_receiver_input'], obs[note['chosen_receiver']]))):
                    raise ValueError('ACTUAL_SELECTED_RECEIVER_AND_ORIGINAL_W_PROVENANCE')
                charge(public, state, clock)
                data['suites.obs_rial.frozen.cold_global_nearest_margin'] = dict(schema=SCHEMA, direct_behavior_parent=PARENT, base=BASE, actual_t=int(t), cold=bool(cold), applied=bool(cold and note['applied']), original_W_receiver=state['original_receiver'], chosen_receiver=data['receiver'], arithmetic_seconds=state['arithmetic_seconds'], factor='ONLY_COLD_RECEIVER_CACHED_NEAREST_SEARCH_DOMAIN_ALL_ALLOWED_MEMBERS')
                return (actions, data)
            finally:
                pair.select_geometry = geometry
                pair.select_actual = selector
                delattr(public, SCOPE)
        pair.pair_step = pair_call
    methods = ms['methods']
    if not hasattr(methods, '_cold_global_nearest_previous_execute'):
        parent_execute = methods.execute
        methods._cold_global_nearest_previous_execute = parent_execute

        def execute(public, observations, seeds, method, reference=False, t=0):
            if getattr(public, 'active_algorithm', None) != PROPOSAL:
                return parent_execute(public, observations, seeds, method, reference=reference, t=t)
            if method != 'V12' or reference or isinstance(t, bool) or (not isinstance(t, (int, np.integer))) or (not 0 <= t < public.layout.horizon) or hasattr(public, '_cold_global_nearest_enabled') or hasattr(public, '_cold_global_nearest_actual_t'):
                raise ValueError('GLOBAL_NEAREST_NATIVE_METHOD_TIME_SCOPE')
            public.active_algorithm = PARENT
            public._cold_global_nearest_enabled = ENABLED
            public._cold_global_nearest_actual_t = int(t)
            try:
                (actions, data) = parent_execute(public, observations, seeds, method, reference=reference, t=t)
                if 'suites.obs_rial.frozen.cold_global_nearest_margin' not in data:
                    data['suites.obs_rial.frozen.cold_global_nearest_margin'] = dict(schema=SCHEMA, direct_behavior_parent=PARENT, base=BASE, actual_t=int(t), cold=False, applied=False, arithmetic_seconds=0.0)
                return (actions, data)
            finally:
                public.active_algorithm = PROPOSAL
                del public._cold_global_nearest_enabled
                del public._cold_global_nearest_actual_t
        methods.execute = execute
    ms['episode'].execute = methods.execute
    if ms['episode'].run_episode.__globals__['execute'] is not methods.execute:
        raise ValueError('GLOBAL_NEAREST_REAL_PRODUCTION_DISPATCH')
    episode = ms['episode']
    if not hasattr(episode, '_cold_global_nearest_previous_compact'):
        parent_compact = episode.compact_step
        episode._cold_global_nearest_previous_compact = parent_compact

        def compact(public, obs, cache, actions, data, *args, **kwargs):
            row = parent_compact(public, obs, cache, actions, data, *args, **kwargs)
            if getattr(public, 'active_algorithm', None) == PROPOSAL:
                for key in ('suites.obs_rial.frozen.cold_nearest_target_margin', 'suites.obs_rial.frozen.cold_global_nearest_margin'):
                    if key in data:
                        row[key] = data[key]
                for (dst, src) in zip(row['candidates'], data['candidates']):
                    for key in ('suites.obs_rial.frozen.cold_nearest_target_margin', 'suites.obs_rial.frozen.cold_global_nearest_margin'):
                        if key in src:
                            dst[key] = src[key]
            return row
        episode.compact_step = compact
    return ms
