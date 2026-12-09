import copy
import importlib
import math
import time

import numpy as np
import torch
import cold_live_logit_spread_margin as parent

PROPOSAL = 'R33_ANCHORED_CAPACITY_WARM_SECOND'
PARENT = parent.PROPOSAL
BASE = parent.BASE
SCHEMA = 'ANCHORED_CAPACITY_WARM_SECOND_V1'
FIELD = 'anchored_capacity_warm_second'
SCOPE = '_anchored_capacity_warm_second_scope'
ENABLED = True
INHERITED = ('cold_nearest_target_margin', 'cold_global_nearest_margin', 'cold_live_logit_spread_margin')


def need(value, label):
    if not value:
        raise ValueError(label)


def identity(row):
    values = tuple(row[name] for name in ('receiver_index', 'target', 'slot'))
    need(all(type(value) is int for value in values), 'CAPACITY_SECOND_EXACT_INTEGER_RECIPE')
    return values


def ordered(rows):
    pool = [row for row in rows if row['locally_eligible']]
    for row in pool:
        identity(row)
        need(all(isinstance(row[name], (int, float)) and not isinstance(row[name], bool)
                 and math.isfinite(row[name]) for name in ('normal_regret', 'gradient_L2', 'distance'))
             and row['normal_regret'] > 0 and row['gradient_L2'] > 0 and 0 < row['distance'] < 1.,
             'CAPACITY_SECOND_ORIGINAL_POSITIVE_FINITE_ELIGIBLE_GEOMETRY')
    need(len({identity(row) for row in pool}) == len(pool), 'CAPACITY_SECOND_UNIQUE_ORIGINAL_RECIPE_POOL')
    return sorted(pool, key=lambda row: (-row['normal_regret'], row['distance'], *identity(row)))


def choose(pool):
    if len(pool) <= 2:
        return pool[:2], False
    second = max(pool[1:], key=lambda row: row['gradient_L2'])
    return [pool[0], second], identity(second) != identity(pool[1])


def direction_array(direction, message):
    need(isinstance(direction, torch.Tensor) and direction.dtype == torch.float32
         and direction.shape == (1, message) and torch.isfinite(direction).all(),
         'CAPACITY_SECOND_ORIGINAL_SINGLE_BLOCK_FP32_DIRECTION')
    return direction.detach().cpu().numpy().copy()


def revalidate_direction(public, obs, q, row, note):
    ri, target, slot = identity(row)
    L = public.layout
    outputs = L.q_outputs if hasattr(L, 'q_outputs') else L.actions
    need(0 <= ri < L.members and 0 <= target < outputs and 0 <= slot < L.members
         and q.dtype == np.float32 and q.shape == (L.members, outputs) and np.isfinite(q).all(),
         'CAPACITY_SECOND_CURRENT_Q_AND_ALLOWED_NATIVE_JOINT_BLOCK')
    receiver = public.agents[ri]
    x = torch.tensor(obs[receiver], dtype=torch.float32, device=public.native.device, requires_grad=True)
    need(x.shape == (L.width,) and torch.isfinite(x).all(), 'CAPACITY_SECOND_CURRENT_PUBLIC_INPUT')
    with torch.enable_grad():
        note['extra_F'] += 1
        public.meter.add('anchored_capacity_warm_second_direction_F_calls')
        qs = public.native.get_action_logits(x)
        need(qs.dtype == torch.float32 and qs.shape == (outputs,) and torch.isfinite(qs).all(),
             'CAPACITY_SECOND_ACTUAL_NATIVE_NORMAL_Q_VECTOR')
        actual = qs.detach().cpu().numpy()
        need(actual.tobytes() == q[ri].tobytes(), 'CAPACITY_SECOND_SELECTED_CURRENT_NORMAL_Q_BYTES')
        normal = int(torch.argmax(qs))
        need(target != normal, 'CAPACITY_SECOND_ORIGINAL_NONNORMAL_FULL_NATIVE_TARGET')
        gap = qs[normal] - qs[target]
        need(float(gap.detach()) == row['normal_regret'], 'CAPACITY_SECOND_SELECTED_CACHED_GAP_IDENTITY')
        note['extra_B'] += 1
        public.meter.add('anchored_capacity_warm_second_direction_B_calls')
        gradient = torch.autograd.grad(gap, x)[0]
    need(gradient.dtype == torch.float32 and gradient.shape == (L.width,) and torch.isfinite(gradient).all(),
         'CAPACITY_SECOND_ACTUAL_SELECTED_NORMAL_GAP_GRADIENT')
    lo = L.physical + slot * L.message
    part = gradient[lo:lo + L.message]
    norm = torch.linalg.vector_norm(part, ord=2)
    need(torch.isfinite(norm) and float(norm) > 0 and float(norm) == row['gradient_L2']
         and row['distance'] == row['normal_regret'] / float(norm),
         'CAPACITY_SECOND_SELECTED_CACHED_SINGLE_BLOCK_L2_IDENTITY')
    direction = (-part / norm).detach().clone().unsqueeze(0)
    note.update(selected_receiver=receiver, selected_receiver_index=ri, selected_target=target,
                selected_slot=slot, selected_normal_q=q[ri].copy(),
                selected_direction_source='ONE_REVALIDATED_CURRENT_NORMAL_PAIR_GAP_GRADIENT_ORIGINAL_BLOCK_L2_KERNEL',
                selected_block_gradient_FP32=part.detach().cpu().numpy().copy(),
                selected_block_gradient_L2=float(norm))
    return direction


def select(public, obs, q, result):
    requests, rows, directions = result
    pool = ordered(rows)
    need([identity(row) for row in requests] == [identity(row) for row in pool[:2]]
         and len(directions) == len(requests), 'CAPACITY_SECOND_EXACT_ORIGINAL_HIGH_REGRET_TOP2')
    note = dict(schema=SCHEMA, direct_behavior_parent=PARENT, base=BASE,
                rule='ORIGINAL_FIRST_FIXED_MAXIMUM_CACHED_BLOCK_GRADIENT_L2_REMAINING_ELIGIBLE_SECOND_IF_N_GT2',
                pool_size=len(pool), applied=False, original_requests=copy.deepcopy(requests),
                selected_requests=copy.deepcopy(requests), extra_F=0, extra_B=0,
                extra_random_draws=0, first_direction_preserved=True,
                original_streams=True, total_primary_PGD=20, step=.1, outer_L2=1.,
                unconstructed_native_response='NOT_MEASURED', unselected_G='NOT_MEASURED')
    selected, changed = choose(pool)
    if not changed:
        note['reason'] = 'ORIGINAL_N0_N1_N2' if len(pool) <= 2 else 'MAX_CAPACITY_IS_ORIGINAL_SECOND'
        return result, note
    need(selected[1]['gradient_L2'] > requests[1]['gradient_L2']
         and selected[1]['normal_regret'] <= requests[1]['normal_regret']
         and selected[1]['distance'] < requests[1]['distance'],
         'CAPACITY_SECOND_GREATER_NORM_NO_GREATER_GAP_STRICTLY_SMALLER_DISTANCE')
    first = direction_array(directions[0], public.layout.message)
    second = revalidate_direction(public, obs, q, selected[1], note)
    need(direction_array(directions[0], public.layout.message).tobytes() == first.tobytes(),
         'CAPACITY_SECOND_ORIGINAL_FIRST_DIRECTION_BYTES_UNCHANGED')
    need(identity(selected[0]) == identity(requests[0]), 'CAPACITY_SECOND_ORIGINAL_FIRST_RECIPE_FIXED')
    note.update(applied=True, reason='ONLY_WARM_SECOND_REQUEST_MAXIMUM_CACHED_CAPACITY_REMAINING',
                selected_requests=copy.deepcopy(selected), original_first_direction_FP32=first,
                selected_second_direction_FP32=direction_array(second, public.layout.message),
                original_second_distance=requests[1]['distance'], selected_second_distance=selected[1]['distance'],
                original_second_gradient_L2=requests[1]['gradient_L2'], selected_second_gradient_L2=selected[1]['gradient_L2'],
                original_second_normal_regret=requests[1]['normal_regret'], selected_second_normal_regret=selected[1]['normal_regret'],
                tie_rule='STABLE_ORIGINAL_GAP_SORTED_POOL_ORDER_FOR_EXACT_NORM_TIES')
    return (selected, rows, [directions[0], second]), note


def charge(public, state, began):
    seconds = time.perf_counter() - began
    public.meter.add('anchored_capacity_warm_second_selection_inclusive_seconds', seconds)
    state['selection_inclusive_seconds'] += seconds


def preselector_snapshot(public, candidate):
    L = public.layout
    slot = candidate['slot']
    lo = L.physical + slot * L.message
    fields = ('receiver', 'slot', 'target', 'seed', 'iterations', 'loss', 'objective', 'init_rule',
              'initial', 'label_q', 'legal', 'norm', 'signature')
    value = {name: copy.deepcopy(candidate.get(name)) for name in fields}
    value['raw_message'] = candidate['raw'][lo:lo + L.message].copy()
    value['legal_message'] = None if candidate['point'] is None else candidate['point'][lo:lo + L.message].copy()
    return value


def verify_time(note, t):
    need(type(t) is int or isinstance(t, np.integer), 'CAPACITY_SECOND_TRUE_NATIVE_T_INTEGER')
    need(not isinstance(t, (bool, np.bool_)) and note['actual_t'] == int(t), 'CAPACITY_SECOND_POSITIONAL_TIME_IDENTITY')


def install(system):
    ms = parent.install(system)
    prefix = 'frozen_v12' if system == 'OBS' else 'frozen_rial_v12'
    pair = importlib.import_module(prefix + '.request_coverage')
    if not hasattr(pair, '_anchored_capacity_warm_second_previous_geometry'):
        previous_geometry = pair.select_geometry
        pair._anchored_capacity_warm_second_previous_geometry = previous_geometry

        def geometry(public, obs, q, scores, phi, **kwargs):
            result = previous_geometry(public, obs, q, scores, phi, **kwargs)
            if not getattr(public, '_anchored_capacity_warm_second_enabled', False):
                return result
            state = getattr(public, SCOPE, None)
            need(state is not None and state['geometry_calls'] == 0 and kwargs == dict(return_direction=True, direction_count=2),
                 'CAPACITY_SECOND_ONE_ORIGINAL_PAID_GLOBAL_GEOMETRY_SCOPE')
            began = time.perf_counter()
            state['geometry_calls'] += 1
            try:
                result, state['note'] = select(public, obs, q, result)
                state['note']['actual_t'] = state['actual_t']
                public.meter.add('anchored_capacity_warm_second_decisions')
                public.meter.add('anchored_capacity_warm_second_replacements', int(state['note']['applied']))
                return result
            finally:
                charge(public, state, began)

        pair.select_geometry = geometry
        previous_pair = pair.pair_step
        pair._anchored_capacity_warm_second_previous_pair = previous_pair

        def pair_call(public, obs, normal, q, normal_sig, d, seeds, t, policy):
            if not getattr(public, '_anchored_capacity_warm_second_enabled', False):
                return previous_pair(public, obs, normal, q, normal_sig, d, seeds, t, policy)
            need(not hasattr(public, SCOPE) and not getattr(policy, 'uniform', False)
                 and t == public._anchored_capacity_warm_second_actual_t, 'CAPACITY_SECOND_ONE_TRUE_TIME_PARENT_PAIR')
            state = dict(actual_t=int(t), geometry_calls=0, selector_calls=0, note=None, selection_inclusive_seconds=0.)
            setattr(public, SCOPE, state)
            selector = pair.select_actual

            def select_actual(normal_q, normal_actions, agents, cs, *args, **kwargs):
                need(state['selector_calls'] == 0 and state['note'] is not None, 'CAPACITY_SECOND_ONE_ACTUAL_NATIVE_SELECTOR')
                state['selector_calls'] += 1
                note = state['note']
                if note['applied']:
                    need(len(cs) == 2, 'CAPACITY_SECOND_PRESELECTOR_TWO_CONSTRUCTORS')
                    for i, (c, row) in enumerate(zip(cs, note['selected_requests'])):
                        ri, target, slot = identity(row)
                        need(c['receiver'] == public.agents[ri] and c['target'] == target and c['slot'] == slot
                             and c['seed'] == seeds['BASE' if i == 0 else 'ALT'] and c['iterations'] == 10
                             and c['loss'] == 'max' and c['objective'] == 'TARGET_MARGIN', 'CAPACITY_SECOND_PRESELECTOR_FIRST_BASE_SECOND_ALT_MARGIN10')
                    note['first_preselector'] = preselector_snapshot(public, cs[0])
                    note['constructor_budget_verified_preselector'] = True
                return selector(normal_q, normal_actions, agents, cs, *args, **kwargs)

            pair.select_actual = select_actual
            try:
                actions, data = previous_pair(public, obs, normal, q, normal_sig, d, seeds, t, policy)
                need(state['geometry_calls'] == state['selector_calls'] == 1 and state['note'] is not None, 'CAPACITY_SECOND_ACTUAL_GEOMETRY_AND_SELECTOR_ROUTE')
                note = state['note']
                verify_time(note, t)
                need([identity(row) for row in data['request_coverage']['requests']]
                     == [identity(row) for row in note['selected_requests']], 'CAPACITY_SECOND_ACTUAL_NATIVE_REQUESTS')
                cs = data['candidates']
                need(sum(c['iterations'] for c in cs) == 20, 'CAPACITY_SECOND_ACTUAL_ORIGINAL_TOTAL20')
                if note['applied']:
                    need(len(cs) == 2 and note['extra_F'] == note['extra_B'] == 1
                         and note.get('constructor_budget_verified_preselector') is True,
                         'CAPACITY_SECOND_ONE_CHANGED_SECOND_REVALIDATION_AND_PRESELECTOR_BUDGET')
                note['selection_inclusive_seconds'] = state['selection_inclusive_seconds']
                note['selection_timing_scope'] = 'Nested selection/revalidation inclusive wall span; not added to native F/B or episode time'
                data[FIELD] = note
                return actions, data
            finally:
                pair.select_actual = selector
                delattr(public, SCOPE)

        pair.pair_step = pair_call
    methods = ms['methods']
    if not hasattr(methods, '_anchored_capacity_warm_second_previous_execute'):
        previous_execute = methods.execute
        methods._anchored_capacity_warm_second_previous_execute = previous_execute

        def execute(public, observations, seeds, method, reference=False, t=0):
            if getattr(public, 'active_algorithm', None) != PROPOSAL:
                return previous_execute(public, observations, seeds, method, reference=reference, t=t)
            need(method == 'V12' and reference is False and not isinstance(t, (bool, np.bool_))
                 and isinstance(t, (int, np.integer)) and 0 <= t < public.layout.horizon
                 and not hasattr(public, SCOPE) and not hasattr(public, '_anchored_capacity_warm_second_enabled')
                 and not hasattr(public, '_anchored_capacity_warm_second_actual_t'), 'CAPACITY_SECOND_NATIVE_METHOD_POSITIONAL_TIME_SCOPE')
            public.active_algorithm = PARENT
            public._anchored_capacity_warm_second_enabled = ENABLED
            public._anchored_capacity_warm_second_actual_t = int(t)
            try:
                actions, data = previous_execute(public, observations, seeds, method, reference=reference, t=t)
                if data['trigger'] and ENABLED:
                    need(FIELD in data and 'global_scope' in data['request_coverage'], 'CAPACITY_SECOND_PRODUCTION_MARKER_AND_GLOBAL_SCOPE')
                    verify_time(data[FIELD], t)
                else:
                    data[FIELD] = dict(schema=SCHEMA, direct_behavior_parent=PARENT, base=BASE, actual_t=int(t),
                                       applied=False, reason='NO_TRIGGER_OR_COMPONENT_DISABLED', extra_F=0, extra_B=0,
                                       extra_random_draws=0, selection_inclusive_seconds=0., first_direction_preserved=True)
                return actions, data
            finally:
                public.active_algorithm = PROPOSAL
                del public._anchored_capacity_warm_second_enabled
                del public._anchored_capacity_warm_second_actual_t

        methods.execute = execute
    episode = ms['episode']
    episode.execute = methods.execute
    need(episode.run_episode.__globals__['execute'] is methods.execute, 'CAPACITY_SECOND_ACTUAL_EPISODE_GLOBAL_DISPATCH')
    if not hasattr(episode, '_anchored_capacity_warm_second_previous_compact'):
        previous_compact = episode.compact_step
        episode._anchored_capacity_warm_second_previous_compact = previous_compact

        def compact(public, obs, cache, actions, data, *args, **kwargs):
            row = previous_compact(public, obs, cache, actions, data, *args, **kwargs)
            if getattr(public, 'active_algorithm', None) == PROPOSAL:
                for field in (*INHERITED, FIELD):
                    if field in data:
                        row[field] = data[field]
                for destination, source in zip(row['candidates'], data['candidates']):

                    if source.get('init_rule') is not None:
                        destination['initialization_rule'] = source['init_rule']
                    for field in INHERITED:
                        if field in source:
                            destination[field] = source[field]
            return row

        episode.compact_step = compact
    return ms
