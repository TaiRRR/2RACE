import sys
from pathlib import Path

if sys.argv[1:] == ['--syntax-only']:
    import ast
    import hashlib
    import json
    project = Path(__file__).resolve().parent
    destination = project / 'diagnostics/ANCHORED_CAPACITY_WARM_SECOND'
    destination.mkdir(parents=True, exist_ok=True)
    names = ('anchored_capacity_warm_second.py', 'test_anchored_capacity_warm_second.py',
             'anchored_capacity_warm_second_diagnostic.py')
    sources = {}
    for name in names:
        blob = (project / name).read_bytes()
        ast.parse(blob.decode('utf-8'), filename=name)
        sources[name] = hashlib.sha256(blob).hexdigest()
    (destination / 'AST_RECEIPT.json').write_text(json.dumps(dict(status='PASS_AST_ONLY_CORE_TEST_FINITE_DIAGNOSTIC',
        sources=sources, real_model_queries=0, environment_queries=0, candidate_registered=False), indent=2), encoding='utf-8')
    print('ANCHORED_CAPACITY_WARM_SECOND_AST_PASS')
    raise SystemExit(0)

import copy
import hashlib
import importlib
import inspect
import time
from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch
import context as C
import anchored_capacity_warm_second as S
from scope_diagnostic import public_from_saved
from frozen_rial_v12.runtime import equal, plain
from rial_eval.storage import read_trajectory, write_trajectory
from dispatch_guard import verify

ROOT = C.ROOT / 'diagnostics/ANCHORED_CAPACITY_WARM_SECOND'
KIND = 'ANCHORED_CAPACITY_WARM_SECOND'
PARENT_DIR = C.ROOT / 'candidates' / S.PARENT
PARENT_PROOF = PARENT_DIR / 'SOURCE_RECEIPT.json'
PARENT_SOURCES = C.read(PARENT_DIR / 'FREEZE.json')['source_sha256']
NEW_SOURCES = ('anchored_capacity_warm_second.py', 'test_anchored_capacity_warm_second.py',
               'anchored_capacity_warm_second_diagnostic.py', 'register_anchored_capacity_warm_second.py',
               'anchored_capacity_warm_second_runner.py', 'anchored_capacity_warm_second_reflection.py')
SOURCES = tuple(dict.fromkeys((*PARENT_SOURCES, *NEW_SOURCES)))
PLAN = C.ROOT / 'analysis' / S.PARENT / 'WARM_CAPACITY_SECOND_POOL_ATTEMPTS/attempt_000/CASE_PLAN.json'
PLAN_SHA = '169c0ca4256f1d33171fa63e8bbd7359776ccb51d6e0eb62525de4ebef0df07a'
AUDIT = PLAN.parent / 'AUDIT.json'
AUDIT_SHA = '7ae490e08df7b125bcdc7296d22b3658f29f0cd17f4cc32e275172866715727a'
ARRAY_SHA = 'efc5457e088ec1071dec00abba7ed31cfdeae3a9481134938e38089b32dba594'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    return {name: sha(C.ROOT / name) for name in SOURCES}


def binding(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def exact_value(left, right):
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(exact_value(left[key], right[key]) for key in left)
    if isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
        return len(left) == len(right) and all(exact_value(a, b) for a, b in zip(left, right))
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return (isinstance(left, np.ndarray) and isinstance(right, np.ndarray)
                and left.dtype == right.dtype and left.shape == right.shape and left.tobytes() == right.tobytes())
    return equal(left, right)


def parent_bindings():
    complete = C.read(C.ROOT / 'analysis' / S.PARENT / 'COMPLETION_CLOSEOUT.json')
    if complete['candidate'] != S.PARENT or complete['valid_commits'] != 594 or complete['indexed_unique'] != 594:
        raise ValueError('VERIFIED_COMPLETE594_DIRECT_R31_PARENT_REQUIRED')
    for name, expected in PARENT_SOURCES.items():
        if sha(C.ROOT / name) != expected or sha(PARENT_DIR / 'code' / name) != expected:
            raise ValueError('PRESERVED_R31_ROOT_AND_FROZEN_SOURCE_DRIFT:' + name)
    receipt = C.read(PARENT_PROOF)
    records = {record['module']: dict(module=record['module'], path=record['path'], sha256=record['sha256'])
               for record in receipt['external_sources'] + receipt['kernel']}
    for record in records.values():
        if sha(record['path']) != record['sha256']:
            raise ValueError('ORIGINAL_NATIVE_KERNEL_SOURCE_DRIFT:' + record['module'])
    return list(records.values())


def fixed_plan():
    if not all(isinstance(value, str) and len(value) == 64 for value in (PLAN_SHA, AUDIT_SHA, ARRAY_SHA)):
        raise ValueError('ROOT_ACTUAL_CAPACITY_DISTINCTION_NOT_YET_BOUND')
    if sha(PLAN) != PLAN_SHA or sha(AUDIT) != AUDIT_SHA:
        raise ValueError('ACTUAL_COMPLETE_DISTINCT_SAVED_AUDIT_AND_FIXED_CASEPLAN_REQUIRED')
    plan = C.read(PLAN)
    audit = C.read(AUDIT)
    if (audit['status'] != 'PASS_DISTINCT_CURRENT_R31_WARM_CAPACITY_SECOND_POOL'
            or audit['counts']['distinct'] <= 0 or audit['prospective_case_count'] != 2
            or audit['prospective_case_plan']['sha256'] != PLAN_SHA
            or plan['action'] != 'ONE_SAVED_CURRENT_R31_FIXED_FIRST_CAPACITY_WARM_SECOND_POOL_DISTINCTION'):
        raise ValueError('ACTUAL_ALL_CURRENT_PARENT_POOL_DISTINCTION_REQUIRED')
    if (plan['parent'] != S.PARENT or len(plan['cases']) != 2
            or {case['task']['system'] for case in plan['cases']} != {'OBS', 'RIAL'}
            or plan['maximum_cases'] != 2 or sha(plan['arrays']['path']) != ARRAY_SHA
            or plan['arrays']['sha256'] != ARRAY_SHA):
        raise ValueError('EXACT_TWO_SOURCE_ORDER_CASES_AND_LOSSLESS_PUBLIC_STATE_REQUIRED')
    for index, case in enumerate(plan['cases']):
        task = case['task']
        if (case['case_order'] != index or case['actual_t'] != case['event']['t'] or not case['event']['distinct']
                or case['event']['pool_size'] <= 2 or task['algorithm_id'] != S.PARENT
                or case['original_seeds'].keys() != {'BASE', 'ALT', 'SELECTION'}):
            raise ValueError('FIXED_CASE_SOURCE_TIME_POOL_STREAM_IDENTITY')
        if (any(set(marker) != {'external_array', 'dtype', 'shape'} for marker in case['public_state'].values())
                or case['proposed_second_request']['gradient_L2'] <= case['original_second_request']['gradient_L2']
                or case['proposed_second_request']['normal_regret'] > case['original_second_request']['normal_regret']
                or case['proposed_second_request']['distance'] >= case['original_second_request']['distance']):
            raise ValueError('FIXED_CAPACITY_CHANGE_AND_UNAMBIGUOUS_EXTERNAL_DESCRIPTOR_NAMESPACE')
        for record in [case['source_result'], *case['source_raw']]:
            if sha(record['path']) != record['sha256']:
                raise ValueError('FIXED_SAVED_SOURCE_RAW_RESULT_DRIFT:' + record['path'])
    return plan


def source_check():
    started = time.perf_counter()
    sources = source_hashes()
    native = parent_bindings()
    plan = fixed_plan()
    test = C.read(ROOT / 'TEST_RECEIPT.json')
    if (test['status'] != 'PASS' or test['core_status'] != 'PASS_ANCHORED_CAPACITY_WARM_SECOND_CORE'
            or test['source_sha256'] != sources['anchored_capacity_warm_second.py']
            or test['test_sha256'] != sources['test_anchored_capacity_warm_second.py']):
        raise ValueError('SOURCE_BOUND_CORE_TEST_REQUIRED_BEFORE_DIAGNOSTIC')
    ms = S.install('RIAL')
    dispatch = verify(ms, 'anchored_capacity_warm_second', 'install.<locals>.execute', C.ROOT / 'anchored_capacity_warm_second.py')
    record = dict(status='PASS', source_status='PASS_ANCHORED_CAPACITY_WARM_SECOND_SOURCE_CHECK',
                  source_sha256=sources, native_bindings=native, dispatch=dispatch,
                  fixed_case_plan=binding(PLAN), saved_pool_audit=binding(AUDIT), case_count=len(plan['cases']),
                  real_model_queries=0, environment_queries=0, new_PGD=0, candidate_registered=False,
                  seconds=time.perf_counter() - started, manual_reasoning_seconds='NOT_AVAILABLE')
    C.atomic(ROOT / 'SOURCE_CHECK.json', record)
    C.atomic(ROOT / 'SOURCE_CHECK_COSTS.json', dict(record, kind=KIND + '_SOURCE_CHECK', costs={}, utc=C.utc(), official_ledger_written=False))
    print('ANCHORED_CAPACITY_WARM_SECOND_SOURCE_PASS 0queries', flush=True)


def freeze_cases():
    sources = source_hashes()
    plan = fixed_plan()
    check = C.read(ROOT / 'SOURCE_CHECK.json')
    if check['status'] != 'PASS' or check['source_sha256'] != sources:
        raise ValueError('HELD_SOURCE_CHECK_REQUIRED')
    native = parent_bindings()
    static = [ROOT / 'HYPOTHESIS_CARD.json', ROOT / 'TEST_RECEIPT.json', ROOT / 'SOURCE_CHECK.json',
              PARENT_PROOF, PARENT_DIR / 'FREEZE.json', PARENT_DIR / 'MAIN_TASKS.jsonl',
              C.ROOT / 'analysis' / S.PARENT / 'COMPLETION_CLOSEOUT.json', PLAN, AUDIT,
              Path(plan['arrays']['path'])]
    record = dict(parent=S.PARENT, base=S.BASE, candidate_proposal=S.PROPOSAL, evidence_candidate=S.PARENT,
                  cases=plan['cases'], source_sha256=sources, native_bindings=native,
                  fixed_case_plan=binding(PLAN), static_bindings=[binding(path) for path in static],
                  bindings=[item for case in plan['cases'] for item in [case['source_result'], *case['source_raw']]],
                  public_state_arrays=plan['arrays'], case_selection='EXACT_ROOT_CAPACITY_POOL_FIRST_DIFFERING_PER_SYSTEM_NO_RESELECTION',
                  max_new_constructs=8, max_new_child_constructs=4, max_new_primary_PGD=80, max_new_child_primary_PGD=40,
                  new_environment_queries=0, no_effect_gate=True, candidate_registered=False)
    path = ROOT / 'CASE_FREEZE.json'
    if path.exists():
        old = C.read(path)
        if old != record:
            raise ValueError('PRESERVE_EXISTING_DIAGNOSTIC_CASE_SOURCE_BINDINGS')
        return old
    C.atomic_bytes(ROOT / 'INHERITED_CASE_PLAN.json', PLAN.read_bytes())
    C.atomic(path, record)
    return record


def verify_bindings(frozen):
    if frozen['source_sha256'] != source_hashes():
        raise ValueError('FROZEN_DIAGNOSTIC_SOURCE_DRIFT')
    for record in frozen['native_bindings'] + frozen['static_bindings'] + frozen['bindings']:
        if sha(record['path']) != record['sha256']:
            raise ValueError('FROZEN_DIAGNOSTIC_PROVENANCE_DRIFT:' + record['path'])


def case_arrays(frozen, case):
    path = Path(frozen['public_state_arrays']['path'])
    if sha(path) != ARRAY_SHA:
        raise ValueError('LOSSLESS_FIXED_CASE_PUBLIC_ARRAYS_DRIFT')
    out = {}
    with np.load(path, allow_pickle=False) as archive:
        for name, marker in case['public_state'].items():
            value = archive[marker['external_array']].copy()
            if str(value.dtype) != marker['dtype'] or list(value.shape) != marker['shape'] or not np.isfinite(value).all():
                raise ValueError('EXACT_CASE_PUBLIC_ARRAY_DTYPE_SHAPE_FINITE')
            out[name] = value
    return out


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
        if p is not public or slot is None or iterations != 10 or loss != 'max' or kwargs.get('target_override') is None:
            raise ValueError('FIXED_WARM_PAIR_EXACT_NATIVE_CONSTRUCTOR_INTERFACE')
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


def validate_execution(value, case, obs, normal_q):
    from custom_cleverhans.fast_gradient_method import optimize_linear
    from custom_cleverhans.utils import clip_eta
    native = importlib.import_module(('frozen_v12' if case['task']['system'] == 'OBS' else 'frozen_rial_v12') + '.native')
    L = native.Layout(**case['layout'])
    data, traces = value['data'], value['traces']
    if (not data['trigger'] or data['q'].dtype != np.float32 or data['q'].tobytes() != normal_q.tobytes()
            or len(data['candidates']) != 2 or len(traces) != 2):
        raise ValueError('FIXED_PUBLIC_STATE_NATIVE_Q_AND_TWO_PAID_CONSTRUCTORS')
    if len(data['candidates']) != 2 or len(traces) != 2 or value['costs'].get('pgd_iterations') != 20:
        raise ValueError('ACTUAL_PRODUCTION_TOTAL20_AND_TWO10')
    kernels = 0
    for index, (c, trace) in enumerate(zip(value['selection']['premerge_candidates'], traces)):
        frames = trace['frames']
        if len(frames) != 10 or any('gradient' not in frame for frame in frames) or c['iterations'] != 10:
            raise ValueError('ALL_ACTUAL_TEN_PAID_FORWARDS_BACKWARDS_PER_WARM_PATH')
        if trace['non_grad_forward_calls'] != int(c['point'] is not None):
            raise ValueError('ACTUAL_FINAL_NATIVE_VALIDATION_FORWARD_COUNT')
        lo = L.physical + c['slot'] * L.message
        base = obs[c['receiver']]
        center = torch.tensor(base[lo:lo + L.message], dtype=torch.float32)[None]
        direction = value['geometry']['directions'][index]
        if (not isinstance(direction, np.ndarray) or direction.dtype != np.float32 or direction.shape != (1, L.message)
                or c.get('init_rule') != 'GEOMETRIC_DIRECTION'
                or not exact_value((center + clip_eta(torch.tensor(direction, dtype=torch.float32), 2, 1.))[0].numpy(), c['initial'])):
            raise ValueError('ACTUAL_ORIGINAL_SINGLE_CLIP_GEOMETRIC_INITIAL_DIRECTION_BYTES')
        if not exact_value(frames[0]['message'], c['initial']):
            raise ValueError('ACTUAL_FIRST_PAID_GEOMETRIC_INITIAL_MESSAGE')
        first, second = frames[:2]
        g = torch.tensor(first['gradient'], dtype=torch.float32)[None]
        expected = center + clip_eta(torch.tensor(first['message'], dtype=torch.float32)[None] + optimize_linear(g, .1, 2) - center, 2, 1.)
        if expected[0].numpy().tobytes() != second['message'].tobytes():
            raise ValueError('ACTUAL_ORIGINAL_FP32_FGM_POINT1_L2_KERNEL')
        kernels += 1
        for frame in frames:
            norm = native.check(base, frame['full_input'], L, c['slot'])[0]
            if norm > 1. + 2e-6 or not np.isfinite(frame['gradient']).all():
                raise ValueError('ACTUAL_PAID_SINGLE_BLOCK_MASK_AND_L2_TOLERANCE')
            gradient = torch.tensor(frame['gradient'], dtype=torch.float32)
            if not torch.isfinite(gradient.square().sum()) or not torch.isfinite(torch.sqrt(gradient.square().sum())):
                raise ValueError('ACTUAL_NATIVE_FP32_GRADIENT_KERNEL_FINITE')
        point, legal = native.resolve(base, c['raw'], L, c['slot'])
        if not equal(point, c['point']) or not equal(legal, c['legal']) or c['norm'] > 1.:
            raise ValueError('ACTUAL_FINAL_NATIVE_RESOLVER_SINGLE_RECEIVER_SLOT_PERMISSION')
        if c['point'] is not None:
            native.check(base, c['point'], L, c['slot'])
    selected = value['selection']['result']
    if (selected[0] != data['chosen'] or not equal(selected[1], data['candidate_regret'])
            or selected[2] != data['merge'] or selected[3] != data['two_choice']):
        raise ValueError('ACTUAL_UNCHANGED_NATIVE_FULL_RESPONSE_SELECTOR_RESULT')
    return kernels


def validate_pair(saved):
    case, state, parent, child = (saved[name] for name in ('case', 'public_state', 'parent', 'child'))
    obs = {agent: state['actual_FP32_receiver_inputs'][i].copy() for i, agent in enumerate(case['agent_order'])}
    normal_q = state['current_native_normal_q']
    kernels = validate_execution(parent, case, obs, normal_q) + validate_execution(child, case, obs, normal_q)
    p, c = parent['data'], child['data']
    note = c[S.FIELD]
    if (not note['applied'] or note['actual_t'] != case['actual_t'] or note['pool_size'] != case['event']['pool_size']):
        raise ValueError('ACTUAL_ONE_CHANGED_SECOND_AT_FIXED_NATIVE_TIME')
    if note['extra_F'] != 1 or note['extra_B'] != 1 or note['extra_random_draws'] != 0:
        raise ValueError('ACTUAL_CHANGED_SECOND_ONE_F_ONE_B_NO_RNG')
    pool = S.ordered(p['request_coverage']['all_target_rows'])
    expected, changed = S.choose(pool)
    if (not changed or [S.identity(row) for row in expected] != [S.identity(row) for row in note['selected_requests']]
            or note['selected_second_gradient_L2'] <= note['original_second_gradient_L2']
            or note['selected_second_normal_regret'] > note['original_second_normal_regret']
            or note['selected_second_distance'] >= note['original_second_distance']):
        raise ValueError('ACTUAL_FIXED_FIRST_STABLE_MAXIMUM_CAPACITY_SECOND_IN_ORIGINAL_POOL')
    for logged, actual in zip(child['compact']['candidates'], c['candidates']):
        if logged.get('initialization_rule') != actual.get('init_rule') or actual.get('init_rule') != 'GEOMETRIC_DIRECTION':
            raise ValueError('ACTUAL_CONSTRUCTOR_GEOMETRIC_INITIALIZATION_LABEL_LOGGED')
    if ([S.identity(row) for row in p['request_coverage']['requests']] != [tuple(case['event']['first_recipe']), tuple(case['event']['original_second_recipe'])]
            or [S.identity(row) for row in c['request_coverage']['requests']] != [tuple(case['event']['first_recipe']), tuple(case['event']['capacity_second_recipe'])]):
        raise ValueError('EXACT_FIXED_PARENT_AND_CHILD_NATIVE_REQUEST_RECIPES')
    if not exact_value(parent['selection']['premerge_candidates'][0], child['selection']['premerge_candidates'][0]):
        raise ValueError('SAME_STATE_ORIGINAL_FIRST_PREMERGE_COMPLETE_CONSTRUCTOR_BYTES')
    first_snapshot = S.preselector_snapshot(SimpleNamespace(layout=SimpleNamespace(**case['layout'])),
                                           child['selection']['premerge_candidates'][0])
    if not exact_value(first_snapshot, note['first_preselector']):
        raise ValueError('ACTUAL_FIRST_PRESELECTOR_SNAPSHOT_TRUTHFUL')
    if (not exact_value(parent['geometry']['directions'][0], child['geometry']['directions'][0])
            or not exact_value(parent['geometry']['directions'][0], note['original_first_direction_FP32'])):
        raise ValueError('SAME_STATE_ORIGINAL_FIRST_DIRECTION_BYTES')
    second = child['selection']['premerge_candidates'][1]
    direction = torch.tensor(child['geometry']['directions'][1], dtype=torch.float32)
    from custom_cleverhans.utils import clip_eta
    lo = case['layout']['physical'] + second['slot'] * case['layout']['message']
    center = torch.tensor(obs[second['receiver']][lo:lo + case['layout']['message']], dtype=torch.float32)[None]
    if not exact_value((center + clip_eta(direction, 2, 1.))[0].numpy(), second['initial']):
        raise ValueError('ORIGINAL_GEOMETRIC_DIRECTION_INITIALIZER_NOT_BASE_UNIFORM')
    if second['seed'] != case['original_seeds']['ALT'] or second['iterations'] != 10:
        raise ValueError('ORIGINAL_SECOND_ALT10_STREAM')
    if child['costs'].get('anchored_capacity_warm_second_direction_F_calls') != 1 or child['costs'].get('anchored_capacity_warm_second_direction_B_calls') != 1:
        raise ValueError('EXTRA_SELECTED_DIRECTION_F_B_ACTUALLY_CHARGED')
    parent_final_F = sum(trace['non_grad_forward_calls'] for trace in parent['traces'])
    child_final_F = sum(trace['non_grad_forward_calls'] for trace in child['traces'])
    actual_delta_F = child['costs']['victim_F_calls'] - parent['costs']['victim_F_calls']
    actual_delta_B = child['costs']['victim_B_calls'] - parent['costs']['victim_B_calls']
    if actual_delta_F != 1 + child_final_F - parent_final_F or actual_delta_B != 1:
        raise ValueError('FULL_NATIVE_METER_ONE_EXTRA_F_B_WITH_FINAL_VALIDATION_ADJUSTMENT')
    witness = dict(status='PASS_FULL_NATIVE_METER_ONE_REVALIDATION', parent_F=parent['costs']['victim_F_calls'],
                   child_F=child['costs']['victim_F_calls'], parent_B=parent['costs']['victim_B_calls'],
                   child_B=child['costs']['victim_B_calls'], actual_delta_F=actual_delta_F, actual_delta_B=actual_delta_B,
                   parent_final_validation_F=parent_final_F, child_final_validation_F=child_final_F,
                   direction_named_F_B_are_subsets_not_additional_charges=True)
    return dict(first_constructor_exact=True, first_direction_exact=True, selected_second_recipe=case['event']['capacity_second_recipe'],
                actual_paid_kernel_checks=kernels, actual_paid_frames=40, total_parent_child_primary_PGD=40,
                actual_initialization_labels_logged=2, external_case_descriptor_namespace='external_array',
                fixed_first_maximum_capacity_second=True, strict_changed_norm_gap_distance=True,
                production_counter_witness=witness, native_selector_unchanged=True, goal_or_hit_gate=False,
                G='NOT_MEASURED', environment_queries=0)


def readback(frozen, repair=False):
    verify_bindings(frozen)
    records = []
    for index, case in enumerate(frozen['cases']):
        path = ROOT / 'cases' / f'case_{index:02d}.json'
        if not path.exists() and repair:
            attempts = sorted((ROOT / 'attempts' / f'case_{index:02d}').glob('attempt_*.json'))
            old = C.read(attempts[-1]) if attempts else {}
            if (old.get('source_sha256') != frozen['source_sha256'] or old.get('case') != case
                    or not old.get('saved_raw') or not old.get('saved_raw_bindings')):
                raise ValueError('NO_SOURCE_BOUND_PAID_SAVED_CASE_FOR_REPORT_ONLY_REPAIR')
            for item in old['saved_raw_bindings']:
                if sha(item['path']) != item['sha256']:
                    raise ValueError('PRESERVED_PAID_DIAGNOSTIC_RAW_DRIFT')
            saved = read_trajectory(ROOT, dict(trajectory_json=old['saved_raw'][0], trajectory_arrays=old['saved_raw'][1]))
            if 'parent' not in saved or 'child' not in saved:
                raise ValueError('INCOMPLETE_PAID_PRODUCTION_CASE_CANNOT_REPORT_REPAIR')
            technical = validate_pair(saved)
            row = dict(old, status='COMPLETE', technical=technical, report_repaired_from=str(attempts[-1]),
                       report_only_repair_queries=0, failed_source_record_preserved=True)
            C.atomic(path, row)
            C.append(ROOT / 'COSTS.jsonl', dict(kind='SAVED_REPORT_REPAIR', costs={}, environment_queries=0,
                                              source=str(path), original_paid_source=str(attempts[-1]), utc=C.utc()))
        row = C.read(path)
        for item in row['saved_raw_bindings']:
            if sha(item['path']) != item['sha256']:
                raise ValueError('PRESERVED_PAID_DIAGNOSTIC_RAW_DRIFT')
        saved = read_trajectory(ROOT, dict(trajectory_json=row['saved_raw'][0], trajectory_arrays=row['saved_raw'][1]))
        if saved['case'] != case or row['source_sha256'] != frozen['source_sha256']:
            raise ValueError('SOURCE_BOUND_SAVED_TECHNICAL_CASE_IDENTITY')
        record = validate_pair(saved)
        if record != row['technical']:
            raise ValueError('SAVED_TECHNICAL_READBACK_MISMATCH')
        records.append(row)
    summary = dict(status='PASS', diagnostic_status='PASS_FIXED_TWO_CASE_ANCHORED_CAPACITY_WARM_SECOND_NATIVE_TECHNICAL',
                   parent=S.PARENT, candidate_proposal=S.PROPOSAL, cases=records, source_sha256=frozen['source_sha256'],
                   case_plan_sha256=PLAN_SHA, first_exact_cases=2, actual_paid_kernel_checks=8,
                   primary_PGD=80, new_environment_queries=0, new_TRAIN=0, no_effect_gate=True,
                   candidate_registered=False, G='NOT_MEASURED', all_failed_and_paid_costs_preserved=True)
    C.atomic(ROOT / 'READBACK.json', summary)
    C.atomic(ROOT / 'SUMMARY.json', summary)
    print('ANCHORED_CAPACITY_WARM_SECOND_FIXED2_NATIVE_TECHNICAL_PASS', flush=True)


def science(frozen):
    verify_bindings(frozen)
    if (C.ROOT / 'STOP.json').exists():
        raise ValueError('USER_STOP_PRESERVED')
    for index, case in enumerate(frozen['cases']):
        output = ROOT / 'cases' / f'case_{index:02d}.json'
        if output.exists():
            continue
        attempts = ROOT / 'attempts' / f'case_{index:02d}'
        previous = list(attempts.glob('attempt_*.json'))
        if any(C.read(path).get('saved_raw') or C.read(path).get('status') in ('RUNNING', 'COMPLETE') for path in previous):
            raise ValueError('PAID_OR_ACTIVE_CASE_EXISTS_USE_SAVED_READBACK_REPAIR_ONLY')
        attempt = len(previous)
        attempt_path = attempts / f'attempt_{attempt:03d}.json'
        started = time.perf_counter()
        public, progress, saved_raw = None, {}, None
        local_charged = global_charged = False
        C.atomic(attempt_path, dict(status='RUNNING', case=case, attempt=attempt, attempt_not_in_stream=True, utc=C.utc()))
        try:
            verify_bindings(frozen)
            state = case_arrays(frozen, case)
            result = C.read(case['source_result']['path'])
            raw_stub = dict(layout=case['layout'], agent_order=case['agent_order'])
            public = public_from_saved(case['task']['system'], result, raw_stub)
            ms = S.install(case['task']['system'])
            dispatch = verify(ms, 'anchored_capacity_warm_second', 'install.<locals>.execute', C.ROOT / 'anchored_capacity_warm_second.py')
            obs = {agent: state['actual_FP32_receiver_inputs'][i].copy() for i, agent in enumerate(case['agent_order'])}
            progress.update(case=case, public_state=state, dispatch=dispatch, G='NOT_MEASURED')
            if public.phis['weighted'] != case['task']['actual_phi']:
                raise ValueError('ACTUAL_ORIGINAL_Q_PHI')
            progress['parent'] = production(public, obs, case['original_seeds'], case['actual_t'], S.PARENT, ms)
            progress['child'] = production(public, obs, case['original_seeds'], case['actual_t'], S.PROPOSAL, ms)
            if tuple(value._version for value in public.native.Q_1.parameters()) != public.parameter_versions or any(value.requires_grad or value.grad is not None for value in public.native.Q_1.parameters()):
                raise ValueError('IMMUTABLE_VICTIM_PARAMETERS')
            saved_raw = write_trajectory(ROOT, f'anchored_capacity_warm_second_case_{index}', attempt, progress)
            technical = validate_pair(progress)
            record = dict(status='COMPLETE', case=case, attempt=attempt, saved_raw=saved_raw,
                          saved_raw_bindings=[binding(ROOT / name) for name in saved_raw],
                          source_sha256=frozen['source_sha256'], technical=technical,
                          costs=dict(public.meter.counts), seconds=time.perf_counter() - started,
                          G='NOT_MEASURED', environment_queries=0, utc=C.utc())
            C.append(ROOT / 'COSTS.jsonl', dict(kind='FIXED_PARENT_CHILD_CASE', **record))
            local_charged = True
            C.append(C.ROOT / 'MODEL_ONLY_COSTS.jsonl', dict(kind=KIND + '_FIXED_PARENT_CHILD_CASE', **record))
            global_charged = True
            C.atomic(output, record)
            C.atomic(attempt_path, record)
            print('ANCHORED_CAPACITY_WARM_SECOND_FIXED_CASE', case['task']['system'], 'F/B', record['costs'].get('victim_F_calls'), record['costs'].get('victim_B_calls'), flush=True)
        except BaseException as error:
            if saved_raw is None and progress:
                saved_raw = write_trajectory(ROOT, f'anchored_capacity_warm_second_case_{index}', attempt, dict(progress, incomplete=True, error=repr(error)))
            record = dict(status='FAILED', error=repr(error), case=case, attempt=attempt, saved_raw=saved_raw,
                          saved_raw_bindings=[] if saved_raw is None else [binding(ROOT / name) for name in saved_raw],
                          costs={} if public is None else dict(public.meter.counts), seconds=time.perf_counter() - started,
                          source_sha256=frozen['source_sha256'], local_charge_already_recorded=local_charged,
                          global_charge_already_recorded=global_charged, environment_queries=0, G='NOT_MEASURED', utc=C.utc())
            C.atomic(attempt_path, record)
            C.append(ROOT / 'COSTS.jsonl', dict(record, kind='FAILED_FIXED_CASE', costs={} if local_charged else record['costs']))
            C.append(C.ROOT / 'MODEL_ONLY_COSTS.jsonl', dict(record, kind='FAILED_' + KIND, costs={} if global_charged else record['costs']))
            raise
    readback(frozen)


def main():
    args = sys.argv[1:]
    if len(args) > 1 or any(value not in ('--source-check', '--check', '--freeze-only', '--saved-readback', '--repair-saved') for value in args):
        raise ValueError('ONE_FINITE_EXPLICIT_DIAGNOSTIC_MODE')
    if args and args[0] in ('--source-check', '--check'):
        source_check()
        return
    C.inherited.initialize_cpu()
    frozen = freeze_cases()
    if args == ['--freeze-only']:
        print('ANCHORED_CAPACITY_WARM_SECOND_FIXED2_CASES_HELD 0queries')
        return
    if args in (['--saved-readback'], ['--repair-saved']):
        readback(frozen, args == ['--repair-saved'])
        return
    with C.lock(C.ROOT / 'WORKER.lock'):
        science(frozen)


if __name__ == '__main__':
    main()
