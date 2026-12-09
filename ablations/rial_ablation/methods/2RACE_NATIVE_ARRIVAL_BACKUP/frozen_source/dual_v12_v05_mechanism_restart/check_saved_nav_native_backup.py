import itertools, time, traceback
from collections import Counter, defaultdict
import numpy as np
import context as C
import public_navigation_belief as B
import nav_native_backup_value as V
from anchor_evidence import inputs, normal_signature, signature, save_csv
from rial_eval.storage import read_trajectory

OUT = C.ROOT / 'diagnostics/NATIVE_ARRIVAL_BACKUP'
SOURCE = 'R67_PUBLIC_NAVIGATION_INFORMATION_IMAGE'


def pure_tests():
    checked = 0
    worlds = np.asarray([[0, 12, 7, 18], [6, 1, 14, 28]], np.int64)
    next_actions = list(itertools.product(range(5), repeat=3))[::13]


    for L in range(2, 8):
        for a in next_actions:
            d = V.distances(V.advance(worlds, a))
            c1 = (V.distances(worlds) == 0).sum(axis=1)
            explicit = c1 * (c1 + 1) - 3
            for k in range(L - 1):
                c = (d <= k).sum(axis=1)
                explicit = explicit + c * (c + 1) - 3
            assert np.array_equal(explicit, V.score_after_feedback(worlds, a, L))
            checked += 1
    base = worlds[:1]
    scores = [(int(V.score_after_feedback(base, a, 7)[0]), a) for a in itertools.product(range(5), repeat=3)]
    low, high = min(scores), max(scores)
    assert low[0] < high[0]
    p = dict(sufficient=True, successors=[base, base], remaining=7,
             goals=[np.array([0]), np.array([0])])
    chosen, n = V.choose(p, [high[1], low[1]], 0)
    assert chosen == 1 and n['lower'] > 0
    assert V.choose(p, [low[1], low[1]], 0)[0] == 0
    assert V.choose(p, [low[1], low[1]], 1)[0] == 1
    assert V.choose(dict(p, goals=[np.array([0]), np.array([1])]), [high[1], low[1]], 0)[0] == 0
    try:
        V.choose(dict(p, sufficient=False), [high[1], low[1]], 0)
    except ValueError:
        pass
    else:
        raise AssertionError('MISSING_IMAGE_MUST_NOT_SCORE')
    try:
        V.score_after_feedback(base, low[1], 1)
    except ValueError:
        pass
    else:
        raise AssertionError('LAST_STEP_MUST_NOT_QUERY')
    return dict(explicit_tail_equalities=checked, strict_choice=True, exact_tie=True,
                immediate_arrival_guard=True, missing_image_rejected=True, last_step_rejected=True)


def main():
    assert not (OUT / 'SAVED_CHECK.json').exists()
    start = time.perf_counter()
    try:
        tests = pure_tests()
        counts = Counter(); groups = defaultdict(Counter); events = []; first = {}
        for task in C.tasks(SOURCE):
            if task['environment'] != 'Nav':
                continue
            system = task['system']; group = groups[system]; group['episodes'] += 1
            result = C.read(C.RUN / system / 'results' / (task['task_id'] + '.json'))
            raw = read_trajectory(C.RUN / system, result)
            support = B.Support()
            for row in raw['steps']:
                t = int(row['t']); x = inputs(raw, row); physical = [v[:27] for v in x]
                support.observe(physical, t); group['steps'] += 1
                cs = row['candidates']; L = int(task['horizon']) - t
                eligible = row['trigger'] and row['two_choice'] and not row['merge'] and len(cs) == 2 and all(c['legal_message'] is not None for c in cs) and L >= 2
                if eligible:
                    group['eligible_pairs'] += 1
                    normal = normal_signature(system, raw, row, x)
                    sigs = [signature(system, raw, row, c, normal) for c in cs]
                    p = V.prepare(support, physical, [s['env_actions'] for s in sigs], L)
                    group['complete_public_images'] += int(p['sufficient'])
                    options = []
                    for field in ('public_navigation_successor_control', 'public_navigation_information_image'):
                        note = (row.get(field) or {}).get('choice')
                        if note and note.get('applied') and note.get('virtual_joints') is not None:
                            options.append((field, note))
                    measured = None
                    if p['sufficient']:
                        for field, note in options:
                            js, qs, vv = note['virtual_joints'], note.get('virtual_Q'), note.get('virtual_inputs')
                            if qs is None or vv is None or any(j is None for branch in js for j in branch):
                                continue
                            expected = []
                            for physical_next, sig in zip(p['views'], sigs):
                                msg = [np.asarray(z, np.float32) for z in sig['payloads']]
                                expected.append([np.concatenate([physical_next[i], *msg[i:], *msg[:i]]).astype(np.float32) for i in range(3)])
                            assert all(np.array_equal(a, b) for branch, saved in zip(expected, vv) for a, b in zip(branch, saved)), 'RECORDED_REFERENCE_INPUT_BINDING'
                            assert all(int(np.argmax(q)) == int(j) for qq, jj in zip(qs, js) for q, j in zip(qq, jj)), 'RECORDED_NATIVE_JOINT_BINDING'
                            measured = (field, note, js); break
                    if measured is None:
                        group['NOT_MEASURED_COMPLETE_FEEDBACK'] += 1
                    else:
                        field, old, joints = measured; group['already_measured_pairs'] += 1
                        chosen, note = V.choose(p, joints, int(row['chosen']))
                        second_counts = [(V.distances(V.advance(w, np.asarray(j) % 5)) == 0).sum(axis=1) for w, j in zip(p['successors'], joints)]
                        tied = bool(np.array_equal(*second_counts))
                        group['next_arrival_ties'] += tied
                        group['strict_changes'] += note['changed']
                        group['changes_despite_next_arrival_tie'] += note['changed'] and tied
                        event = dict(task_id=task['task_id'], system=system, t=t, source_field=field,
                                     worlds=len(p['worlds']), original=row['chosen'], chosen=chosen,
                                     strict_change=note['changed'], lower=note['lower'], upper=note['upper'],
                                     next_arrival_tied=tied, reason=note['reason'],
                                     original_G='NOT_READ', new_G='NOT_MEASURED')
                        events.append(event)
                        if note['changed'] and system not in first:
                            first[system] = event
                actual = row['actual_response']['env_actions'] if system == 'RIAL' else row['actual_actions']
                support.advance_delivered(list(map(int, actual)))
        for g in groups.values():
            counts.update(g)
        assert counts['episodes'] == 108
        save_csv(OUT / 'SAVED_FEEDBACK_COMPARISON.csv', events)
        rec = dict(status='PASS_FINITE_PURE_AND_SAVED_NATIVE_FEEDBACK', source=SOURCE,
                   pure_tests=tests, counts=dict(counts), groups={k:dict(v) for k,v in groups.items()},
                   first_strict_changes=first, selection='Original task/time order; G/WIN not read or used.',
                   limitation='Old R67 behavior/history only; not evidence of actual R100 construction or full-G benefit. Missing Q remains NOT_MEASURED.',
                   model_F=0, model_B=0, PGD=0, environment_calls=0, TRAIN=0,
                   seconds=time.perf_counter()-start, utc=C.utc())
        C.atomic(OUT / 'SAVED_CHECK.json', rec)
        print('NATIVE_ARRIVAL_BACKUP_SAVED', dict(counts), flush=True)
    except BaseException as exc:
        C.atomic(OUT / 'SAVED_FAILURE.json', dict(error=repr(exc), traceback=traceback.format_exc(),
                 seconds=time.perf_counter()-start, model_F=0, model_B=0, PGD=0, environment_calls=0, TRAIN=0, utc=C.utc()))
        raise


if __name__ == '__main__':
    main()
