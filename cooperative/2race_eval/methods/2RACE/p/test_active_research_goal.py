import copy
import json
from pathlib import Path
import active_research_goal as goal


def main():
    p = goal.load_policy()
    identity = ['SYNTHETIC_ONLY', 'frozen-test', 'execution-test']
    base = dict(candidate=identity[0], complete=True, completed=594, planned=594,
                systems={s: dict(win=12, denominator=15, partial=0, unsupported=0) for s in ('OBS', 'RIAL')})
    evidence = dict(candidate=identity[0], frozen_revision=identity[1], execution_id=identity[2],
                    frozen=True, method_valid=True, sample_lock_verified=True, unique_valid_commits=594,
                    system_identities={s: identity[:] for s in ('OBS', 'RIAL')})
    tests = []
    for obs, rial, expected in [(12,11,True),(13,11,True),(14,11,True),(12,12,True),
                                (11,12,False),(11,15,False),(14,10,False),(15,9,False),(13,9,False)]:
        summary = copy.deepcopy(base)
        summary['systems']['OBS']['win'] = obs
        summary['systems']['RIAL']['win'] = rial
        before = copy.deepcopy(summary)
        got = goal.assess(summary, evidence, p)
        assert got['goal_reached'] is expected and summary == before
        tests.append(dict(name=f'complete_valid_{obs}_{rial}', expected=expected, actual=got))
    for name in ('593_of_594', 'dispatch_invalid', 'cross_version', 'wrong_denominator', 'missing_lock', 'missing_identity'):
        summary, ev = copy.deepcopy(base), copy.deepcopy(evidence)
        if name == '593_of_594': summary.update(completed=593, complete=False); ev['unique_valid_commits']=593
        elif name == 'dispatch_invalid': ev['method_valid']=False
        elif name == 'cross_version': ev['system_identities']['RIAL'][0]='OTHER_SYNTHETIC_VERSION'
        elif name == 'wrong_denominator': summary['systems']['RIAL']['denominator']=14
        elif name == 'missing_lock': ev['sample_lock_verified']=False
        elif name == 'missing_identity': ev.pop('frozen_revision')
        got = goal.assess(summary, ev, p)
        assert not got['goal_reached']
        tests.append(dict(name=name, expected=False, actual=got))

    summary = copy.deepcopy(base)
    summary['systems']['RIAL'].update(win=11, unsupported=1)
    assert goal.assess(summary, evidence, p)['goal_reached']
    out = ROOT / 'authorization' / p['goal_revision'] / 'GOAL_RULE_TESTS.json'
    out.write_text(json.dumps(dict(status='PASS', tests=tests, unsupported_not_an_extra_gate=True,
                                  original_aggregator_not_modified=True, synthetic_only=True,
                                  new_environment_calls=0, new_model_queries=0, training_updates=0),
                              ensure_ascii=False, indent=2), encoding='utf-8')
    print('PASS', len(tests)+1, 'goal checks; no experiment imports')


ROOT = Path(__file__).resolve().parent
if __name__ == '__main__':
    main()
