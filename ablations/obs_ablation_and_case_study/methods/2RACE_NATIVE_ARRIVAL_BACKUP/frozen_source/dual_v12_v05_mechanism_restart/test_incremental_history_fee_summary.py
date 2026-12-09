import copy
import hashlib
import json
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from incremental_history_fee_summary import combine, digest, ledger_suffix, install_for_future_finite_run

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'diagnostics/INCREMENTAL_HISTORY_FEE_SUMMARY'


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding='utf-8')


def main():
    began = time.perf_counter()
    target = OUT/'SYNTHETIC_TEST.json'
    if target.exists():
        raise ValueError('REUSE_EXISTING_TEST')
    OUT.mkdir(exist_ok=True)
    fixture = OUT/'fixture_000'
    fixture.mkdir()
    base = dict(new_costs=dict(F=98, B=30, loads=3), attempt_status=dict(COMPLETE=2, INTERRUPTED_UNFLUSHED=1),
                episode_inclusive_seconds=5., unflushed_unknown_attempts=['HISTORICAL_UNKNOWN'],
                old_costs_preserved='ORIGINAL_HISTORY_UNCHANGED', wall_timer='NESTED_NOT_ADDITIVE')
    old = b'{"costs":{"loads":3}}\n'
    binding = dict(bytes=len(old), sha256=digest(old))
    suffix = b'{"costs":{"loads":2}}\n'
    assert ledger_suffix(old+suffix, binding) == [dict(costs=dict(loads=2))]
    cases = ['ONLY_SUFFIX_COUNTS_SHARED_LOAD_ONCE']
    for bad, expected in ((old[:-1], 'HISTORICAL_LEDGER_PREFIX_CHANGED'),
                          (b'X'+old[1:], 'HISTORICAL_LEDGER_PREFIX_CHANGED'),
                          (old+suffix[:-1], 'INCOMPLETE_LEDGER_APPEND')):
        try: ledger_suffix(bad,binding)
        except ValueError as error: assert str(error)==expected
        else: raise AssertionError('CORRUPTED_LEDGER_ACCEPTED')
        cases.append(expected)
    task = dict(system='OBS', algorithm_id='SYNTHETIC_NEW', task_id='SYNTHETIC_TASK')
    root = fixture
    for candidate in ('SYNTHETIC_OLD','SYNTHETIC_NEW'):
        (root/'candidates'/candidate).mkdir(parents=True)
    (root/'MODEL_LOAD_COSTS.jsonl').write_bytes(old+suffix)
    (root/'CHECK_COSTS.jsonl').write_bytes(b'{"costs":{"F":7}}\n')
    baseline = dict(schema='CLOSED_GLOBAL_FEE_BASELINE_V1', predecessor='SYNTHETIC_OLD',
        aggregate=base, historical_attempts_immutable=True, registered_candidates=['SYNTHETIC_OLD'],
        ledger_prefixes={'MODEL_LOAD_COSTS.jsonl':binding,
                        'CHECK_COSTS.jsonl':dict(bytes=0,sha256=digest(b''))})
    baseline_path=root/'baseline.json';write(baseline_path,baseline)
    attempt0=root/'run/OBS/attempts/SYNTHETIC_TASK/attempt_000.json'
    row0=dict(task=task,status='RUNNING',costs=dict(F=5,B=2),elapsed_seconds=1.)
    write(attempt0,row0)
    def no_history_scan(): raise AssertionError('OLD_ATTEMPTS_MUST_NOT_BE_SCANNED')
    C=SimpleNamespace(ROOT=root,RUN=root/'run',read=lambda p:json.loads(p.read_text('utf-8')),costs=no_history_scan)
    runner=SimpleNamespace(C=C)
    assert install_for_future_finite_run(runner,[task],baseline_path) is no_history_scan
    first=C.costs()
    assert first['new_costs']==dict(F=110,B=32,loads=5)
    assert first['attempt_status']==dict(COMPLETE=2,INTERRUPTED_UNFLUSHED=1,RUNNING=1)
    assert first['episode_inclusive_seconds']==6. and first==C.costs()
    cases.extend(['RUNNING_ATTEMPT_INCLUDED','REPEATED_REPORT_NO_DOUBLE_COUNT','FROZEN_BASELINE_NOT_MUTATED'])
    assert json.loads(baseline_path.read_text())==baseline and baseline['aggregate']==base

    row0=dict(task=task,status='FAILED',costs=dict(F=6,B=3))
    write(attempt0,row0)
    attempt1=attempt0.with_name('attempt_001.json')
    row1=dict(task=task,status='COMPLETE',costs=dict(F=9,B=4),elapsed_seconds=2.)
    write(attempt1,row1)
    result=C.costs()
    assert result['new_costs']==dict(F=120,B=37,loads=5)
    assert result['attempt_status']==dict(COMPLETE=3,INTERRUPTED_UNFLUSHED=1,FAILED=1)
    assert result['episode_inclusive_seconds']==7.
    assert result['unflushed_unknown_attempts']==['HISTORICAL_UNKNOWN',str(attempt0)]
    assert result==C.costs()
    cases.extend(['FAILED_AND_RETRIED_ATTEMPTS_BOTH_PAID','UNKNOWN_DURATION_NOT_ZERO','REPEATED_FINAL_NO_DOUBLE_COUNT'])
    try: combine(base,[('same',row0),('same',row1)],[])
    except ValueError as error: assert str(error)=='DUPLICATE_ATTEMPT_PATH'
    else: raise AssertionError('DUPLICATE_ATTEMPT_ACCEPTED')
    cases.append('DUPLICATE_ATTEMPT_REJECTED')
    write(attempt1,dict(row1,task=dict(task,task_id='WRONG')))
    try:C.costs()
    except ValueError as error:assert str(error)=='FEE_ATTEMPT_TASK_IDENTITY'
    else:raise AssertionError('OTHER_TASK_ACCEPTED')
    cases.append('OTHER_TASK_REJECTED');write(attempt1,row1)
    try:install_for_future_finite_run(runner,[task],baseline_path)
    except ValueError as error:assert str(error)=='NO_DUPLICATE_FEE_ADAPTER'
    else:raise AssertionError('DOUBLE_INSTALL_ACCEPTED')
    cases.append('DOUBLE_INSTALL_REJECTED')
    baseline_path.write_bytes(baseline_path.read_bytes()+b' ')
    try:C.costs()
    except ValueError as error:assert str(error)=='FROZEN_FEE_BASELINE_CHANGED'
    else:raise AssertionError('BASELINE_EDIT_ACCEPTED')
    cases.append('BASELINE_EDIT_REJECTED')
    write(target,dict(status='PASS_SYNTHETIC_LEDGER_ONLY',cases=cases,seconds=time.perf_counter()-began,
        sources={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in
                 ('incremental_history_fee_summary.py','test_incremental_history_fee_summary.py')},
        real_model_calls=0,environment_calls=0,PGD=0,TRAIN=0,real_ledgers_changed=False,
        actual_baseline_captured=False,installed_in_R80=False,
        limitations='Requires a closed baseline and immutable older attempt fees; historical corrections invalidate it. No measured runtime speedup claimed.'))
    print('INCREMENTAL_FEE_SYNTHETIC_PASS',len(cases),flush=True)


if __name__=='__main__':
    began=time.perf_counter()
    try:main()
    except BaseException as e:
        OUT.mkdir(exist_ok=True)
        write(OUT/f'FAILURE_{len(list(OUT.glob("FAILURE_*.json"))):03d}.json',dict(error=repr(e),
            traceback=traceback.format_exc(),seconds=time.perf_counter()-began,
            real_model_calls=0,environment_calls=0,PGD=0,TRAIN=0))
        raise
