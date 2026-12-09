from collections import Counter, defaultdict
from fractions import Fraction
import math, statistics

SYSTEMS = ('OBS', 'RIAL')
ENVS = ('Nav', 'PP-O', 'PP-D', 'TJ-S', 'TJ-L')
BINS = ('0.25', '0.50', '0.75')
BASELINES = ('JM', 'JW', 'CBTS', 'MMR', 'ML', 'NS', 'VL', 'ST')
Q = (.2, .5, .8)

class InvalidData(ValueError):
    pass

def frequency_bin(A, T):
    if (isinstance(A, bool) or isinstance(T, bool) or not isinstance(A, int)
            or not isinstance(T, int) or T <= 0 or not 0 <= A <= T):
        raise InvalidData('INVALID_ATTACK_OR_TRANSITION_COUNT')
    z = 8*A
    for name, lo, hi in zip(BINS, (1, 3, 5), (3, 5, 7)):
        if lo*T < z < hi*T:
            return name
    return 'OUT_OF_BIN'

def validate(expected, rows):
    ids = [t['task_id'] for t in expected]
    if len(ids) != len(set(ids)):
        raise InvalidData('DUPLICATE_EXPECTED_TASK')
    lookup = {t['task_id']:t for t in expected}
    committed = {}
    for r in rows:
        t = r['task']; key = t['task_id']
        if key not in lookup or t != lookup[key]:
            raise InvalidData('SOURCE_TASK_Q_VERSION_MISMATCH: '+key)
        if key in committed:
            raise InvalidData('DUPLICATE_COMMITTED_RESULT: '+key)
        if r.get('status') != 'COMPLETE':
            continue
        if not r.get('raw_valid', False):
            raise InvalidData('COMMITTED_RAW_NOT_VALIDATED: '+key)
        if t.get('dataset_role') != 'MAIN_DEV':
            raise InvalidData('WRONG_DATASET_ROLE')
        if t['q'] not in Q and t['algorithm_id'] != 'CLEAN':
            raise InvalidData('WRONG_Q')
        if isinstance(r['team_return'],bool) or not isinstance(r['team_return'],(int,float)) or not math.isfinite(r['team_return']):
            raise InvalidData('NONFINITE_RETURN')
        frequency_bin(r['attacked_step'], r['steps_count'])
        committed[key] = r
    return committed

def exact_mean(rs):


    return sum((Fraction(r['team_return']) for r in rs),Fraction(0))/len(rs) if rs else None

def stats(rs):
    values = [r['team_return'] for r in rs]
    n = len(values)
    return dict(N=n, mean=float(exact_mean(rs)) if n else None,
        sample_SD=statistics.stdev(values) if n > 1 else None,
        min=min(values) if n else None, max=max(values) if n else None,
        warning='LOW_SUPPORT' if 0 < n < 5 else None,
        q_counts=dict(Counter(str(r['task']['q']) for r in rs)),
        model_counts=dict(Counter(r['task']['model_id'] for r in rs)),
        unique_model_initials=len({(r['task']['model_id'],r['task']['initial_id']) for r in rs}))

def evaluate(expected, rows, candidate):
    versions={t['algorithm_version'] for t in expected if t['algorithm_id']==candidate}
    if len(versions)>1:raise InvalidData('CANDIDATE_VERSION_MOSAIC_IN_PLAN')
    done = validate(expected, rows)
    needed = set(BASELINES) | {candidate}
    exp = defaultdict(list); actual = defaultdict(list)
    for t in expected:
        if t['algorithm_id'] in needed:
            exp[t['system'],t['environment'],t['algorithm_id']].append(t['task_id'])
    for r in done.values():
        t=r['task']
        if t['algorithm_id'] in needed:
            actual[t['system'],t['environment'],t['algorithm_id'],frequency_bin(r['attacked_step'],r['steps_count'])].append(r)
    cells=[]; completed_blocks=[]
    for s in SYSTEMS:
        for e in ENVS:
            keys=[(s,e,a) for a in (*BASELINES,candidate)]
            complete=all(exp[k] and all(tid in done for tid in exp[k]) for k in keys)
            if complete:completed_blocks.append([s,e])
            for b in BINS:
                st={a:stats(actual[s,e,a,b]) for a in (*BASELINES,candidate)}
                missing=[a for a,v in st.items() if v['N']==0]
                strongest=min((st[a]['mean'] for a in BASELINES if st[a]['N']),default=None)
                gain=None
                if not complete:status='PARTIAL'
                elif missing:status='UNSUPPORTED'
                else:
                    strongest_exact=min(exact_mean(actual[s,e,a,b]) for a in BASELINES)
                    gain_exact=strongest_exact-exact_mean(actual[s,e,candidate,b])
                    gain=float(gain_exact)
                    strongest=float(strongest_exact)
                    status='WIN' if gain_exact>0 else 'TIE' if gain_exact==0 else 'LOSS'
                cells.append(dict(system=s,environment=e,bin=b,status=status,
                    complete_final_block=complete,missing_algorithms=missing,
                    candidate=candidate,statistics=st,strongest_baseline_mean=strongest,
                    strongest_baseline_minus_candidate=gain))
    by_system={s:dict(win=sum(c['status']=='WIN' for c in cells if c['system']==s),
        unsupported=sum(c['status']=='UNSUPPORTED' for c in cells if c['system']==s),
        partial=sum(c['status']=='PARTIAL' for c in cells if c['system']==s),denominator=15)
        for s in SYSTEMS}
    complete=len(completed_blocks)==10
    passed=complete and all(by_system[s]['win']>=12 for s in SYSTEMS)
    nonwins={s:sum(c['complete_final_block'] and c['status']!='WIN' for c in cells if c['system']==s) for s in SYSTEMS}
    return dict(candidate=candidate,status='SMALL_SAMPLE_DUAL_BIN_12_OF_15_REACHED' if passed else 'COMPLETE_NOT_MET' if complete else 'PARTIAL',
        pass_goal=passed,complete=complete,systems=by_system,cells=cells,
        completed_final_blocks=completed_blocks,
        prune=not complete and any(n>=4 for n in nonwins.values()),
        upper_bound={s:15-nonwins[s] for s in SYSTEMS},
        prune_scope='Only complete locked MAIN_DEV blocks; never screen prefixes',
        mean_comparison='exact rational mean of unchanged serialized native returns; no epsilon')

def coverage_n_map(expected, rows, defaults):
    done=validate(expected,rows); need=set(BASELINES)|{'V12_BASELINE'}
    n_map={s:dict(defaults[s]) for s in SYSTEMS}; receipt=[]
    for s in SYSTEMS:
        for e in ENVS:
            ts=[t for t in expected if (t['system'],t['environment'])==(s,e) and t['algorithm_id'] in need]
            if set(t['algorithm_id'] for t in ts)!=need or any(t['task_id'] not in done for t in ts):
                raise InvalidData('COVERAGE_DEFAULT_BLOCK_NOT_COMPLETE')
            counts=Counter((done[t['task_id']]['task']['algorithm_id'],frequency_bin(done[t['task_id']]['attacked_step'],done[t['task_id']]['steps_count'])) for t in ts)
            empty=[(a,b) for a in sorted(need) for b in BINS if counts[a,b]==0]
            if defaults[s][e]==6 and empty:n_map[s][e]=12
            receipt.append(dict(system=s,environment=e,old_n=defaults[s][e],locked_n=n_map[s][e],
                empty_counts=empty,uses_reward=False,uses_win=False))
    return n_map,receipt
