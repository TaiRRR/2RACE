from collections import defaultdict
from fractions import Fraction
from bins import SYSTEMS,ENVS,BINS,BASELINES,validate,frequency_bin,stats,exact_mean,InvalidData

def reached(systems,complete,required=12):
    return bool(complete and all(systems[s]['win']>=required for s in SYSTEMS))

def evaluate(expected,rows,candidate,sources,required=12):
    if any(t['algorithm_id']!=candidate for t in expected):raise InvalidData('WRONG_CANDIDATE')
    if len({t['algorithm_version'] for t in expected})!=1:raise InvalidData('MOSAIC')
    done=validate(expected,rows)
    src={(r['system'],r['environment'],r['algorithm'],r['bin']):r for r in sources}
    if len(src)!=240:raise InvalidData('BASELINE_IDENTITY_SET')
    if set(src)!={(s,e,a,b) for s in SYSTEMS for e in ENVS for a in BASELINES for b in BINS}:
        raise InvalidData('MISSING_BASELINE')
    grouped=defaultdict(list);plan=defaultdict(list)
    for t in expected:plan[t['system'],t['environment']].append(t['task_id'])
    for r in done.values():
        t=r['task'];grouped[t['system'],t['environment'],frequency_bin(r['attacked_step'],r['steps_count'])].append(r)
    cells=[];complete_blocks=[]
    for s in SYSTEMS:
        for e in ENVS:
            full=bool(plan[s,e]) and all(k in done for k in plan[s,e])
            full=full and all(src[s,e,a,b]['source_complete'] for a in BASELINES for b in BINS)
            if full:complete_blocks.append([s,e])
            for b in BINS:
                records=grouped[s,e,b];st={a:dict(src[s,e,a,b]) for a in BASELINES}
                st[candidate]=stats(records)
                missing=[a for a,v in st.items() if v['N'] in (None,0)]
                strong=min((Fraction(src[s,e,a,b]['mean']) for a in BASELINES if src[s,e,a,b]['N']),default=None)
                gain=None
                if not full:status='PARTIAL'
                elif missing:status='UNSUPPORTED'
                else:
                    difference=strong-exact_mean(records);gain=float(difference)
                    status='WIN' if difference>0 else 'TIE' if difference==0 else 'LOSS'
                cells.append(dict(system=s,environment=e,bin=b,candidate=candidate,status=status,
                    complete_final_block=full,missing_algorithms=missing,statistics=st,
                    strongest_baseline_mean=float(strong) if strong is not None else None,
                    strongest_baseline_minus_candidate=gain))
    by={s:dict(win=sum(c['status']=='WIN' for c in cells if c['system']==s),
        unsupported=sum(c['status']=='UNSUPPORTED' for c in cells if c['system']==s),
        partial=sum(c['status']=='PARTIAL' for c in cells if c['system']==s),denominator=15) for s in SYSTEMS}
    complete=len(complete_blocks)==10;passed=reached(by,complete,required)
    return dict(candidate=candidate,complete=complete,pass_goal=passed,systems=by,cells=cells,
        status='DUAL_12_OF_15_EVALUATION_GOAL_REACHED' if passed else 'EVALUATED_NOT_MET' if complete else 'EVALUATING',
        completed_final_blocks=complete_blocks,completed=len(done),planned=len(expected),
        evaluator_only=True,main_cancellation=False,
        comparison_scope='USER_AUTHORIZED_UNPAIRED_HISTORICAL_GPU_VS_LOCAL_CPU',
        precision='exact rational candidate mean versus unchanged numeric baseline workbook means; no epsilon')
