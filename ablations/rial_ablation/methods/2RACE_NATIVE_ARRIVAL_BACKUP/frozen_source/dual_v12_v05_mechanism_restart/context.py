import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'dual_v12_bin1215'
sys.path.insert(0,str(OLD))
import core as inherited


sys.path.remove(str(OLD))
sys.path.append(str(OLD))
from rial_eval.storage import atomic,atomic_bytes,append,read,utc,existing,lock
from bins import SYSTEMS,ENVS,BASELINES,Q,validate,stats,frequency_bin,exact_mean
ENGINE=inherited.ENGINE
PYTHON=inherited.PYTHON
RUN=ROOT/'run'
VERSION='V12_V05_MECHANISM_RESTART_CPU_V1'

def update(**fields):
    p=ROOT/'STATE.json';state=read(p) if p.exists() else {}
    state.update(fields,updated_utc=utc());atomic(p,state);return state

def tasks(candidate):
    out=inherited.tasks(read(OLD/'SAMPLE_PLAN_LOCK.json')['n_map'],[candidate])
    for t in out:
        t['version']=VERSION
        t['task_id']='RESTART_'+t['task_id']
    return out

def results(ts):
    out=[]
    for t in ts:
        r=existing(RUN/t['system'],t)
        if r is not None:
            if r['phi']!=t['actual_phi']:raise ValueError('RESULT_PHI_DRIFT')
            out.append(dict(r,raw_valid=True))
    return out

def costs():
    from collections import Counter
    totals=Counter();status=Counter();elapsed=0.;unknown=[]
    for s in SYSTEMS:
        for p in (RUN/s/'attempts').glob('*/*.json'):
            r=read(p);totals.update(r.get('costs',{}));status[r['status']]+=1
            if 'elapsed_seconds' in r:elapsed+=r['elapsed_seconds']
            elif r['status']!='RUNNING':unknown.append(str(p))
    for p in (ROOT/'MODEL_LOAD_COSTS.jsonl',ROOT/'CHECK_COSTS.jsonl'):
        if p.exists():
            for line in p.read_text('utf-8').splitlines():
                r=__import__('json').loads(line);totals.update(r.get('costs',{}))
    return dict(new_costs=dict(totals),attempt_status=dict(status),episode_inclusive_seconds=elapsed,
                unflushed_unknown_attempts=unknown,old_costs_preserved='SOURCE_INDEX.json -> original ledgers',
                wall_timer='COMMANDS.jsonl and TIMING.jsonl; nested durations not additive')
