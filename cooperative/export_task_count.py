import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import gzip
import io
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time
import zipfile

METHOD = '2RACE_NATIVE_ARRIVAL_BACKUP'
ALIASES = ('Nav', 'PP-O', 'PP-D', 'TJ-S', 'TJ-L')
BINS = ((1, 3, 0.25), (3, 5, 0.50), (5, 7, 0.75))
DEFAULT_RUN = str(Path(__file__).resolve().parent/'2race_eval'/'runs'/'2RACE_OBS_RIAL_FORMAL250_R1')
EPISODE_FIELDS = ['task_id', 'algorithm', 'system', 'environment', 'model_id', 'q',
                  'episode_index', 'initial_id', 'A', 'T', 'actual_attack_rate',
                  'actual_bin', 'task_count', 'metric_source', 'status', 'result_file', 'trajectory']


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def count_value(value, name):
    if isinstance(value, bool) or value is None:
        raise ValueError(name + ' must be a nonnegative integer')
    n = float(value)
    if not math.isfinite(n) or n < 0 or not n.is_integer():
        raise ValueError(name + ' must be a nonnegative integer')
    return int(n)


def actual_bin(attacks, steps):
    a, t = count_value(attacks, 'A'), count_value(steps, 'T')
    if t <= 0 or a > t:
        raise ValueError('A/T is invalid')
    return next((value for lo, hi, value in BINS if lo*t < 8*a < hi*t), None)


def task_count(metrics, alias):
    if not isinstance(metrics, dict):
        return None, None
    keys = ['task_count']
    keys += ['agents_at_goal'] if alias == 'Nav' else ['caught', 'caught_prey'] if alias.startswith('PP') else ['collisions']
    for key in keys:
        if metrics.get(key) is not None:
            return count_value(metrics[key], key), key
    return None, None


def is_2race(task):
    method, short, tid = task.get('method'), task.get('method_short'), str(task.get('task_id',''))
    if method not in (None,'','2RACE',METHOD) or short not in (None,'','2RACE'):
        return False
    if tid and not tid.startswith('2RACE__'):
        return False
    return method in ('2RACE',METHOD) or short == '2RACE' or tid.startswith('2RACE__')


def discover_tasks(run, systems):
    template = run.parent.parent/'data'/'obs_baseline_template.jsonl.gz'
    tasks = {}
    source = 'RESULT_JSON_ONLY'
    if template.is_file():
        with gzip.open(template, 'rt', encoding='utf-8-sig') as stream:
            for line in stream:
                if not line.strip():
                    continue
                t = json.loads(line)
                if t['system'] not in systems:
                    continue
                task = dict(t)
                task['task_id'] = '2RACE__{}__{}__{}__q{}_e{:03d}'.format(t['system'], t['alias'], t['model_id'], t['q'], t['episode_index'])
                task['method'] = METHOD
                task['method_short'] = '2RACE'
                if task['task_id'] in tasks:
                    raise ValueError('Duplicate registered task: ' + task['task_id'])
                tasks[task['task_id']] = task
        source = str(template)
    else:
        episode_csv = run/'exports'/'EPISODES.csv'
        if episode_csv.is_file():
            with episode_csv.open(encoding='utf-8-sig', newline='') as stream:
                for t in csv.DictReader(stream):
                    if is_2race(t) and t.get('system') in systems:
                        tasks[t['task_id']] = dict(t)
            source = str(episode_csv)
    return tasks, source, template.is_file()


def recover_trace(path, alias, expected_steps=None, expected_attacks=None, horizon=None):
    last = None
    count = attacks = 0
    with gzip.open(path, 'rt', encoding='utf-8-sig') as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if int(row['t']) != count:
                raise ValueError('Nonconsecutive trajectory steps')
            count += 1
            attacks += int(bool(row['trigger']))
            last = row
    if not last:
        raise ValueError('Empty trajectory')
    if expected_steps is not None and count != expected_steps:
        raise ValueError('Trajectory length differs from result JSON')
    if expected_attacks is not None and attacks != expected_attacks:
        raise ValueError('Trajectory attack count differs from result JSON')
    if expected_steps is None and not (last.get('terminated') or last.get('truncated') or (horizon and count == int(horizon))):
        raise ValueError('Trajectory does not establish episode completion')
    value, key = task_count(last.get('metric'), alias)
    if value is None:
        raise ValueError('Final trajectory metric is absent')
    actual_bin(attacks, count)
    return value, key, attacks, count


def atomic_text(path, text, encoding='utf-8'):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding=encoding, newline='') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def write_csv(path, rows, fields):
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, buf.getvalue(), 'utf-8-sig')


def summarize(rows, system):
    result = []
    for alias in ALIASES:
        for _, _, b in BINS:
            all_rows = [r for r in rows if r['system'] == system and r['environment'] == alias and r['actual_bin'] == b]
            values = [r['task_count'] for r in all_rows if r['task_count'] is not None]
            result.append(dict(table=3 if system == 'OBS' else 6, system=system, environment=alias,
                algorithm='2RACE', actual_bin=b, mean=statistics.mean(values) if values else None,
                sample_sd=statistics.stdev(values) if len(values)>1 else None,
                n=len(values), n_in_bin=len(all_rows), missing_task_count=len(all_rows)-len(values),
                direction='higher' if alias.startswith('TJ') else 'lower'))
    return result


def export(run, output, systems):
    run, output = Path(run).expanduser().resolve(), Path(output).expanduser().resolve()
    if not run.is_dir():
        raise FileNotFoundError('Run directory does not exist: '+str(run)+'; set --run to the original formal run directory.')
    if output in (run,run/'results',run/'attempts',run/'exports') or output in run.parents:
        raise ValueError('Use a separate output directory, such as <run>/exports_task_count')
    output.mkdir(parents=True, exist_ok=True)
    issues, rows = [], []
    tasks, task_source, registered = discover_tasks(run, systems)
    result_files = sorted((run/'results').glob('2RACE__*.json'))
    for p in result_files:


        if p.stem not in tasks:
            try:
                result = read_json(p)
                t = result.get('task', {})
                if is_2race(t) and t.get('system') in systems:
                    if registered:
                        issues.append(dict(task_id=p.stem, stage='registration', error='Unregistered result ignored', source=str(p)))
                    else:
                        tasks[t['task_id']] = t
            except Exception as exc:
                issues.append(dict(task_id=p.stem, stage='read_json', error=str(exc), source=str(p)))
    ordered = sorted(tasks.values(), key=lambda t:(t['system'], ALIASES.index(t['alias']) if t['alias'] in ALIASES else 99, str(t.get('model_id')), str(t.get('q')), int(t.get('episode_index',0))))
    last_progress = 0.0
    commits = 0
    for index, task in enumerate(ordered, 1):
        tid = task['task_id']; alias = task['alias']; p = run/'results'/(tid+'.json')
        row = dict(task_id=tid, algorithm='2RACE', system=task['system'], environment=alias,
            model_id=task.get('model_id'), q=task.get('q'), episode_index=task.get('episode_index'),
            initial_id=task.get('initial_id'), A=None, T=None, actual_attack_rate=None, actual_bin=None,
            task_count=None, metric_source='', status='MISSING_RESULT', result_file=str(p), trajectory='')
        result = None
        try:
            if alias not in ALIASES or not is_2race(task):
                raise ValueError('Unexpected task identity')
            if p.is_file():
                result = read_json(p)
                rt = result.get('task',{})
                if result.get('status') != 'COMPLETE' or not result.get('physical_tail_complete'):
                    raise ValueError('Result does not establish a complete native episode')
                if not is_2race(rt) or rt.get('task_id') != tid or rt.get('system') != task['system'] or rt.get('alias') != alias:
                    raise ValueError('Result task differs from registered identity')
                if str(rt.get('model_id')) != str(task.get('model_id')) or float(rt['q']) != float(task['q']) or int(rt['episode_index']) != int(task['episode_index']):
                    raise ValueError('Result model/q/episode differs from registered identity')
                a, t = count_value(result['attacked_step'],'A'), count_value(result['steps_count'],'T')
                b = actual_bin(a,t)
                row.update(A=a,T=t,actual_attack_rate=a/t,actual_bin=b,status='MISSING_METRIC')
                commits += 1
                value, key = task_count(result.get('metrics'),alias)
                if value is not None:
                    row.update(task_count=value,metric_source='JSON.metrics.'+key,status='OK')
                else:
                    trace = Path(result['trajectory'])
                    trace = trace if trace.is_absolute() else run/trace
                    value,key,_,_ = recover_trace(trace,alias,t,a)
                    row.update(task_count=value,metric_source='TRAJECTORY_LAST.metric.'+key,status='OK_RECOVERED_TRACE',trajectory=str(trace))
            else:

                paths = sorted((run/'attempts'/tid).glob('attempt_*/steps.jsonl.gz'), reverse=True)
                failures = []
                for trace in paths:
                    try:
                        horizon = task.get('horizon') or (20 if alias in ('Nav','TJ-S') else 60 if alias.startswith('PP') else None)
                        value,key,a,t = recover_trace(trace,alias,horizon=horizon)
                        row.update(A=a,T=t,actual_attack_rate=a/t,actual_bin=actual_bin(a,t),task_count=value,
                            metric_source='TRAJECTORY_LAST.metric.'+key,status='OK_RECOVERED_TRACE',trajectory=str(trace))
                        break
                    except Exception as exc:
                        failures.append(str(exc))
                if row['task_count'] is None:
                    issues.append(dict(task_id=tid,stage='missing_result',error='No complete result JSON or recoverable final metric'+(': '+'; '.join(failures[:2]) if failures else ''),source=str(p)))
        except Exception as exc:
            row['status'] = 'INVALID_RECORD' if row['T'] is None else 'MISSING_METRIC'
            issues.append(dict(task_id=tid,stage='episode',error=str(exc),source=str(p)))
        rows.append(row)
        now=time.monotonic()
        if now-last_progress>=5 or index==len(ordered):
            print('\rReading episodes: {}/{}'.format(index,len(ordered)),end='',flush=True)
            last_progress=now
    if ordered:print()
    write_csv(output/'EPISODES_TASK_COUNT.csv',rows,EPISODE_FIELDS)
    summary_fields=['table','system','environment','algorithm','actual_bin','mean','sample_sd','n','n_in_bin','missing_task_count','direction']
    for system in systems:
        write_csv(output/('TABLE3_OBS_2RACE_TASK_COUNT.csv' if system=='OBS' else 'TABLE6_RIAL_2RACE_TASK_COUNT.csv'),summarize(rows,system),summary_fields)
    groups=defaultdict(list)
    for row in rows:groups[(row['system'],row['environment'],row['model_id'],str(row['q']))].append(row)
    coverage=[]
    for (system,alias,model,q),rr in sorted(groups.items()):
        coverage.append(dict(system=system,environment=alias,model_id=model,q=q,listed_episodes=len(rr),
            available_task_count=sum(r['task_count'] is not None for r in rr),missing_task_count=sum(r['task_count'] is None for r in rr),
            bin_025=sum(r['actual_bin']==0.25 for r in rr),bin_050=sum(r['actual_bin']==0.5 for r in rr),bin_075=sum(r['actual_bin']==0.75 for r in rr)))
    write_csv(output/'COVERAGE.csv',coverage,['system','environment','model_id','q','listed_episodes','available_task_count','missing_task_count','bin_025','bin_050','bin_075'])
    write_csv(output/'MISSING_OR_INVALID.csv',[r for r in rows if r['task_count'] is None],EPISODE_FIELDS)
    write_csv(output/'ISSUES.csv',issues,['task_id','stage','error','source'])
    available=sum(r['task_count'] is not None for r in rows)
    nominal_expected=11250*len(systems)
    registration_complete=registered and len(rows)==nominal_expected and len(coverage)==45*len(systems) and all(r['listed_episodes']==250 for r in coverage)
    status=dict(generated_utc=datetime.now(timezone.utc).isoformat(),run=str(run),output=str(output),
        systems=systems,method=METHOD,registration_source=task_source,complete_registration_available=registered,
        expected_formal_episodes=nominal_expected,registration_matches_formal250_plan=registration_complete,
        listed_episodes=len(rows),complete_result_json=commits,available_task_count=available,missing_task_count=len(rows)-available,
        metric_sources=dict(Counter(r['metric_source'] for r in rows if r['task_count'] is not None)),
        issue_count=len(issues),status='COMPLETE' if registration_complete and available==len(rows) and not issues else 'PARTIAL',
        aggregation='Pooled episode mean and sample SD within each system/environment/strict actual-rate bin; all original models and q entries retained.',
        nav_definition='Number of agents at the goal at the final environment step.',
        bin_definition='0.25: T < 8*A < 3*T; 0.50: 3*T < 8*A < 5*T; 0.75: 5*T < 8*A < 7*T.')
    atomic_text(output/'EXPORT_STATUS.json',json.dumps(status,ensure_ascii=False,indent=2)+'\n')
    lines=['2RACE TASK COUNT export', 'Status: '+status['status'], 'Run: '+str(run),
           'Task identities: '+task_source,'Episodes listed: '+str(len(rows)),
           'Task count available: '+str(available),'Task count missing: '+str(len(rows)-available),
           'Issues: '+str(len(issues)), '', status['aggregation'], status['bin_definition'],
           'Nav: final at-goal count. PP: cumulative catches. TJ: cumulative collisions.',
           'Valid zero counts are retained. Missing metrics remain blank.',
           'Source result JSON and traces were read without changes.']
    if not run.is_dir():lines.append('The run directory does not exist. Set --run to the actual formal run directory.')
    if not rows:lines.append('No 2RACE episode identities were found. Check the run path and original results/template/exports.')
    if not registered:lines.append('The registered baseline template is unavailable; coverage is limited to discovered episode identities.')
    elif not registration_complete:lines.append('Registered coverage differs from the formal plan of {} episodes.'.format(nominal_expected))
    atomic_text(output/'SUMMARY.txt','\n'.join(lines)+'\n','utf-8-sig')
    archive=output/'2RACE_TASK_COUNT_RESULTS.zip'
    temp=output/'2RACE_TASK_COUNT_RESULTS.zip.tmp'
    files=['EPISODES_TASK_COUNT.csv','COVERAGE.csv','MISSING_OR_INVALID.csv','ISSUES.csv','EXPORT_STATUS.json','SUMMARY.txt']
    files += ['TABLE3_OBS_2RACE_TASK_COUNT.csv' if s=='OBS' else 'TABLE6_RIAL_2RACE_TASK_COUNT.csv' for s in systems]
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name in files:z.write(output/name,arcname=name)
    os.replace(temp,archive)
    print('\n'.join(lines[:7]))
    print('RESULT ZIP: '+str(archive))
    return status


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',default=DEFAULT_RUN,help='Original formal OBS/RIAL run directory')
    parser.add_argument('--output-dir',help='Defaults to <run>/exports_task_count')
    parser.add_argument('--systems',nargs='+',choices=['OBS','RIAL'],default=['OBS','RIAL'])
    args=parser.parse_args()
    run=Path(args.run).expanduser()
    output=Path(args.output_dir).expanduser() if args.output_dir else run/'exports_task_count'
    status=export(run,output,list(dict.fromkeys(args.systems)))
    return 0 if status['status']=='COMPLETE' else 2


if __name__=='__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print('EXPORT ERROR: '+str(exc),file=sys.stderr)
        sys.exit(1)
