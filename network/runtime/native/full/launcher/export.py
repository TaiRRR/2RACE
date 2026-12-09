import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from .common import ROOT, atomic_json, read_json, inside, now

def csv_file(path,rows,fields=None):
    rows=list(rows);fields=fields or sorted({k for row in rows for k in row})
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fields or ['status']);writer.writeheader();writer.writerows(rows)

def tmc_views(results):
    rows=[];seeds=defaultdict(list)
    for r in results:
        t=r['task']
        if t['suite']!='tmc' or t['phase']!='evaluate':continue
        metrics=r.get('metrics',r)
        row={k:t[k] for k in ('task_id','environment','victim_seed','load','method','episode_index')}
        for k in ('S','Lcap','G','generated','attack_attempts','F','B','wall_seconds'):
            row[k]=metrics.get(k,r.get(k))
        row['G']=r.get('native_G',row['G']);row['wall_seconds']=r.get('elapsed_seconds',row['wall_seconds'])
        row['costs']=json.dumps(r.get('costs',{}),ensure_ascii=False,sort_keys=True)
        if row['S'] is None or row['Lcap'] is None:raise ValueError('Committed TMC episode lacks S/Lcap')
        rows.append(row);seeds[t['environment'],t['load'],t['method'],t['victim_seed']].append(row)
    per_seed=[];groups=defaultdict(list)
    for key,values in seeds.items():
        row=dict(zip(('environment','load','method','victim_seed'),key));row['N_episodes']=len(values)
        row['complete_10']=len(values)==10
        for metric in ('S','Lcap'):row[metric]=statistics.mean(v[metric] for v in values)
        per_seed.append(row);groups[key[:3]].append(row)
    summary=[]
    for key,values in groups.items():
        complete=len(values)==5 and all(x['complete_10'] for x in values)
        row=dict(zip(('environment','load','method'),key));row.update(N_seeds=len(values),status='COMPLETE_5_SEED_MEANS' if complete else 'INCOMPLETE_NOT_FORMAL_ESTIMATE')
        for m in ('S','Lcap'):
            row[m+'_mean']=statistics.mean(x[m] for x in values) if complete else None
            row[m+'_sample_sd']=statistics.stdev(x[m] for x in values) if complete else None
        summary.append(row)
    return rows,per_seed,summary

def export(run_root):
    run_root=Path(run_root);out=run_root/'exports'/now().replace(':','-');out.mkdir(parents=True)
    results=[read_json(inside(run_root,read_json(p)['result'])) for p in (run_root/'commits').glob('*.json')]
    if any(r.get('fixture') for r in results):raise ValueError('Fixture commits cannot become server exports')
    rows,seed_rows,summary=tmc_views(results)
    csv_file(out/'TMC_EPISODES.csv',rows);csv_file(out/'TMC_BY_SEED.csv',seed_rows);csv_file(out/'TMC_SUMMARY.csv',summary)
    attempts=[]
    for p in (run_root/'attempts').glob('*/*/attempt.json'):attempts.append(read_json(p))
    csv_file(out/'Attempts.csv',[{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in attempts])
    obs=[r for r in results if r['task']['suite']=='obs_rial' and r['task']['phase']=='evaluate']
    if obs or any(t.get('suite')=='obs_rial' for t in __import__('launcher.common',fromlist=['read_jsonl']).read_jsonl(run_root/'tasks.jsonl')):
        from suites.obs_rial.export import export_results
        export_results(obs,out,history_root=ROOT/'historical_imports')
    try:
        import openpyxl
        book=openpyxl.Workbook();book.remove(book.active)
        for path in out.glob('*.csv'):
            sheet=book.create_sheet(path.stem[:31])
            with path.open(encoding='utf-8-sig',newline='') as f:
                for row in csv.reader(f):sheet.append(row)
            sheet.freeze_panes='A2'
        book.save(out/'SERVER_RESULTS.xlsx')
    except ImportError:
        atomic_json(out/'XLSX_STATUS.json',dict(status='DEPENDENCY_MISSING',required='openpyxl; CSV export retained'))
    atomic_json(out/'EXPORT_RECEIPT.json',dict(created_utc=now(),unique_commits=len(results),attempts=len(attempts),
        source_run=run_root.name,historical_does_not_count_as_new=True,linux_data_only=True))
    return out
