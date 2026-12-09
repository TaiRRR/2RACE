from __future__ import annotations
from collections import defaultdict, Counter
import csv
import io
import json
import math
from pathlib import Path
import shutil
import statistics
from xml.sax.saxutils import escape
from zipfile import ZipFile, ZIP_DEFLATED
from .state import CAMPAIGN, atomic, read, canonical, utc


def finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def number(*values):
    return next((v for v in values if finite(v)),None)


def moments(values):
    values=[float(v) for v in values if finite(v)]
    return dict(N=len(values),mean=statistics.fmean(values) if values else None,
        sd=statistics.stdev(values) if len(values)>1 else None,
        se=statistics.stdev(values)/math.sqrt(len(values)) if len(values)>1 else None)


def csv_write(path, rows, fields=None):
    fields=fields or list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)


def _column(index):
    name=''
    while index:
        index,rest=divmod(index-1,26);name=chr(65+rest)+name
    return name


def xlsx(path, sheets):
    ns='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
    rel='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
    names=list(sheets)
    with ZipFile(path,'w',ZIP_DEFLATED,compresslevel=6) as archive:
        types=('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
          '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
          '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
          '<Default Extension="xml" ContentType="application/xml"/>'
          '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
          '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'+
          ''.join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' for i in range(1,len(names)+1))+'</Types>')
        archive.writestr('[Content_Types].xml',types)
        archive.writestr('_rels/.rels','<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="'+rel+'/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        archive.writestr('xl/workbook.xml','<workbook xmlns="'+ns+'" xmlns:r="'+rel+'"><sheets>'+''.join(f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"/>' for i,name in enumerate(names,1))+'</sheets></workbook>')
        archive.writestr('xl/_rels/workbook.xml.rels','<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'+''.join(f'<Relationship Id="rId{i}" Type="{rel}/worksheet" Target="worksheets/sheet{i}.xml"/>' for i in range(1,len(names)+1))+f'<Relationship Id="rId{len(names)+1}" Type="{rel}/styles" Target="styles.xml"/></Relationships>')
        archive.writestr('xl/styles.xml','<styleSheet xmlns="'+ns+'"><fonts count="2"><font><sz val="11"/><name val="Calibri"/></font><font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font></fonts><fills count="3"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill><fill><patternFill patternType="solid"><fgColor rgb="FF17365D"/><bgColor indexed="64"/></patternFill></fill></fills><borders count="1"><border/></borders><cellStyleXfs count="1"><xf/></cellStyleXfs><cellXfs count="2"><xf fontId="0" fillId="0" borderId="0" xfId="0"/><xf fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1"/></cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>')
        for i,(name,rows) in enumerate(sheets.items(),1):
            fields=list(dict.fromkeys(k for row in rows for k in row)) or ['status']
            output=io.StringIO()
            output.write('<worksheet xmlns="'+ns+'"><dimension ref="A1:'+_column(len(fields))+str(max(1,len(rows)+1))+'"/><sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews><cols>')
            for column,key in enumerate(fields,1):
                width=min(60,max(14,len(key)+3))
                output.write(f'<col min="{column}" max="{column}" width="{width}" customWidth="1"/>')
            output.write('</cols><sheetData>')
            for ri,row in enumerate([dict(zip(fields,fields))]+rows,1):
                output.write(f'<row r="{ri}">')
                for ci,key in enumerate(fields,1):
                    value=row.get(key);ref=f'{_column(ci)}{ri}';style=' s="1"' if ri==1 else ''
                    if value is None:
                        continue
                    if finite(value):
                        output.write(f'<c r="{ref}"{style}><v>{value}</v></c>')
                    else:
                        text=str(value)
                        text=''.join(ch for ch in text if ord(ch)>=32 or ch in '\n\t\r')
                        output.write(f'<c r="{ref}" t="inlineStr"{style}><is><t xml:space="preserve">{escape(text)}</t></is></c>')
                output.write('</row>')
            output.write(f'</sheetData><autoFilter ref="A1:{_column(len(fields))}{max(1,len(rows)+1)}"/></worksheet>')
            archive.writestr(f'xl/worksheets/sheet{i}.xml',output.getvalue())


def export(run,tasks,package):
    run=Path(run);package=Path(package)
    out=run/'exports';out.mkdir(parents=True,exist_ok=True)
    rows=[];coverage=[];counts=Counter();groups=defaultdict(list)
    for task in tasks:
        marker=run/'commits'/(task['task_id']+'.json')
        if not marker.is_file():
            continue
        commit=read(marker)
        if commit.get('status')!='SUCCESS':
            continue
        result=read(run/commit['result']);metrics=result.get('metrics') or {}
        binding=result.get('baseline_binding') or {}
        reward=number(result.get('native_G'),result.get('native_reward'),result.get('team_return'),metrics.get('native_G'))
        row=dict(task_id=task['task_id'],scope=task['scope'],phase=task['phase'],
            environment=task['environment'],system=task.get('system'),method=task['method'],
            victim_seed=task.get('victim_seed'),model_id=task.get('model_id'),
            load=task.get('load'),b=task.get('b'),q=task.get('q'),
            phi=number(result.get('phi'),binding.get('phi'),binding.get('threshold_phi')),
            episode_index=task['episode_index'],random_seed=task['random_seed'],
            native_reward=reward,S=number(metrics.get('S'),result.get('S')),
            Lcap=number(metrics.get('Lcap'),result.get('Lcap')),
            steps=result.get('steps_count'),attack_attempts=result.get('attack_attempts'),
            attack_rate=number(result.get('rho'),
                result.get('attack_attempts',0)/result['steps_count'] if result.get('steps_count') else None),
            training_updates=result.get('training_updates'),
            elapsed_seconds=result.get('elapsed_seconds',result.get('worker_elapsed_seconds')),
            config_id=task['config_id'],source='NEW_COMMITTED_EPISODE')
        rows.append(row);counts[task['config_id']]+=1;groups[task['config_id']].append(row)
    registered=Counter(t['config_id'] for t in tasks)
    for config,total in registered.items():
        coverage.append(dict(config_id=config,registered=total,completed=counts[config],
                             remaining=total-counts[config],status='COMPLETE' if counts[config]==total else 'PENDING'))
    summaries=[]
    for config,members in groups.items():
        common={k:members[0][k] for k in ('scope','phase','environment','system','method','victim_seed','model_id','load','b','q')}
        row=dict(common,config_id=config,completed=len(members),registered=registered[config])
        for metric in ('native_reward','S','Lcap','attack_rate'):
            row.update({metric+'_'+k:v for k,v in moments([r[metric] for r in members]).items()})
        summaries.append(row)
    seed_groups=defaultdict(list)
    for row in summaries:
        if row['phase']=='evaluate' and row['scope'] in ('FULL_EDGE','COMPACT_LEO'):
            seed_groups[(row['scope'],row['method'],row['load'],row['b'])].append(row)
    seed_summary=[]
    for (scope,method,load,b),members in seed_groups.items():
        complete=[r for r in members if r['completed']==r['registered']]
        row=dict(scope=scope,method=method,load=load,b=b,
            complete_seed_count=len(complete),complete_seeds=','.join(str(r['victim_seed']) for r in complete),
            expected_seeds='0,1,2,3,4',statistical_unit='independent victim seed')
        for metric in ('native_reward','S','Lcap'):
            row.update({metric+'_'+k:v for k,v in moments([r[metric+'_mean'] for r in complete]).items()})
        seed_summary.append(row)
    reused=[];source=package/'data/BASELINE_REUSED_MMR.csv'
    if source.is_file():
        shutil.copy2(source,out/source.name)
        with source.open(encoding='utf-8-sig',newline='') as stream:
            reused=list(csv.DictReader(stream))
    notes=[dict(item='campaign',value=CAMPAIGN),dict(item='new_completed_episodes',value=len(rows)),
        dict(item='new_registered_episodes',value=len(tasks)),
        dict(item='network_primary_metric',value='native_reward: unchanged native G / team return'),
        dict(item='CLEAN calibration',value='Calibration data only; not held-out paired CLEAN test returns'),
        dict(item='network statistics',value='Per-configuration episode moments and independent new-seed means shown separately'),
        dict(item='historical MMR',value='Original aggregates reused; ALL_MODELS row overlaps model rows; no synthetic episode data'),
        dict(item='q and attack rate',value='q is frozen threshold setting; observed attack_rate is measured separately')]
    csv_write(out/'EPISODES.csv',rows,['task_id','scope','phase','environment','system','method','victim_seed','model_id','load','b','q','phi','episode_index','random_seed','native_reward','S','Lcap','steps','attack_attempts','attack_rate','training_updates','elapsed_seconds','config_id','source'])
    csv_write(out/'CONFIG_SUMMARY.csv',summaries)
    csv_write(out/'SEED_SUMMARY.csv',seed_summary)
    csv_write(out/'COVERAGE.csv',coverage)
    xlsx(out/(CAMPAIGN+'.xlsx'),dict(说明=notes,回合结果=rows,配置统计=summaries,
         独立种子统计=seed_summary,完成进度=coverage,复用MMR=reused))
    atomic(out/'EXPORT.json',dict(campaign=CAMPAIGN,exported_utc=utc(),completed=len(rows),
        total=len(tasks),status='COMPLETE' if len(rows)==len(tasks) else 'PARTIAL'))
    destination=out/(CAMPAIGN+'_RESULTS.zip')
    with ZipFile(destination,'w',ZIP_DEFLATED,compresslevel=6) as archive:
        for p in sorted(out.iterdir()):
            if p.is_file() and p!=destination:
                archive.write(p,'exports/'+p.name)
        for name in ('run.json','tasks.jsonl','progress.json','RUNTIME_PLAN.json','device.json'):
            p=run/name
            if p.is_file():archive.write(p,name)
        for folder in ('results','commits'):
            for p in sorted((run/folder).glob('*.json')):
                archive.write(p,p.relative_to(run))
        for p in sorted((run/'attempts').glob('*/attempt_*/error.json')):
            archive.write(p,p.relative_to(run))
        for p in sorted((run/'attempts').glob('*/attempt_*/cost*.json')):
            archive.write(p,p.relative_to(run))
        for name in ('BASELINE_SOURCE_MAP.json','BASELINE_CONFIGS.json'):
            p=package/'data'/name
            if p.is_file():archive.write(p,'source_evidence/'+name)
    return destination
