import argparse
import csv
import json
import math
from pathlib import Path,PurePosixPath
import shutil
import xml.etree.ElementTree as ET
import zipfile

ROOT=Path(__file__).resolve().parents[2]
BASELINES=('JM','JW','CBTS','MMR','ML','NS','VL','ST')
METHODS=BASELINES+('V12','V12_BASELINE','V05','V05_REFERENCE','V05_TARGET_MARGIN','CLEAN')
NS={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}

def xlsx_rows(path):
    with zipfile.ZipFile(path) as z:
        strings=[]
        if 'xl/sharedStrings.xml' in z.namelist():
            strings=[''.join(n.itertext()) for n in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        rels={n.attrib['Id']:n.attrib['Target'] for n in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
        for sheet in ET.fromstring(z.read('xl/workbook.xml')).find('m:sheets',NS):
            rid=sheet.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id']
            target=rels[rid];target=target.lstrip('/') if target.startswith('/') else 'xl/'+target
            for row in ET.fromstring(z.read(target)).find('m:sheetData',NS):
                values={}
                for cell in row:
                    v=cell.find('m:v',NS);text=v.text if v is not None else None
                    if cell.get('t')=='s':text=strings[int(text)] if text is not None else None
                    if cell.get('t')=='inlineStr':text=''.join(cell.find('m:is',NS).itertext())
                    values[cell.attrib['r']]=text
                yield dict(sheet=sheet.attrib['name'],row=int(row.attrib['r']),cells=values)

def write_once(path,data):
    text=json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=data:raise ValueError('Historical import differs; existing preserved: '+str(path))
    if not path.exists():path.write_text(text,encoding='utf-8')

def workbook_statistics(rows,source):
    output=[]
    def numeric(value):
        if value in (None,'','NA','N/A'):return None
        value=float(value)
        if not math.isfinite(value):raise ValueError('Nonfinite historical statistic')
        return value
    for item in rows:
        if item['sheet']!='Q058_Stats' or item['row']<=3:continue
        c={k.rstrip('0123456789'):v for k,v in item['cells'].items()}
        if c.get('E') not in METHODS:continue
        output.append(dict(system=c['B'],environment=c['C'],model_id=c['D'],algorithm=c['E'],view=c['A'],
            q_scope=c['F'],population=c['G'],N=int(numeric(c['H']) or 0),mean=numeric(c['I']),sample_SD=numeric(c['J']),
            episode_N=int(numeric(c['K']) or 0),unique_initials=numeric(c['L']),mean_attack_rate=numeric(c['M']),
            metric=c['Z'],source_file=source,source_sheet=item['sheet'],source_row=item['row'],
            upstream_source=c['AA'],source_location=c['AB'],pairing='HISTORICAL_UNPAIRED',raw_episode_rows_available=False,
            q_counts={q:int(numeric(c[col]) or 0) for q,col in zip(('.2','.5','.8'),('O','P','Q'))},
            model_counts={m:int(numeric(c[col]) or 0) for m,col in zip(('model_0','model_1','model_2'),('R','S','T'))}))
    return output

def bind_q058_episodes(rows,source):
    required={'system','environment','model_id','algorithm','q_key','episode_index','initial_id','task_id',
              'reward','steps','attacked_steps','env_changed','action_change_ratio','task_count','origin','model_path'}
    if not rows or not required.issubset(rows[0]):return None
    parsed=[];seen=set()
    for raw in rows:
        if raw['algorithm'] not in METHODS:continue
        row=dict(raw)
        for key in ('episode_index','steps','attacked_steps','env_changed'):row[key]=int(raw[key])
        for key in ('reward','task_count'):
            row[key]=float(raw[key])
            if not math.isfinite(row[key]):raise ValueError('Nonfinite original raw episode')
        row['q_key']=float(raw['q_key']) if raw['q_key'] not in ('','None','null') else None
        A,T=row['attacked_steps'],row['steps']
        if not 0<=row['env_changed']<=A<=T or T<=0:raise ValueError('Invalid original trigger counters')
        ratio=float(raw['action_change_ratio']) if raw['action_change_ratio'] not in ('','None','null') else None
        if A==0 and ratio is not None or A>0 and (ratio is None or not math.isclose(ratio,row['env_changed']/A,rel_tol=0,abs_tol=1e-14)):
            raise ValueError('Original action-change denominator mismatch')
        row['action_change_ratio']=ratio;row['rho']=A/T
        key=tuple(row[k] for k in ('system','environment','model_id','algorithm','q_key','episode_index','origin'))
        if key in seen:raise ValueError('Duplicated original raw episode identity')
        seen.add(key)
        row.update(source_file=source,pairing='HISTORICAL_UNPAIRED',source_schema='Q058_REPORT_FLAT',
                   protocol_pooling='SEPARATE_UNTIL_SOURCE_AND_RESET_PROTOCOL_RECONCILED')
        parsed.append(row)
    return parsed

def import_history(*,legacy_results=None,legacy_root=None,root=ROOT):
    root=Path(root);dest=root/'resources/obs_rial/legacy';records=[];aggregates=[];workbook_stats=[];errors=[]
    paths=[]
    if legacy_results:
        p=Path(legacy_results)
        paths+=list(p.glob('*.xlsx'))+list(p.glob('*.csv'))+list(p.glob('*.json')) if p.is_dir() else [p]
    if legacy_root:
        p=Path(legacy_root)

        paths += [x for x in (p/'BASELINE_SOURCES.json',p/'references/V12_BASELINE.json',p/'references/V05_REFERENCE.json') if x.is_file()]
    for p in sorted(set(paths)):
        try:
            if p.suffix.lower()=='.xlsx':
                rows=list(xlsx_rows(p));target=dest/'workbooks'/(p.stem+'.json')
                write_once(target,dict(source=p.name,rows=rows,raw_episode_rows=False,pairing='HISTORICAL_UNPAIRED'))
                workbook_stats.extend(workbook_statistics(rows,p.name))
                records.append(dict(source=str(p),kind='WORKBOOK_CACHED_VALUES',rows=len(rows),target=target.relative_to(root).as_posix()))
            elif p.suffix.lower()=='.json':
                data=json.loads(p.read_text(encoding='utf-8'))
                if p.name=='BASELINE_SOURCES.json':selected=data
                elif isinstance(data,dict) and 'cells' in data:
                    selected=[dict(c['statistics'][data['candidate']],system=c['system'],environment=c['environment'],
                        bin=c['bin'],algorithm=data['candidate'],source_complete=c.get('complete_final_block',False))
                        for c in data['cells'] if data['candidate'] in c.get('statistics',{})]
                elif isinstance(data,list):selected=data
                else:raise ValueError('Unsupported historical JSON schema; no inferred episodes')
                if not all(isinstance(r,dict) and 'N' in r and 'mean' in r for r in selected):raise ValueError('Only explicit aggregate JSON accepted')
                for r in selected:
                    if r['algorithm'] not in METHODS:raise ValueError('Unknown historical method')
                    if type(r['N']) is not int or r['N']<0 or (r['N']>0 and not math.isfinite(float(r['mean']))):raise ValueError('Invalid aggregate count/value')
                    aggregates.append(dict(r,source_file=p.name,pairing='HISTORICAL_UNPAIRED',raw_episode_rows_available=False,metric='team_return'))
                records.append(dict(source=str(p),kind='AGGREGATES_NOT_EPISODES',rows=len(selected)))
            elif p.suffix.lower()=='.csv':
                rows=list(csv.DictReader(p.open(encoding='utf-8-sig',newline='')))

                write_once(dest/'raw_csv'/(p.stem+'.json'),dict(source=p.name,rows=rows,pairing='HISTORICAL_UNPAIRED'))
                bound=bind_q058_episodes(rows,p.name)
                if bound is not None:write_once(dest/'bound_episodes'/(p.stem+'.json'),bound)
                records.append(dict(source=str(p),kind='RAW_Q058_EPISODES_BOUND_UNPAIRED' if bound is not None else 'RAW_CSV_PRESERVED_REQUIRES_SCHEMA_BINDING',rows=len(bound) if bound is not None else len(rows)))
        except Exception as exc:errors.append(dict(source=str(p),error=repr(exc)))

    old=dest/'aggregates.json'
    prior=json.loads(old.read_text(encoding='utf-8')) if old.is_file() else []
    merged={}
    for row in prior+aggregates:
        key=tuple(row.get(k) for k in ('system','environment','algorithm','bin','source_file'))
        if key in merged and merged[key]!=row:raise ValueError('Conflicting immutable historical aggregate')
        merged[key]=row
    rows=list(merged.values());dest.mkdir(parents=True,exist_ok=True)
    old.write_text(json.dumps(rows,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    for r in workbook_stats:
        if r['N']==0 and (r['mean'] is not None or r['sample_SD'] is not None):raise ValueError('Zero-N source must stay NA')
    if workbook_stats:write_once(dest/'workbook_statistics.json',workbook_stats)
    bound_files=list((dest/'bound_episodes').glob('*.json')) if (dest/'bound_episodes').exists() else []
    report=dict(status='IMPORTED_HISTORICAL_UNPAIRED' if records and not errors else 'PARTIAL_HISTORICAL_IMPORT',
        records=records,errors=errors,aggregate_rows=len(rows),workbook_statistic_rows=len(workbook_stats),
        raw_canonical_episode_rows=sum(len(json.loads(p.read_text(encoding='utf-8'))) for p in bound_files),
        clean_fill_enabled=False,clean_fill_requires_explicit_authorization=True,
        limitations=['Aggregate N is actual source N, never 250 fabricated episodes.',
          'Workbook cells are preserved verbatim with cached values and location; formulas are not rerun.',
          'No exact old initial/future RNG state is claimed. New formal plan is unpaired with historical data.'])
    (root/'manifests/OBS_LEGACY_IMPORT_REPORT.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--legacy-results',type=Path);p.add_argument('--legacy-root',type=Path)
    a=p.parse_args();print(json.dumps(import_history(legacy_results=a.legacy_results,legacy_root=a.legacy_root),ensure_ascii=False))
