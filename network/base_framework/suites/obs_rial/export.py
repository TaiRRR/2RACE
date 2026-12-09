import csv
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
import statistics
from xml.sax.saxutils import escape,quoteattr
import zipfile

ROOT=Path(__file__).resolve().parents[2]
ALIASES={'Navigation':'Nav','PredatorPreyOrthogonal':'PP-O','PredatorPreyDiagonal':'PP-D','SmallTrafficJunction':'TJ-S','LargeTrafficJunction':'TJ-L'}
METHODS=('R04_GLOBAL_GEOMETRY_SCOPE','R31_COLD_LIVE_LOGIT_SPREAD_MARGIN')
BASELINES=('JM','JW','CBTS','MMR','ML','NS','VL','ST')

def frequency_bin(rho):
    for lo,hi,label in ((.125,.375,'0.25'),(.375,.625,'0.50'),(.625,.875,'0.75')):
        if lo<rho<hi:return label
    return 'OUT_OF_BIN'

def stats(values):
    values=list(values)
    if any(not math.isfinite(v) for v in values):raise ValueError('Nonfinite exported metric')
    return dict(N=len(values),mean=statistics.mean(values) if values else None,
        sample_SD=statistics.stdev(values) if len(values)>1 else None)

def write_csv(path,rows,fields=None):
    rows=list(rows);fields=fields or list(dict.fromkeys(k for r in rows for k in r)) or ['status']
    with path.open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})

def write_xlsx(path,sheets):
    main='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
    rel='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
    def col(n):
        s=''
        while n:n,r=divmod(n-1,26);s=chr(65+r)+s
        return s
    content=['<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
        '<Default Extension="xml" ContentType="application/xml"/>',
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>']
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED) as archive:
        workbook=[];relations=[]
        for i,(name,rows) in enumerate(sheets,1):
            fields=list(dict.fromkeys(k for r in rows for k in r)) or ['status'];xml=[]
            for rowindex,values in enumerate([dict(zip(fields,fields)),*rows],1):
                cells=[]
                for n,key in enumerate(fields,1):
                    value=values.get(key);style=1 if rowindex==1 or key=='mean' and values.get('bold_best_mean') else 0
                    ref=col(n)+str(rowindex)
                    if value is None:continue
                    if isinstance(value,(dict,list)):value=json.dumps(value,ensure_ascii=False)
                    if isinstance(value,(int,float)) and not isinstance(value,bool):
                        cells.append(f'<c r="{ref}" s="{style}"><v>{value}</v></c>')
                    else:cells.append(f'<c r="{ref}" s="{style}" t="inlineStr"><is><t>{escape(str(value))}</t></is></c>')
                xml.append(f'<row r="{rowindex}">'+''.join(cells)+'</row>')
            archive.writestr(f'xl/worksheets/sheet{i}.xml',f'<worksheet xmlns="{main}"><sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" state="frozen"/></sheetView></sheetViews><sheetData>'+''.join(xml)+'</sheetData></worksheet>')
            workbook.append(f'<sheet name={quoteattr(name[:31])} sheetId="{i}" r:id="r{i}"/>')
            relations.append(f'<Relationship Id="r{i}" Type="{rel}/worksheet" Target="worksheets/sheet{i}.xml"/>')
            content.append(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>')
        archive.writestr('xl/workbook.xml',f'<workbook xmlns="{main}" xmlns:r="{rel}"><sheets>'+''.join(workbook)+'</sheets></workbook>')
        relations.append(f'<Relationship Id="styles" Type="{rel}/styles" Target="styles.xml"/>')
        archive.writestr('xl/_rels/workbook.xml.rels','<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'+''.join(relations)+'</Relationships>')
        archive.writestr('_rels/.rels',f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="r1" Type="{rel}/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        archive.writestr('xl/styles.xml',f'<styleSheet xmlns="{main}"><fonts count="2"><font><sz val="11"/><name val="Calibri"/></font><font><b/><sz val="11"/><name val="Calibri"/></font></fonts><fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill></fills><borders count="1"><border/></borders><cellStyleXfs count="1"><xf/></cellStyleXfs><cellXfs count="2"><xf fontId="0" fillId="0" borderId="0" xfId="0"/><xf fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/></cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>')
        archive.writestr('[Content_Types].xml','<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'+''.join(content)+'</Types>')

def canonical(results):
    rows=[];seen=set()
    for result in results:
        task=result['task']
        if task.get('suite')!='obs_rial' or task.get('phase')!='evaluate':continue
        if result.get('fixture') or not result.get('physical_episode_completed'):raise ValueError('Only actual completed physical episodes can be table rows')
        identity=tuple(task[k] for k in ('system','environment','model_id','method','q','episode_index'))
        if identity in seen:raise ValueError('Duplicate scientific episode identity')
        seen.add(identity)
        if task['method'] not in METHODS or task['q'] not in (.2,.5,.8) or not 0<=task['episode_index']<250:raise ValueError('Unknown formal task')
        T=result['steps_count'];A=result['attacked_steps'];changed=result['action_changed']
        if not 0<=changed<=A<=T or T<=0:raise ValueError('Invalid true trigger/action counters')
        row={k:task[k] for k in ('task_id','system','model_id','method','q','episode_index','initial_id','config_id')}
        row.update(environment=ALIASES[task['environment']],team_return=result['team_return'],task_count=result['metrics']['task_count'],
            steps=T,attacked_steps=A,action_changed=changed,action_change_ratio=changed/A if A else None,rho=A/T,
            population=frequency_bin(A/T),message_action_change_rate=result.get('message_action_change_rate'),
            joint_action_change_rate=result.get('joint_action_change_rate'),source='NEW_SERVER_FORMAL250',
            historical_pairing='HISTORICAL_UNPAIRED',costs=result.get('costs'),elapsed_seconds=result.get('elapsed_seconds'))
        row.update(native_task_metrics=result['metrics'],mechanism=result.get('mechanism'))
        for k in ('team_return','task_count','rho'):
            if not math.isfinite(row[k]):raise ValueError('Nonfinite actual episode data')
        rows.append(row)
    return rows

def grouped(rows):
    groups=defaultdict(list)
    for r in rows:
        for model in (r['model_id'],'ALL_MODELS'):
            for q in (str(r['q']),'POOLED_0.2_0.5_0.8'):
                for population in (r['population'],'ALL_Q'):
                    key=(r['system'],r['environment'],model,r['method'],q,population)
                    groups[key].append(r)
    output=[]
    for key,values in sorted(groups.items()):
        base=dict(zip(('system','environment','model_id','algorithm','q_scope','population'),key))
        base.update(source='NEW_SERVER_FORMAL250',pairing='NEW_INTERNAL_PLAN_ONLY',episode_N=len(values),
            q_counts=dict(Counter(str(v['q']) for v in values)),model_counts=dict(Counter(v['model_id'] for v in values)),
            unique_initials=len({(v['model_id'],v['initial_id']) for v in values}),mean_attack_rate=statistics.mean(v['rho'] for v in values),
            zero_attack_N=sum(v['attacked_steps']==0 for v in values),out_of_bin_N=sum(v['population']=='OUT_OF_BIN' for v in values))
        for field,metric in (('team_return','reward'),('action_change_ratio','action_change_ratio'),('task_count','task_count')):
            stat=stats(v[field] for v in values if v[field] is not None)
            output.append(dict(base,metric=metric,**stat,attack_better='HIGHER' if metric=='action_change_ratio' or (metric=='task_count' and key[1].startswith('TJ')) else 'LOWER'))
    return output

def configuration_completion(rows):
    by=defaultdict(set)
    for row in rows:by[row['config_id']].add(row['episode_index'])
    configs=json.loads((ROOT/'manifests/OBS_CONFIGURATIONS.json').read_text(encoding='utf-8'))
    return [dict(config_id=c['config_id'],system=c['system'],environment=c['alias'],model_id=c['model_id'],method=c['method'],q=c['q'],
        actual_N=len(by[c['config_id']]),planned_N=250,status='COMPLETE_250' if by[c['config_id']]==set(range(250)) else 'INCOMPLETE') for c in configs]

def history(history_root=None):
    paths=[Path(history_root)/'workbook_statistics.json'] if history_root else []
    paths.append(ROOT/'resources/obs_rial/legacy/workbook_statistics.json')
    path=next((p for p in paths if p.is_file()),None)
    rows=json.loads(path.read_text(encoding='utf-8')) if path else []

    return [dict(r,source='HISTORICAL_Q058',attack_better='HIGHER' if r['metric']=='action_change_ratio' or (r['metric']=='task_count' and r['environment'].startswith('TJ')) else 'LOWER') for r in rows]

def attach_bold(rows):
    groups=defaultdict(list)
    for row in rows:
        row['bold_best_mean']=False
        if row.get('N',0)>0 and row.get('mean') is not None and row['algorithm']!='CLEAN':
            groups[tuple(row.get(k) for k in ('source','system','environment','model_id','q_scope','population','metric'))].append(row)
    for values in groups.values():
        best=(max if values[0]['attack_better']=='HIGHER' else min)(v['mean'] for v in values)
        for row in values:row['bold_best_mean']=row['mean']==best
    return rows

def cells30(new,historical,completion):
    output=[]
    for method in METHODS:
        for system in ('OBS','RIAL'):
            for environment in ALIASES.values():
                complete=all(c['status']=='COMPLETE_250' for c in completion if (c['system'],c['environment'],c['method'])==(system,environment,method))
                for population in ('0.25','0.50','0.75'):
                    common=dict(system=system,environment=environment,population=population,model_id='ALL_MODELS',q_scope='POOLED_0.2_0.5_0.8',metric='reward')
                    def select(rows,algorithm):return [r for r in rows if all(r.get(k)==v for k,v in common.items()) and r['algorithm']==algorithm]
                    candidate=select(new,method);baseline={m:select(historical,m) for m in BASELINES}
                    missing=[m for m,rs in baseline.items() if len(rs)!=1 or rs[0]['N']<=0 or rs[0]['mean'] is None]
                    support=candidate[0]['N'] if len(candidate)==1 else 0
                    if not complete:status='INCOMPLETE_FORMAL_BLOCK'
                    elif missing or support==0:status='UNSUPPORTED'
                    else:status='WIN_ALL_EIGHT' if all(candidate[0]['mean']<baseline[m][0]['mean'] for m in BASELINES) else 'NOT_WIN_ALL_EIGHT'
                    output.append(dict(system=system,environment=environment,method=method,bin=population,status=status,N=support,
                        mean=candidate[0]['mean'] if support else None,missing_baselines=missing,
                        baseline_N={m:rs[0]['N'] if len(rs)==1 else None for m,rs in baseline.items()},
                        comparison='DESCRIPTIVE_HISTORICAL_UNPAIRED_NOT_STOPPING_RULE',formal_complete=complete))
    return output

def initial_evidence(result,out):
    if '_initial_identity' in result:return result['_initial_identity']
    run_root=Path(out).parent.parent
    commit=run_root/'commits'/(result['task']['task_id']+'.json')
    if not commit.is_file():return None
    record=json.loads(commit.read_text(encoding='utf-8'));relative=Path(record['result'])
    if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe committed identity pointer')
    path=run_root/relative.parent/result['initial_identity']
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None

def paired(results,out):
    groups=defaultdict(dict);output=[]
    for r in results:
        t=r['task']
        if t.get('method') not in METHODS or t.get('phase')!='evaluate':continue
        key=tuple(t[k] for k in ('system','environment','model_id','q','episode_index','initial_id'))
        groups[key][t['method']]=r
    for key,values in sorted(groups.items()):
        row=dict(zip(('system','environment','model_id','q','episode_index','initial_id'),key));row['delta_R31_minus_R04']=None
        if len(values)!=2:row['status']='PAIR_MISSING'
        else:
            left,right=(values[m] for m in METHODS);a=initial_evidence(left,out);b=initial_evidence(right,out)
            if a is None or b is None:row['status']='INITIAL_STATE_PROOF_MISSING'
            elif a!=b or left['random_plan']!=right['random_plan']:row['status']='INITIAL_OR_RANDOM_PLAN_MISMATCH'
            else:row.update(status='PAIRED_ACTUAL_INITIAL_AND_REGISTERED_STREAMS',delta_R31_minus_R04=right['team_return']-left['team_return'])
        output.append(row)
    return output

def export_results(results,out,history_root=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=canonical(results);new=grouped(rows);old=history(history_root);completion=configuration_completion(rows)
    combined=attach_bold(new+old)
    sheets=[]
    for system,offset in (('OBS',0),('RIAL',3)):
        for metric,index in (('reward',1),('action_change_ratio',2),('task_count',3)):
            name=f'Table{offset+index}_{system}_{metric}';selected=[r for r in combined if r['system']==system and r['metric']==metric]
            write_csv(out/(name+'.csv'),selected);sheets.append((name,selected))
    write_xlsx(out/'OBS_RIAL_TABLES_1_TO_6.xlsx',sheets)
    write_csv(out/'OBS_RIAL_EPISODES.csv',rows);write_csv(out/'OBS_RIAL_CONFIG_COMPLETION.csv',completion)
    write_csv(out/'OBS_RIAL_30_CELLS_PER_METHOD.csv',cells30(new,old,completion))
    write_csv(out/'OBS_RIAL_NEW_PAIRED.csv',paired(results,out))
    write_csv(out/'OBS_RIAL_MATCHED_Q020.csv',[r for r in combined if r['q_scope']=='0.2'])
    write_csv(out/'OBS_RIAL_BY_Q.csv',[r for r in combined if r['q_scope'] in ('0.2','0.5','0.8')])
    write_csv(out/'OBS_RIAL_REWARD_BINS.csv',[r for r in combined if r['metric']=='reward' and r['population'] in ('0.25','0.50','0.75')])
    write_csv(out/'OBS_RIAL_BY_MODEL.csv',[r for r in combined if r['model_id']!='ALL_MODELS'])
    write_csv(out/'OBS_RIAL_ALL_EPISODE_SENSITIVITY.csv',[r for r in combined if r['population'] in ('ALL_Q','ALL')])
    write_csv(out/'OBS_RIAL_COSTS.csv',[{k:r[k] for k in ('task_id','system','environment','method','q','model_id','costs','elapsed_seconds')} for r in rows])
    write_csv(out/'OBS_RIAL_SOURCES.csv',[r for r in old])
    legacy=ROOT/'resources/obs_rial/legacy'
    extra=legacy/'aggregates.json'
    write_csv(out/'OBS_RIAL_OTHER_HISTORICAL_AGGREGATES.csv',json.loads(extra.read_text(encoding='utf-8')) if extra.is_file() else [])
    raw=[]
    for path in (legacy/'bound_episodes').glob('*.json'):raw.extend(json.loads(path.read_text(encoding='utf-8')))
    write_csv(out/'OBS_RIAL_IMPORTED_RAW_EPISODES.csv',raw)
    receipt=dict(status='EXPORTED_ACTUAL_COMMITTED_ROWS',new_episode_rows=len(rows),historical_aggregate_rows=len(old),
        complete_configurations=sum(r['status']=='COMPLETE_250' for r in completion),planned_configurations=180,
        planned_episodes=45000,new_initial_plan='INTERNAL_R04_R31_PAIRING_ONLY',historical_pairing='HISTORICAL_UNPAIRED',
        action_denominator='A=triggered attacked steps; A=0 action ratio NA retained, not zero-imputed',
        bins='STRICT .125<rho<.375, .375<rho<.625, .625<rho<.875; all boundary/outside episodes retained',
        spread='Pooled individual-episode sample SD; never model SD or standard error',
        clean_harm='NO_PAIRED_HARM_WITH_HISTORICAL_CLEAN',bold='Best valid mean within identical source/version stratum only',
        xlsx='OBS_RIAL_TABLES_1_TO_6.xlsx contains numeric cells and real bold eligible means; parent may additionally combine CSV views',
        native_episodes_started_by_export=0)
    (out/'OBS_RIAL_EXPORT_RECEIPT.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    return receipt
