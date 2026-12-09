from pathlib import Path
from collections import Counter,defaultdict
import json,math,re,statistics,zipfile
import openpyxl

import os
ROOT=Path(os.environ.get('TWORACE_WORK_ROOT', '.')).resolve()
UPLOAD=Path(os.environ.get('TWORACE_INPUT_DIR', str(ROOT/'exports')))
OUT=Path(os.environ.get('TWORACE_WORK_DIR', str(ROOT/'results_work')))
ORIGINAL='2RACE_NAV_PP_TJ_Summary.xlsx'
SUPPLEMENT='2RACE_OBS_VL_SUPPLEMENT_RESULTS.zip'
BINS=(.25,.5,.75)
ALGORITHMS=['JM','JW','CBTS','MMR','ML','NS','VL','ST','2RACE']
METRICS={1:'reward',2:'action_change_ratio',3:'task_count',4:'reward',5:'action_change_ratio',6:'task_count'}
ENVS=['Nav','PP-O','PP-D','TJ-S','TJ-L']

def numeric(v):
    return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)

def bin_of(a,t):
    for b,lo,hi in zip(BINS,(1,3,5),(3,5,7)):
        if lo*t<8*a<hi*t:return b
    return None

def main():
    OUT.mkdir(exist_ok=True)
    workbook=openpyxl.load_workbook(UPLOAD/ORIGINAL,data_only=True,read_only=True)
    source_rows=list(workbook['结果对比'].values)
    tables={}
    for index,row in enumerate(source_rows):
        if not isinstance(row[0],str):continue
        match=re.match(r'Table (\d+)\s+(OBS|RIAL).*\|\s+(\S+)',row[0])
        if not match:continue
        ti,system,env=int(match[1]),match[2],match[3]
        table=tables.setdefault(ti,{'table_id':ti,'name':f'Table {ti}','system':system,'metric':METRICS[ti],'bins':list(BINS),'blocks':[]})
        direction='higher' if METRICS[ti]=='action_change_ratio' or METRICS[ti]=='task_count' and env.startswith('TJ') else 'lower'
        clean=source_rows[index+1]
        block={'environment':env,'title':row[0],'direction':direction,'clean':{'mean':clean[1] if numeric(clean[1]) else None,'sd':clean[2] if numeric(clean[2]) else None,'n':clean[3] if numeric(clean[3]) else None,'source_row':index+2},'rows':[]}
        for j,original in enumerate(source_rows[index+3:index+12],index+4):
            alg=original[0]
            assert alg in ALGORITHMS,(index,alg)
            record={'algorithm':alg,'label':'2RACE (2RACE)' if alg=='2RACE' else alg,'cells':[]}
            for k,b in enumerate(BINS):
                start=1+4*k
                m,s,n=original[start:start+3]
                status='AVAILABLE' if numeric(m) and numeric(n) and n>0 else ('EMPTY_BIN' if str(m)=='空箱' and n==0 else str(m))
                record['cells'].append({'bin':b,'mean':m if numeric(m) else None,'sd':s if numeric(s) else None,'n':n if numeric(n) else None,'status':status,'source_file':ORIGINAL,'source_sheet':'结果对比','source_row':j,'source_columns':[start+1,start+2,start+3],'aggregation':'POOLED_EPISODE_SUMMARY_FROM_SOURCE','rank':None,'best':False})
            block['rows'].append(record)
        table['blocks'].append(block)
    assert len(tables)==6 and all(len(t['blocks'])==5 for t in tables.values())
    raw=[]
    with zipfile.ZipFile(UPLOAD/SUPPLEMENT) as archive:
        for name in archive.namelist():
            if name.startswith('results/2RACESUPP__OBS__') and name.endswith('.json'):
                record=json.loads(archive.read(name))
                assert record['status']=='COMPLETE' and record['physical_tail_complete']
                assert record['method']=='VL' and record['scope']=='OBS_TJ_BASELINES'
                a,t=record['attacked_step'],record['steps_count']
                assert a<=t and a>=0 and t>0
                assert abs(record['rho']-a/t)<1e-12
                assert abs(record['action_change_ratio']-record['action_changed']/t)<1e-12
                raw.append({'task_id':record['task_id'],'environment':record['task']['alias'],'model_id':record['task']['model_id'],'q':record['q'],'attacked_step':a,'steps':t,'bin':bin_of(a,t),'reward':record['team_return'],'action_change_ratio':record['action_changed']/a if a else None,'stored_action_change_per_environment_step':record['action_change_ratio'],'action_changed':record['action_changed'],'task_count':record['metrics']['task_count'],'source_file':SUPPLEMENT+'!'+name})
    assert len(raw)==4500 and len({r['task_id'] for r in raw})==4500
    groups=defaultdict(list)
    for r in raw:groups[r['environment'],r['bin']].append(r)
    updates=[]
    for ti in (1,2,3):
        for block in tables[ti]['blocks']:
            if not block['environment'].startswith('TJ'):continue
            vl=next(r for r in block['rows'] if r['algorithm']=='VL')
            for cell in vl['cells']:
                assert cell['mean'] is None
                sample=groups[block['environment'],cell['bin']]
                values=[r[METRICS[ti]] for r in sample if numeric(r[METRICS[ti]])]
                update={'table_id':ti,'system':'OBS','environment':block['environment'],'algorithm':'VL','metric':METRICS[ti],'bin':cell['bin'],'mean':statistics.fmean(values) if values else None,'sd':statistics.stdev(values) if len(values)>1 else None,'n':len(values),'model_counts':dict(Counter(r['model_id'] for r in sample)),'q_counts':dict(Counter(str(r['q']) for r in sample))}
                cell.update(mean=update['mean'],sd=update['sd'],n=len(values),status='AVAILABLE' if values else '空箱',source_file=SUPPLEMENT+'!results/2RACESUPP__OBS__'+block['environment']+'__*__VL__q*-e*.json',source_sheet=None,source_row=None,source_columns=None,aggregation='POOL_Q_0.2_0.5_0.8_AND_THREE_MODELS_THEN_ACTUAL_RATE_BIN',model_counts=update['model_counts'],q_counts=update['q_counts'])
                updates.append(update)
    missing=[]
    empty_bins=[]
    winners=[]
    for ti,table in tables.items():
        for block in table['blocks']:
            for bi,b in enumerate(BINS):
                available=[(row,row['cells'][bi]) for row in block['rows'] if row['cells'][bi]['mean'] is not None and row['cells'][bi]['n']>0]
                unique=[]
                for value in sorted([c['mean'] for r,c in available],reverse=block['direction']=='higher'):
                    if not unique or not math.isclose(value,unique[-1],rel_tol=1e-12,abs_tol=1e-12):unique.append(value)
                for row,cell in available:
                    cell['rank']=next(i+1 for i,v in enumerate(unique) if math.isclose(v,cell['mean'],rel_tol=1e-12,abs_tol=1e-12))
                    cell['best']=cell['rank']==1
                best=[row['algorithm'] for row,cell in available if cell['best']]
                two_race=next(row['cells'][bi] for row in block['rows'] if row['algorithm']=='2RACE')
                winners.append({'table_id':ti,'system':table['system'],'metric':table['metric'],'environment':block['environment'],'bin':b,'direction':block['direction'],'best_algorithms':best,'best_mean':unique[0] if unique else None,'available_algorithms':len(available),'2race_available':two_race['mean'] is not None,'2race_best':'2RACE' in best,'2race_tied_best':'2RACE' in best and len(best)>1})
            for row in block['rows']:
                for cell in row['cells']:
                    if cell['mean'] is None:
                        missing_record={'table_id':ti,'system':table['system'],'metric':table['metric'],'environment':block['environment'],'algorithm':row['algorithm'],'bin':cell['bin'],'status':cell['status']}
                        (empty_bins if cell['status']=='EMPTY_BIN' else missing).append(missing_record)
    wins=[]
    for ti,table in tables.items():
        records=[r for r in winners if r['table_id']==ti]
        evaluable=[r for r in records if r['2race_available']]
        complete=[r for r in evaluable if r['available_algorithms']==9]
        wins.append({'table_id':ti,'system':table['system'],'metric':table['metric'],'2race_wins':sum(r['2race_best'] for r in evaluable),'2race_ties':sum(r['2race_tied_best'] for r in evaluable),'2race_evaluable':len(evaluable),'planned':15,'all_opponents_present_wins':sum(r['2race_best'] for r in complete),'all_opponents_present_evaluable':len(complete)})
    notes=[
        'RQ1 retains the attached original pooled-episode mean, sample SD and N for all existing cells.',
        '4500 new OBS TJ VL episodes supply the previously missing 18 table/bin cells; no old aggregate is counted twice.',
        'The raw supplementary VL action_change_ratio field uses action_changed/steps_count. For consistency with original Tables2/5, new table cells use per-episode action_changed/attacked_step, then average episodes in each actual-rate bin.',
        'The ablation FULL runs use a new evaluation namespace and only q=.5; they remain RQ4/RQ5 data and are not merged into original RQ1.',
        'The supplied 2RACE_NETWORK supplement contains no additional 2RACE OBS/RIAL task-count episodes.',
        'The small ablation ZIP contains only CSV exports; its EPISODES has no task_count or final task metrics and contains no trajectories.',
        'RIAL TJ-L MMR q=.8 ALL means overlap model-level rows and cannot reconstruct a per-episode actual-rate bin.',
        'For Tables3/6, available baseline cells are ranked even when 2RACE is missing; 2RACE absent cells do not enter its win denominator.',
        'Best is based on full precision mean; all tied best algorithms are marked. CLEAN is excluded.'
    ]
    result={'schema':'RQ1_TABLES_V1','source_workbook':ORIGINAL,'source_sheet':'结果对比','tables':[tables[i] for i in range(1,7)],'updates':updates,'missing':missing,'empty_bins':empty_bins,'winning_cells':winners,'2race_summary':wins,'notes':notes,'new_vl_scope':{'episodes':len(raw),'configurations':dict(Counter(r['environment']+'|'+r['model_id']+'|q'+str(r['q']) for r in raw)),'by_bin':dict(Counter(r['environment']+'|'+str(r['bin']) for r in raw))}}
    (OUT/'rq1_analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    (OUT/'rq1_vl_raw.json').write_text(json.dumps(raw,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps({'updates':updates,'missing_count':len(missing),'missing_groups':dict(Counter(r['system']+'|'+r['algorithm']+'|'+r['metric'] for r in missing)),'wins':wins},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
