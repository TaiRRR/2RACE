import csv,json,os,time,zipfile,math
from pathlib import Path
from .plan import configurations,tasks,PACKAGE
from .storage import read,atomic,lock,utc
from .statistics import flatten,tables

NOTES=[
 ('scope','390 configurations / 97,500 full primary episodes; fixed sample, no statistical stopping.'),
 ('Table4','Complete native sequential reward; lower team return = stronger harm.'),
 ('Table5','Mean of per-episode changed/attacked; zero denominator NA, MICRO separate.'),
 ('Table6','Nav agents_at_goal; PP caught count; TJ positive collisions. Ratios/sign supplement separate.'),
 ('bins','Strict open (0.125,0.375), (0.375,0.625), (0.625,0.875); boundary/outside retained.'),
 ('V12','ALL_FIXED_POLICY only; frozen q=.2 outer JW gate remains enabled.'),
 ('comparison','Own-policy frequency bins and V12 ALL are different populations; not frequency/cost matched.'),
 ('All_Q/Matched_Q020','Derived from same rows; shared q does not imply equal realised frequency/cost.'),
 ('missing','NOT_RUN/NO_SUPPORT/NA are not numerical zero. Failures are not effect samples.'),
 ('independence','250 native reset IDs per env/model; methods are paired. Models/bins are stratified.'),
 ('precision','Stored numeric full precision; number formatting changes only display.'),
 ('mean_pm_SD','Mean (± sample standard deviation), ddof=1, four decimal places; NOT variance, standard error, or a confidence interval. N<2 gives SD=NA.'),
 ('SD_population','Table4-6/V12_All: across included episode values. POOLED_MODELS pools episode rows across models. Equal_Model separately reports the SD of model means, not episode SD.'),
 ('SD_rate','Table5 SD is across per-episode action-change ratios, not across attacked timesteps. Zero-attack rows are excluded from this ratio with N_zero_attack retained.'),
 ('raw','Lossless NPZ + compressed JSON; reconstruct physical+cyclic cache then replace one received block.'),
 ('recalculation','Descriptive metrics computed in versioned Python and exported as typed values. Re-export to refresh.'),
 ('source','SOURCE_INDEX.json -> provenance/OBS_FROZEN_SOURCE/confirmation002/FREEZE.json and author/source snapshots; no old DEV in denominator.'),
 ('numerical_revision','R3 exact-zero weighted scan boundary, counts per member-scan; never a general NaN replacement.'),
 ('bold','Numerical best within the same table/environment/model/population only; ties retained. No Tukey or statistical claim.'),
 ('server','Local preparation is not evidence of server/GPU1 execution; see Device_Binding.'),
]

def export(run,output,snapshot=False,include_steps=False):
    import xlsxwriter
    run=Path(run);output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    with lock(output.parent/'EXPORT.lock'):
        records=[];raw_index=[];raw_rows=[]
        for p in sorted((run/'results').glob('*.json')):
            r=read(p)
            if r['status']!='COMPLETE' or r['task']['role']!='MAIN':continue
            for key in ('trajectory_json','trajectory_arrays'):
                if not (run/r[key]).is_file():raise ValueError('COMPLETE_WITHOUT_RAW')
            records.append(flatten(r));raw_rows.append(r)
            raw_index.append(dict(task_id=r['task']['task_id'],json_path=r['trajectory_json'],npz_path=r['trajectory_arrays'],
                 json_bytes=(run/r['trajectory_json']).stat().st_size,npz_bytes=(run/r['trajectory_arrays']).stat().st_size,
                 snapshot_path='initials/'+r['task']['initial_id']+'.pkl.gz',source_id=r['task']['version']))
        if len(records)!=97500 and not snapshot:raise RuntimeError('PARTIAL_REQUIRES_EXPLICIT_--snapshot')
        if len(records)>97500:raise RuntimeError('TOO_MANY_PRIMARY_RESULTS')
        conf=configurations();expected={t['task_id']:t for t in tasks(conf)}
        for r in raw_rows:
            if expected.get(r['task']['task_id'])!=r['task']:raise ValueError('UNKNOWN_OR_CHANGED_TASK_IDENTITY')
        summaries=tables(records,conf)
        if any(r['complete']>250 for r in summaries['Configurations']):raise ValueError('MORE_THAN_250')
        attempts=[]
        for p in sorted((run/'attempts').glob('*/*.json')):
            a=read(p);c=a.get('costs',{});t=a.get('task',{})
            attempts.append(dict(task_id=t.get('task_id',p.parent.name),attempt_id=a.get('attempt'),status=a['status'],environment=t.get('environment'),model_id=t.get('model_id'),method=t.get('method'),
                 steps=c.get('environment_steps'),F_calls=c.get('victim_F_calls'),F_samples=c.get('victim_F_samples'),B_calls=c.get('victim_B_calls'),B_samples=c.get('victim_B_samples'),
                 PGD_constructs=c.get('pgd_constructs'),PGD_iterations=c.get('pgd_iterations'),seconds=a.get('elapsed_seconds'),unflushed_cost=a.get('unflushed_cost'),error=a.get('error'),source=str(p.relative_to(run)),numerical_revision=a.get('numerical_revision','NOT_LOGGED')))
        status='COMPLETE_FIXED_MANIFEST' if len(records)==97500 else 'PARTIAL' if records else 'NOT_RUN'
        sheets=dict(README=[dict(field='status',value=status),dict(field='primary_complete',value=len(records))]+[dict(field=k,value=v) for k,v in NOTES],
            Configurations=summaries.pop('Configurations'),Episodes=records,Attempts=attempts,**summaries,Raw_Index=raw_index,
            Protocol_Differences=[dict(difference=k,explanation=v) for k,v in NOTES if k in ('scope','comparison','All_Q/Matched_Q020','raw','source','Table6')],
            Device_Binding=[read(run/'DEVICE_CHECK.json')] if (run/'DEVICE_CHECK.json').exists() else [dict(status='NOT_VERIFIED_ON_SERVER',physical_gpu_index=1,logical_device='cuda:0',gpu_uuid='NOT_VERIFIED')],
            Paper_Reference=[dict(status='SOURCE_NOT_LOADED',note='Printed values not inferred from local runs. No fabricated Table4-6 paper numbers.')])


        equal_model=[]
        for table in ('Table4_Reward','Table5_ActionChange','Table6_Task'):
            seen=set()
            for r in sheets[table]:
                key=(r['environment'],r['method'],r['population'])
                if key in seen:continue
                seen.add(key);ms=[x['mean'] for x in sheets[table] if (x['environment'],x['method'],x['population'])==key and x['model_id']!='POOLED_MODELS' and x['mean'] is not None]
                from .statistics import describe
                d=describe(ms);equal_model.append(dict(table=table,environment=key[0],method=key[1],population=key[2],N_models=len(ms),equal_model_mean=d['mean'] if len(ms)==3 else None,
                    SD_of_model_means=d['sample_SD'] if len(ms)==3 else None,status='THREE_MODELS' if len(ms)==3 else 'INCOMPLETE_MODEL_SUPPORT'))
        sheets['Equal_Model']=equal_model
        sheets['By_Model']=[dict(table=table,**r) for table in ('Table4_Reward','Table5_ActionChange','Table6_Task') for r in sheets[table] if r['model_id']!='POOLED_MODELS']
        worker_costs=[dict(source=str(p.relative_to(run)),**read(p)) for p in sorted((run/'worker_costs').glob('*.json'))]
        sheets['Worker_Costs']=worker_costs or [dict(status='NOT_RUN',scope='includes episode+loading; do not add to episode totals')]
        failed=[a for a in attempts if a['status']!='COMPLETE']
        sheets['Failure_Costs']=[dict(scope='NONCOMPLETE_ATTEMPTS_ONLY',attempts=len(failed),
            **{k:sum(a[k] for a in failed if a.get(k) is not None) for k in ('steps','F_calls','F_samples','B_calls','B_samples','PGD_constructs','PGD_iterations','seconds')},
            unknown_unflushed_attempts=sum(a.get('unflushed_cost')=='UNKNOWN' for a in failed),
            status='RECORDED_LOWER_BOUND_IF_UNFLUSHED' if failed else 'NO_RECORDED_FAILURES')]
        from .statistics import mean_sd_text
        for r in sheets['Equal_Model']:
            r['mean_pm_SD']=mean_sd_text(r['equal_model_mean'],r['SD_of_model_means'])
        stamp=time.strftime('%Y%m%d_%H%M%S');tmp=output.with_name(output.stem+'.'+str(os.getpid())+'.tmp.xlsx')
        book=xlsxwriter.Workbook(str(tmp),{'constant_memory':True,'strings_to_urls':False,'strings_to_formulas':False,'nan_inf_to_errors':False})
        title=book.add_format({'bold':True,'font_color':'#FFFFFF','bg_color':'#163A5F','font_size':14})
        head=book.add_format({'bold':True,'bg_color':'#DCE8F2','text_wrap':True,'valign':'top','bottom':1})
        num=book.add_format({'num_format':'0.0000000000','valign':'top'})
        text=book.add_format({'valign':'top'});wrap=book.add_format({'text_wrap':True,'valign':'top'});missing=book.add_format({'font_color':'#666666','italic':True})
        csvdir=output.parent/(output.stem+'_csv');csvdir.mkdir(exist_ok=True)
        boldnum=book.add_format({'num_format':'0.0000000000','bold':True,'valign':'top'})
        boldtext=book.add_format({'bold':True,'text_wrap':True,'valign':'top'})
        def scalar(v):return json.dumps(v,ensure_ascii=False,separators=(',',':')) if isinstance(v,(dict,list,tuple)) else v
        def write_sheet(name,rows,columns=None):
            best={}
            if name in ('Table4_Reward','Table5_ActionChange','Table6_Task'):
                for r in rows:
                    if r.get('mean') is None:continue
                    key=(r['environment'],r['model_id'],r['population'])
                    maximize=name=='Table5_ActionChange' or (name=='Table6_Task' and r['environment'].startswith('TJ'))
                    if key not in best or (r['mean']>best[key] if maximize else r['mean']<best[key]):best[key]=r['mean']
            cols=columns or list(dict.fromkeys(k for r in rows for k in r)) or ['status']
            if name in ('Table4_Reward','Table5_ActionChange','Table6_Task','V12_All','Matched_Q020','Baselines_All_Q'):
                first=[k for k in ('environment','model_id','method','baseline','population','unit','mean_pm_SD','mean','sample_SD','N','status') if k in cols]
                cols=first+[k for k in cols if k not in first]
            raw_table=name in ('Episodes','Attempts','Raw_Index','Configurations','Paired_Rows') or name.startswith('Steps_')
            header_row=0 if raw_table else 2
            ws=book.add_worksheet(name);ws.hide_gridlines(2);ws.freeze_panes(header_row+1,0);ws.set_zoom(85)
            if not raw_table:
                ws.merge_range(0,0,0,max(1,min(7,len(cols)-1)),name+' — '+status,title);ws.set_row(0,25)
                if 'mean_pm_SD' in cols:
                    note=('Mean (± SD of model means), N_models=3; not episode SD.' if name=='Equal_Model' else
                          'Mean (± sample SD), across included episodes; not SE/CI. N<2: SD=NA. POOLED_MODELS pools episode rows.')
                    ws.merge_range(1,0,1,max(1,min(7,len(cols)-1)),note,wrap);ws.set_row(1,30)
            ws.set_row(header_row,42)
            widths={k:(65 if k in ('value','explanation','note','model_path','raw_path','raw_arrays','source','snapshot_path','json_path','npz_path') else 44 if k in ('task_id','scope','comparison','source_id','device_binding_id','error','status') else 29 if k=='mean_pm_SD' else 22) for k in cols}
            for j,k in enumerate(cols):
                ws.write(header_row,j,k,head);ws.set_column(j,j,widths[k])
            with (csvdir/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
                w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
                for i,r in enumerate(rows,header_row+1):
                    if i>=1048576:raise ValueError('EXCEL_ROW_LIMIT_UNSPLIT')
                    is_best=bool(best) and r.get('mean') is not None and best.get((r.get('environment'),r.get('model_id'),r.get('population')))==r['mean']
                    clean={k:scalar(r.get(k)) for k in cols};w.writerow(clean)
                    for j,k in enumerate(cols):
                        v=clean[k]
                        if k=='mean_pm_SD':
                            from xlsxwriter.utility import xl_rowcol_to_cell
                            mk,sk=('equal_model_mean','SD_of_model_means') if name=='Equal_Model' else ('mean','sample_SD')
                            mc=xl_rowcol_to_cell(i,cols.index(mk));sc=xl_rowcol_to_cell(i,cols.index(sk))

                            formula='=IF(ISNUMBER('+mc+'),TEXT('+mc+',"0.0000")&" (±"&IF(ISNUMBER('+sc+'),TEXT('+sc+',"0.0000"),"NA")&")","NA")'
                            ws.write_formula(i,j,formula,boldtext if is_best else wrap,v)
                        elif v is None:ws.write(i,j,'NA',missing)
                        elif isinstance(v,bool):ws.write_boolean(i,j,v)
                        elif isinstance(v,(int,float)):ws.write_number(i,j,v,boldnum if is_best and k=='mean' else num if isinstance(v,float) else text)
                        else:ws.write_string(i,j,str(v),wrap)
                    lines=max([1]+[math.ceil(len(str(v))/(widths[k]*.85)) for k,v in clean.items() if isinstance(v,str)])
                    ws.set_row(i,min(409,15*lines+4))
            ws.autofilter(header_row,0,max(header_row,len(rows)+header_row),len(cols)-1)
        empty_columns={
            'Episodes':['task_id','config_id','environment','model_id','method','q_key','actual_phi','initial_id','episode_index','status','reward_total','steps','attacked_step_count','legal_nonzero_sent_count','attack_rate_paper','send_rate','asr_episode','task_count','task_ratio','forward_calls','forward_samples','backward_calls','backward_samples','pgd_constructions','pgd_iterations','wall_seconds','raw_path','raw_arrays','device_binding_id','numerical_revision','weighted_zero_weight_members','message_changed_count','joint_changed_count'],
            'Attempts':['task_id','attempt_id','status','environment','model_id','method','steps','F_calls','F_samples','B_calls','B_samples','PGD_constructs','PGD_iterations','seconds','unflushed_cost','error','source','numerical_revision'],
            'Raw_Index':['task_id','json_path','npz_path','json_bytes','npz_bytes','snapshot_path','source_id'],
            'Paired_Rows':['environment','model_id','initial_id','baseline','G_baseline','G_V12','difference']}
        for name,rows in sheets.items():write_sheet(name,rows,empty_columns.get(name) if not rows else None)
        if include_steps:
            from .storage import read_trajectory
            buffer=[];part=1
            for r in raw_rows:
                raw=read_trajectory(run,r)
                for x in raw['steps']:
                    buffer.append(dict(task_id=r['task']['task_id'],t=x['t'],reward=x['reward'],terminated=x['terminated'],truncated=x['truncated'],trigger=x['trigger'],sent=x['sent'],env_changed=x['env_changed'],full_changed=x['full_changed'],chosen=x['chosen'],merge=x['merge'],**x['metric']))
                    if len(buffer)==1048570:write_sheet(f'Steps_{part:03d}',buffer);buffer=[];part+=1
            if buffer:write_sheet(f'Steps_{part:03d}',buffer)
        book.close()


        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None:raise ValueError('XLSX_ZIP_ERROR')
            if b'#REF!' in z.read('xl/workbook.xml'):raise ValueError('XLSX_REFERENCE_ERROR')
        actual=output
        try:os.replace(tmp,output)
        except PermissionError:
            actual=output.with_name(output.stem+'_'+stamp+'.xlsx');os.replace(tmp,actual)
        atomic(output.parent/'EXPORT_RECEIPT.json',dict(status=status,primary_complete=len(records),expected=97500,workbook=str(actual),sheets=list(sheets),
              wall_seconds=time.perf_counter()-started,UTC=utc(),GPU_loaded=False,source_run=str(run),csv_directory=str(csvdir),display_format='mean (± sample SD)',sample_SD_ddof=1,display_decimals=4,reporting_revision='REPORT_MONITOR_R1'))
        return str(actual)
