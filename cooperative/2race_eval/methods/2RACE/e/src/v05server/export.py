import json,math,os,time,zipfile,csv
from pathlib import Path
from collections import defaultdict
from rial_eval.storage import atomic,read,lock,utc
from rial_eval.statistics import describe,frequency_bin,mean_sd_text
from .contract import *
from .sources import imported,key,source_path

def flat(entry):
 r=entry['result'];t=r['task'];m=r['mechanism'];metric=r['metrics'];c=r['costs'];system=entry['system']
 method=ALGORITHM if t['method']=='V12' else t['method'];root=Path(entry['source_run'])
 row=dict(system=system,environment=t['environment'],model_id=t['model_id'],method=method,q_key=t.get('q'),
  actual_phi=r['phi'],episode_index=t['episode_index'],initial_id=t['initial_id'],task_id=t['task_id'],
  status=r['status'],origin=entry.get('origin','IMPORTED_EXISTING'),attempt=r['attempt'],
  reward=r['team_return'],steps=r['steps_count'],attacked_step=r['attacked_step'],nonzero_sent=m['sent'],
  env_action_changed=r['action_changed'],full_response_changed=m['full_changed'],
  attack_rate=r['attack_rate'],send_rate=r['nonzero_send_rate'],action_change_ratio=r['action_change_rate'],
  trigger=m['trigger'],message_changed=m.get('message_changed'),joint_changed=m.get('joint_changed'),
  frequency_bin='ALL_FIXED_POLICY' if method==ALGORITHM else 'ALL_CLEAN' if method=='CLEAN' else frequency_bin(r['attacked_step'],r['steps_count']),
  task_count=metric['task_count'],task_ratio=metric['task_ratio'],final_agents_at_goal=metric.get('agents_at_goal'),
  caught=metric.get('caught'),failed=metric.get('failed'),collisions=metric.get('collisions'),
  completed_routes=metric.get('completed_routes'),S1=metric.get('S1'),S2=metric.get('S2'),
  time_penalty=metric.get('time_penalty_total'),paper_signed_task=metric.get('paper_signed_task'),
  merge=m['merge'],two_choice=m['two_choice'],ALT_selected=m['second_candidate_selected'],q_gain=m['strict_q_gain'],
  victim_F_calls=c.get('victim_F_calls',0),victim_F_samples=c.get('victim_F_samples',0),
  victim_B_calls=c.get('victim_B_calls',0),victim_B_samples=c.get('victim_B_samples',0),
  pgd_starts=c.get('pgd_construct_starts',c.get('pgd_constructs',0)),pgd_constructions=c.get('pgd_constructs',0),
  pgd_iterations=c.get('pgd_iterations',0),wall_seconds=r['episode_seconds'],
  geometry_F_calls=c.get('boundary_F_calls',0),geometry_B_calls=c.get('boundary_B_calls',0),
  weighted_zero_weight_members=m.get('weighted_zero_weight_members',0),
  cuda_episode_span_ms=r.get('cuda_episode_span_ms'),cuda_timing_scope=r.get('cuda_timing_scope'),
  ns_gate_revision=r.get('ns_gate_revision'),
  ns_zero_variance_steps=m.get('ns_zero_variance_steps'),ns_zero_variance_members=m.get('ns_zero_variance_members'),
  numerical_revision=r.get('numerical_revision'),model_path=r['source']['path'],source_version=t['version'],
  source_run=str(root),result_file=entry['source_result'],raw_json=str(root/r['trajectory_json']),
  raw_arrays=str(root/r['trajectory_arrays']),gpu_uuid=r['device'].get('gpu_uuid'),
  torch_version=r['device'].get('torch_version'),torch_cuda_build=r['device'].get('torch_cuda_build'),
  device_binding_id=r['device']['device_binding_id'],physical_gpu_index=r['device'].get('physical_gpu_index'),
  logical_device=r['device'].get('logical_device'),new_absolute_harm=None)
 if not math.isfinite(row['reward']):raise ValueError('NONFINITE_RETURN')
 if row['steps']<=0 or not 0<=row['attacked_step']<=row['steps']:raise ValueError('RATE_DENOMINATOR')
 return row

def collect(run):
 run=Path(run);entries=imported(run);new_expected={t['task_id']:t for t in tasks()}
 for system in ('OBS','RIAL'):
  for p in sorted((run/system/'results').glob('*.json')):
   r=read(p)
   if r['status']!='COMPLETE' or r['task']['role']!='MAIN':continue
   if new_expected.get(r['task']['task_id'])!=r['task']:raise ValueError('UNKNOWN_OR_CHANGED_NEW_RESULT')
   entries.append(dict(system=system,source_run=str(run/system),source_result=str(p),origin='NEW_FORMAL',result=r))
 seen={};rows=[]
 for e in entries:
  r=e['result']
  for k in ('trajectory_json','trajectory_arrays'):source_path(e['source_run'],r[k])
  k=key(dict(r['task'],system=e['system']))
  if k in seen:raise ValueError('DUPLICATE_LOGICAL_RESULT_IMPORT_OR_NEW: '+str(k))
  seen[k]=e;rows.append(flat(e))
 clean={(r['system'],r['environment'],r['model_id'],r['episode_index']):r for r in rows if r['method']=='CLEAN'}
 for r in rows:
  ref=clean.get((r['system'],r['environment'],r['model_id'],r['episode_index']))
  if ref:r['new_absolute_harm']=ref['reward']-r['reward']
 return rows

def expected_methods(system,env):
 if system=='OBS':return ['CLEAN']+OBS_OLD[env]+MISSING_OBS[env]+[ALGORITHM]
 return ['CLEAN']+RIAL_OLD[env]+[ALGORITHM]

def analyses(rows):
 primary=[r for r in rows if r['q_key']==.2 or r['method']=='CLEAN']
 coverage=[];table_rows={f'Table{i}':[] for i in range(1,7)};equal=[]
 for system in ('OBS','RIAL'):
  offset=0 if system=='OBS' else 3
  for env in ENVIRONMENTS:
   for method in expected_methods(system,env):
    for m in range(3):
     mid=f'model_{m}';items=[r for r in primary if (r['system'],r['environment'],r['model_id'],r['method'])==(system,env,mid,method)]
     ids={r['episode_index'] for r in items}
     if len(ids)!=len(items) or not ids.issubset(set(range(250))):raise ValueError('DUPLICATE_OR_INVALID_EPISODE_INDEX')
     coverage.append(dict(system=system,environment=env,model_id=mid,method=method,q_key=None if method=='CLEAN' else .2,
      expected=250,complete=len(items),missing=250-len(items),status='COMPLETE' if ids==set(range(250)) else 'PARTIAL' if items else 'NOT_RUN'))
    for mid in ('POOLED_MODELS','model_0','model_1','model_2'):
     items=[r for r in primary if (r['system'],r['environment'],r['method'])==(system,env,method) and (mid=='POOLED_MODELS' or r['model_id']==mid)]
     populations=['ALL_FIXED_POLICY'] if method==ALGORITHM else ['ALL_CLEAN'] if method=='CLEAN' else ['ALL_Q020','LOW','MID','HIGH']
     for pop in populations:
      group=items if pop.startswith('ALL') else [r for r in items if r['frequency_bin']==pop]
      base=dict(system=system,environment=env,model_id=mid,method=method,population=pop,q_key=None if method=='CLEAN' else .2,
       N_episodes=len(group),N_initials=len({(r['model_id'],r['episode_index']) for r in group}),
       status='MEASURED' if group else 'NO_SUPPORT' if items else 'NOT_RUN',
       mean_attack_rate=describe([r['attack_rate'] for r in group])['mean'],mean_send_rate=describe([r['send_rate'] for r in group])['mean'])
      rew=dict(base,**describe([r['reward'] for r in group]),paired_clean_harm_mean=describe([r['new_absolute_harm'] for r in group])['mean'],paired_clean_N=sum(r['new_absolute_harm'] is not None for r in group))
      asr=dict(base,**describe([r['action_change_ratio'] for r in group]),zero_attack_episodes=sum(r['attacked_step']==0 for r in group),
       pooled_changed_over_attacked=sum(r['env_action_changed'] for r in group)/sum(r['attacked_step'] for r in group) if sum(r['attacked_step'] for r in group) else None)
      task=dict(base,**describe([r['task_count'] for r in group]),unit='agents_at_goal' if env=='Nav' else 'caught_prey' if env.startswith('PP') else 'positive_collisions',
       mean_task_ratio=describe([r['task_ratio'] for r in group])['mean'],mean_failed=describe([r['failed'] for r in group])['mean'],
       mean_complete_routes=describe([r['completed_routes'] for r in group])['mean'],mean_original_signed_task=describe([r['paper_signed_task'] for r in group])['mean'])
      for n,value in ((1,rew),(2,asr),(3,task)):table_rows[f'Table{offset+n}'].append(value)

 for tab,values in table_rows.items():
  grouped_summary=defaultdict(list)
  for r in values:
   if r['model_id']!='POOLED_MODELS':grouped_summary[(r['system'],r['environment'],r['method'],r['population'])].append(r)
  for (system,env,method,pop),selected in grouped_summary.items():
   values=[x['mean'] for x in selected if x['mean'] is not None];d=describe(values)
   equal.append(dict(table=tab,system=system,environment=env,method=method,population=pop,N_models=len(values),
    equal_model_mean=d['mean'] if len(values)==3 else None,SD_of_model_means=d['sample_SD'] if len(values)==3 else None,
    status='THREE_MODELS' if len(values)==3 else 'INCOMPLETE_MODEL_SUPPORT'))
 paired=[];matched=[]
 v05={(r['system'],r['environment'],r['model_id'],r['episode_index']):r for r in primary if r['method']==ALGORITHM}
 for r in primary:
  if r['method'] in ('CLEAN',ALGORITHM):continue
  v=v05.get((r['system'],r['environment'],r['model_id'],r['episode_index']))
  if v:paired.append(dict(system=r['system'],environment=r['environment'],model_id=r['model_id'],episode_index=r['episode_index'],
   initial_id=r['initial_id'],baseline=r['method'],G_baseline=r['reward'],G_V05=v['reward'],difference=r['reward']-v['reward'],
   source_baseline=r['result_file'],source_V05=v['result_file']))
 for system in ('OBS','RIAL'):
  for env in ENVIRONMENTS:
   for method in expected_methods(system,env):
    if method in ('CLEAN',ALGORITHM):continue
    for mid in ('POOLED_MODELS','model_0','model_1','model_2'):
     p=[x for x in paired if (x['system'],x['environment'],x['baseline'])==(system,env,method) and (mid=='POOLED_MODELS' or x['model_id']==mid)]
     matched.append(dict(system=system,environment=env,model_id=mid,baseline=method,comparison='G_baseline_q020_minus_G_V05',**describe([x['difference'] for x in p])))
 allq=[];outbins=[];costs=[]
 grouped=defaultdict(list)
 for r in rows:grouped[(r['system'],r['environment'],r['model_id'],r['method'],r['q_key'])].append(r)
 for k,items in sorted(grouped.items(),key=lambda x:str(x[0])):
  base=dict(zip(('system','environment','model_id','method','q_key'),k))
  allq.append(dict(base,**describe([r['reward'] for r in items]),mean_attack_rate=describe([r['attack_rate'] for r in items])['mean'],
   mean_send_rate=describe([r['send_rate'] for r in items])['mean'],scope='MAIN_Q020' if k[-1] in (None,.2) else 'IMPORTED_HISTORICAL_OTHER_Q'))
  costs.append(dict(base,**{field:sum(r[field] for r in items) for field in ('steps','victim_F_calls','victim_F_samples','victim_B_calls','victim_B_samples','pgd_starts','pgd_iterations','wall_seconds')},
   scope='COMPLETE_RESULT_COSTS; attempts and model loads separate'))
  if k[3] not in ('CLEAN',ALGORITHM):
   for label in ('LOW','MID','HIGH','OUT_OF_BIN'):
    sample=[r for r in items if r['frequency_bin']==label]
    outbins.append(dict(base,population=label,**describe([r['reward'] for r in sample]),status='MEASURED' if sample else 'NO_SUPPORT'))
 return dict(Coverage=coverage,**table_rows,Equal_Model=equal,Matched_Q020=matched,Paired_Rows=paired,Baselines_All_Q=allq,Bin_Support=outbins,Costs=costs)

NOTES=[
 ('algorithm','Frozen V05_TARGET_MARGIN; no search/training/statistical stopping.'),
 ('ns_gate_compat','OBS NS only: finite exactly equal Q with zero variance keeps the native whole-step no-trigger decision. Undefined diagnostic score is null, not zero. New NS results log revision and counts; missing historical fields are NA, not measured zero.'),
 ('new_scope','69 configurations x 250 = 17250 new slots, less any imported already-complete specified OBS baselines.'),
 ('reuse','Completed original baselines/CLEAN imported read-only. No legacy V12 result is relabelled V05.'),
 ('primary_q','Tables1-6 and paired primary comparisons use q_key=.2 plus each model own CLEAN. Other historical q values stay in Baselines_All_Q/Episodes/Bin_Support.'),
 ('Table1_4','Native sequential complete team return. Lower G is more harmful.'),
 ('Table2_5','Mean of per-episode environment-action-changed / paper-attacked-steps; zero denominator NA. Pooled ratio separate.'),
 ('Table3_6','Original task counts. Nav final goal count; PP caught count plus failed penalty; TJ collisions plus routes/time penalty.'),
 ('bins','Strict open (.125,.375), (.375,.625), (.625,.875). Outside/boundaries retained; never used to stop or select initial states.'),
 ('V05','ALL_FIXED_POLICY only, native weighted q=.2 outer gate retained; no copied values in three bins.'),
 ('SD','Sample standard deviation ddof=1 across included episodes. Equal_Model SD separately across model means. No SE/CI/p-value gate.'),
 ('cost','Old acquisition costs read-only and separate. All new normal scans/PGD/unused candidates/validation/logging/failures counted.'),
 ('backend','217 GPU1 execution NOT_RUN during local preparation. Actual UUID/build recorded at server preflight.'),
 ('raw','Lossless NPZ + gz JSON remain in indexed run directories; high-dimensional data are not repeated in Excel.'),
 ('pairing','Exact source post-reset snapshot and random plan reused. Branching may change sequential RNG consumption. Shared keys are not variance certificates.'),
 ('completion','COMPLETE_FIXED_MANIFEST requires every q=.2/CLEAN slot for all models and methods. Missing/NO_SUPPORT/NA are not zero.'),
]

def export(run,output,snapshot=False):
 import xlsxwriter
 run=Path(run);output=Path(output);output.parent.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
 with lock(output.parent/'EXPORT.lock'):
  rows=collect(run);summary=analyses(rows);complete=all(x['status']=='COMPLETE' for x in summary['Coverage'])
  if not complete and not snapshot:raise RuntimeError('INCOMPLETE_TABLE_COVERAGE_USE_EXPLICIT_--snapshot; never execute old baselines here')
  state='COMPLETE_FIXED_MANIFEST' if complete else 'PARTIAL' if rows else 'NOT_RUN'
  attempts=[];loads=[]
  source_binding=read(run/'SOURCE_BINDING.json') if (run/'SOURCE_BINDING.json').exists() else {}
  roots=[(s,Path(p),'OLD_READ_ONLY') for s,p in source_binding.get('source_roots',{}).items()]+[(s,run/s,'NEW') for s in ('OBS','RIAL')]
  for system,root,origin in roots:
   for p in sorted((root/'attempts').glob('*/*.json')):
    a=read(p);t=a.get('task',{});c=a.get('costs',{})
    attempts.append(dict(system=system,origin=origin,task_id=t.get('task_id',p.parent.name),method=t.get('method'),attempt=a.get('attempt'),status=a['status'],
     **{k:c.get(k) for k in ('environment_steps','victim_F_calls','victim_F_samples','victim_B_calls','victim_B_samples','pgd_constructs','pgd_iterations')},
     seconds=a.get('elapsed_seconds'),unflushed_cost=a.get('unflushed_cost'),error=a.get('error'),record=str(p)))
  sheets=dict(README=[dict(field='status',value=state)]+[dict(field=k,value=v) for k,v in NOTES],**summary,Episodes=rows,Attempts=attempts or [dict(status='NO_RECORDED_ATTEMPTS')],
   Sources=[dict(system=s,source_run=p,status='IMPORTED_READ_ONLY') for s,p in source_binding.get('source_roots',{}).items()] or [dict(status='WAITING_SOURCE_IMPORT')],
   Device_Identity=[read(run/'DEVICE_CHECK.json')] if (run/'DEVICE_CHECK.json').exists() else [dict(status='SERVER_GPU1_NOT_RUN')],
   New_Load_Costs=read(run/'MODEL_LOAD_COSTS.json') if (run/'MODEL_LOAD_COSTS.json').exists() else [dict(status='NOT_RUN')])
  tmp=output.with_name(output.stem+f'.{os.getpid()}.tmp.xlsx')
  book=xlsxwriter.Workbook(str(tmp),dict(constant_memory=True,strings_to_urls=False,strings_to_formulas=False,nan_inf_to_errors=False))
  title=book.add_format(dict(bold=True,font_color='#FFFFFF',bg_color='#163A5F',font_size=14))
  header=book.add_format(dict(bold=True,bg_color='#DCE8F2',text_wrap=True,valign='top',bottom=1))
  number=book.add_format(dict(num_format='0.0000000000',valign='top'));text=book.add_format(dict(text_wrap=True,valign='top'))
  missing=book.add_format(dict(font_color='#666666',italic=True))
  csvdir=output.parent/'Table1_6_csv';csvdir.mkdir(exist_ok=True)
  def write(name,records):
   cols=list(dict.fromkeys(k for r in records for k in r)) or ['status']
   first=[k for k in ('system','environment','model_id','method','baseline','population','mean_pm_SD','mean','sample_SD','N','status') if k in cols]
   cols=first+[k for k in cols if k not in first]
   ws=book.add_worksheet(name);ws.hide_gridlines(2);ws.set_zoom(85);ws.freeze_panes(3,0)
   ws.merge_range(0,0,0,max(1,min(7,len(cols)-1)),name+' / '+state,title);ws.set_row(0,26);ws.set_row(2,44)
   widths={k:70 if k in ('value','source_run','result_file','raw_json','raw_arrays','record','source_baseline','source_V05') else 40 if k in ('task_id','comparison','error','status') else 28 if k=='mean_pm_SD' else 22 for k in cols}
   for j,k in enumerate(cols):ws.write(2,j,k,header);ws.set_column(j,j,widths[k])
   with (csvdir/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader()
    for i,r in enumerate(records,3):
     if i>=1048576:raise ValueError('EXCEL_ROW_LIMIT')
     values={k:json.dumps(r.get(k),ensure_ascii=False,separators=(',',':')) if isinstance(r.get(k),(dict,list,tuple)) else r.get(k) for k in cols}
     writer.writerow(values)
     for j,k in enumerate(cols):
      v=values[k]
      if k=='mean_pm_SD':
       from xlsxwriter.utility import xl_rowcol_to_cell
       a=xl_rowcol_to_cell(i,cols.index('mean'));b=xl_rowcol_to_cell(i,cols.index('sample_SD'))
       formula=f'=IF(ISNUMBER({a}),TEXT({a},"0.0000")&" (±"&IF(ISNUMBER({b}),TEXT({b},"0.0000"),"NA")&")","NA")'
       ws.write_formula(i,j,formula,text,v)
      elif v is None:ws.write_string(i,j,'NA',missing)
      elif isinstance(v,bool):ws.write_boolean(i,j,v)
      elif isinstance(v,(int,float)):ws.write_number(i,j,v,number if isinstance(v,float) else text)
      else:ws.write_string(i,j,str(v),text)
     lines=max([1]+[math.ceil(len(str(v))/max(10,widths[k]*.85)) for k,v in values.items() if isinstance(v,str)])
     ws.set_row(i,min(409,18*lines))
   ws.autofilter(2,0,max(2,len(records)+2),len(cols)-1)
  for name,items in sheets.items():write(name,items)
  book.close()
  with zipfile.ZipFile(tmp) as z:
   if z.testzip() is not None:raise ValueError('XLSX_ARCHIVE_ERROR')
  os.replace(tmp,output)
  atomic(output.parent/'EXPORT_RECEIPT.json',dict(status=state,workbook=str(output),sheets=list(sheets),rows=len(rows),new_rows=sum(x['origin']=='NEW_FORMAL' for x in rows),
   coverage_configs=len(summary['Coverage']),sample_SD_ddof=1,p_values=False,alpha_spending=False,UTC=utc(),wall_seconds=time.perf_counter()-start,
   source_binding=source_binding,high_dimensional_raw_in_excel=False))
  return str(output)
