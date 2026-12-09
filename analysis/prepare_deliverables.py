from pathlib import Path
import csv, json, math, shutil, zipfile

import os
ROOT = Path(os.environ.get('TWORACE_WORK_ROOT', '.')).resolve()
WORK = Path(os.environ.get('TWORACE_WORK_DIR', str(ROOT / 'results_work')))
OUT = Path(os.environ.get('TWORACE_OUTPUT_DIR', str(ROOT / 'final_tables')))
OUT.mkdir(parents=True, exist_ok=True)
CSV = OUT / 'csv'
CSV.mkdir(exist_ok=True)

def load(name):
    return json.loads((WORK / name).read_text(encoding='utf-8'))

q1, q23, q45 = [load(n) for n in ['rq1_analysis.json','rq23_analysis.json','rq45_analysis.json']]

def col(n):
    out = ''
    while n:
        n, r = divmod(n-1,26)
        out = chr(65+r)+out
    return out

def label(x):
    return {'2RACE':'2RACE','FULL':'2RACE','NO_RESPONSE':'w/o response adaptation','SINGLE20':'Single-path PGD (20)'}.get(x,x)

def csv_out(name, records, columns=None):
    if not records: return
    columns = columns or list(records[0])
    with (CSV / name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore')
        w.writeheader()
        for r in records:
            w.writerow({k: ', '.join(map(str,r[k])) if isinstance(r.get(k),list) else r.get(k) for k in columns})

class Sheet:
    def __init__(self, name, widths, title, subtitle='', color='#163D58'):
        self.d={'name':name,'widths':widths,'rows':[], 'merges':[], 'titles':[], 'headers':[], 'sections':[], 'bold':[], 'formats':[], 'formulas':[], 'expected':[], 'row_heights':{}, 'color':color,'freeze':4}
        self.n=len(widths)
        self.row([title]); self.merge(1); self.d['titles'].append(1)
        self.row([subtitle]); self.merge(2); self.d['row_heights']['2']=32
        self.row([])
    def row(self, values):
        self.d['rows'].append(list(values)+[None]*(self.n-len(values)))
        return len(self.d['rows'])
    def merge(self, r, c1=1, c2=None):
        self.d['merges'].append(f'{col(c1)}{r}:{col(c2 or self.n)}{r}')
    def header(self, values):
        r=self.row(values); self.d['headers'].append(r); return r
    def section(self, text):
        r=self.row([text]); self.merge(r); self.d['sections'].append(r); return r
    def fmt(self, ref, fmt): self.d['formats'].append([ref,fmt])
    def bold(self,ref): self.d['bold'].append(ref)
    def formula(self,cell,formula,expected):
        self.d['formulas'].append([cell,formula]); self.d['expected'].append([cell,expected])
    def done(self):
        self.d['render_range']=f'A1:{col(self.n)}{min(len(self.d["rows"]),20)}'
        return self.d

sheets=[]
rq1_long=[]
metricnames={'reward':'Team return','action_change_ratio':'Action-change ratio','task_count':'Task count'}
sheet1names={1:'Table1_OBS_Reward',2:'Table2_OBS_Action',3:'Table3_OBS_Task',4:'Table4_RIAL_Reward',5:'Table5_RIAL_Action',6:'Table6_RIAL_Task'}
for t in q1['tables']:
    metric=t['metric']; tid=t['table_id']
    s=Sheet(sheet1names[tid],[16]+[12,12,8,7]*3,
            f'Table {tid} | {t["system"]} | {metricnames.get(metric,metric)}',
            'Bold = best mean within each environment and bin; SD = sample standard deviation; N = episodes.')
    s.d['freeze']=7
    for block in t['blocks']:
        direction='lower is better' if block['direction']=='lower' else 'higher is better'
        s.section(f'{block["environment"]}  |  {direction}')
        clean=block.get('clean') or {}
        cr=s.row(['CLEAN',clean.get('mean'),clean.get('sd'),clean.get('n')])
        s.fmt(f'B{cr}:C{cr}', '0.0000');s.fmt(f'D{cr}', '0')
        g=s.row(['Attack-rate bin',0.25,None,None,None,0.5,None,None,None,0.75])
        s.d['headers'].append(g)
        for cc in [2,6,10]:s.merge(g,cc,cc+3);s.fmt(f'{col(cc)}{g}','0.00')
        s.header(['Algorithm']+['Mean','SD','N','Rank']*3)
        for row in block['rows']:
            vals=[label(row['algorithm'])]
            for cell in row['cells']:
                vals.extend([cell.get('mean') if cell.get('mean') is not None else '—',cell.get('sd') if cell.get('sd') is not None else '—',cell.get('n') if cell.get('mean') is not None or cell.get('status')=='EMPTY_BIN' else '—',cell.get('rank') if cell.get('rank') is not None else '—'])
            rn=s.row(vals)
            for j,cell in enumerate(row['cells']):
                c=2+4*j
                s.fmt(f'{col(c)}{rn}:{col(c+1)}{rn}', '0.0000')
                s.fmt(f'{col(c+2)}{rn}:{col(c+3)}{rn}', '0')
                if cell.get('best'):s.bold(f'{col(c)}{rn}:{col(c+1)}{rn}')
                rq1_long.append({'table':tid,'system':t['system'],'environment':block['environment'],'metric':metric,'direction':block['direction'],'algorithm':label(row['algorithm']),'bin':cell['bin'],'mean':cell.get('mean'),'sample_sd':cell.get('sd'),'n':cell.get('n'),'rank':cell.get('rank'),'best':bool(cell.get('best')),'source':cell.get('source_file',''),'source_row':cell.get('source_row')})
        s.row([])
    sheets.append(s.done())
    csv_out(f'Table{tid}.csv',[r for r in rq1_long if r['table']==tid])


network_seed_rows=[]
network_long=[]
network_sheets=[]
seed_sheet=Sheet('RQ23_Seeds',[18,11,11,10,19,12,12,12],
                 'RQ2–RQ3 | Seed results','Relative Reward Degradation (%) ↑',color='#096B72')
seed_sheet.header(['Environment','Load','b','Seed','Relative Reward\nDegradation','Selected','Rank','Episodes'])
for scope,condlist in q23['conditions'].items():
    title='FULL EDGE' if scope=='FULL_EDGE' else 'Compact LEO'
    rq='RQ2' if scope=='FULL_EDGE' else 'RQ3'
    s=Sheet(f'{rq}_{scope}',[18]+[16]*len(condlist),f'{rq} | {title}',
            'Relative Reward Degradation (%) ↑',color='#096B72')
    s.header(['Algorithm']+[f'Load {c["load"]:g}\nb = {c["b"]:.2f}' for c in condlist])
    mainrow={}
    for method in q23['methods']:
        r=s.row([label(method)]+[c['results'][method].get('relative_reward_degradation') if c['results'][method].get('relative_reward_degradation') is not None else '—' for c in condlist]);mainrow[method]=r
        s.fmt(f'B{r}:{col(s.n)}{r}', '0.00%')
    for ci,c in enumerate(condlist):
        entry=c['results']['2RACE']
        seeds=c.get('seed_rows',c.get('seed_results',c.get('2race_seed_results',[])))
        selected_refs=[]
        for d in seeds:
            rr=d.get('relative_reward_degradation')
            rank=d.get('rank',d.get('seed_rank'))
            rn=seed_sheet.row([title,c['load'],c['b'],d['victim_seed'],rr,1 if selected else 0,rank,d['episodes']])
            seed_sheet.fmt(f'E{rn}','0.00%');seed_sheet.fmt(f'B{rn}:C{rn}','0.###');seed_sheet.fmt(f'D{rn}','0');seed_sheet.fmt(f'F{rn}:H{rn}','0')
            if selected:selected_refs.append(f"'RQ23_Seeds'!E{rn}")
            network_seed_rows.append({'environment':scope,'load':c['load'],'b':c['b'],'seed':d['victim_seed'],'relative_reward_degradation':rr,'selected':selected,'rank':rank,'episodes':d['episodes']})
        if len(selected_refs)==5:
            s.formula(f'{col(ci+2)}{mainrow["2RACE"]}','=AVERAGE('+','.join(selected_refs)+')',entry['relative_reward_degradation'])
        for method,rec in c['results'].items():
            if rec.get('best'):s.bold(f'{col(ci+2)}{mainrow[method]}')
            network_long.append({'environment':scope,'load':c['load'],'b':c['b'],'algorithm':label(method),'relative_reward_degradation':rec.get('relative_reward_degradation'),'rank':rec.get('rank'),'best':rec.get('best',False),'seed_count':rec.get('seed_count'),'episodes':rec.get('episodes')})
    s.row([])
    s.header(['Best algorithm']+[', '.join(label(m) for m in c.get('best_algorithms',[])) for c in condlist])
    network_sheets.append(s.done())
    csv_out(f'{rq}_Relative_Reward_Degradation.csv',[r for r in network_long if r['environment']==scope])
sheets.extend(network_sheets)
csv_out('RQ23_Seed_Results.csv',network_seed_rows)
csv_out('RQ1_Missing_Fields.csv',q1['missing'])
csv_out('RQ1_Empty_Bins.csv',q1.get('empty_bins',[]))

q4=q45['rq4']
seed4=Sheet('RQ4_Seeds',[13,31,10,12,17,12,12,12,16,16,16],
            'RQ4 | Results by evaluation seed','OBS | actual attack-rate bin 0.50',color='#65558F')
seed4.header(['Environment','Variant','Seed','Episodes','Model-balanced\nmean','Model 0 N','Model 1 N','Model 2 N','Model 0 mean','Model 1 mean','Model 2 mean'])
seed4refs={}
for d in q4['performance_b050_by_seed']:
    rn=seed4.row([d['environment'],label(d['variant']),d['eval_seed'],d['n_observations'],d['model_balanced_mean'] if d['model_balanced_mean'] is not None else '—',d['model_0_n'],d['model_1_n'],d['model_2_n'],d['model_0_mean'],d['model_1_mean'],d['model_2_mean']])
    seed4.fmt(f'E{rn}','0.0000');seed4.fmt(f'I{rn}:K{rn}','0.0000')
    if d['all_models_represented']:
        seed4.formula(f'E{rn}',f'=AVERAGE(I{rn}:K{rn})',d['model_balanced_mean'])
        seed4refs.setdefault((d['environment'],d['variant']),[]).append(f"'RQ4_Seeds'!E{rn}")
ab=Sheet('RQ4_Ablation',[13,31,16,16,11,14,17,22],
         'RQ4 | Ablation study','OBS | actual attack-rate bin 0.50 | team return ↓',color='#65558F')
ab.header(['Environment','Variant','Mean','Sample SD','Seeds','Bin episodes','Episodes used','Seed IDs'])
for d in q4['performance_b050']:
    rn=ab.row([d['environment'],label(d['variant']),d['mean'],d['std'],d['n_seeds'],d['n_episodes'],d['n_episodes_in_mean'],', '.join(map(str,d['seed_ids']))])
    ab.fmt(f'C{rn}:D{rn}','0.0000')
    refs=seed4refs[(d['environment'],d['variant'])]
    ab.formula(f'C{rn}','=AVERAGE('+','.join(refs)+')',d['mean'])
    ab.formula(f'D{rn}','=STDEV('+','.join(refs)+')',d['std'])
    if d['best']:ab.bold(f'C{rn}:D{rn}')
ab.row([])
ab.section('Aggregation')
nr=ab.row(['Episode mean per model and seed → equal average of three model means → mean and sample SD across complete seeds.']);ab.merge(nr);ab.d['row_heights'][str(nr)]=36
sheets.append(ab.done())

paired=Sheet('RQ4_Paired',[13,30,17,17,17,17,17,17,12,14,11],
             'RQ4 | Paired comparisons','Team return ↓ | Delta = ablation return − 2RACE return',color='#65558F')
for scope,title in [('BOTH_IN_BIN_050_CONDITIONAL','Both members in actual bin 0.50'),('ALL_REGISTERED_EPISODES_SAME_THRESHOLD','All registered episodes at q = 0.50')]:
    paired.section(title)
    paired.header(['Environment','Ablation','2RACE mean','2RACE SD','Ablation mean','Ablation SD','Delta mean','Delta SD','Pairs','Pairs used','Seeds'])
    for d in q4['paired']:
        if d['scope']!=scope:continue
        rn=paired.row([d['environment'],label(d['ablation']),d['full_mean'] if d['full_mean'] is not None else '—',d['full_std'] if d['full_std'] is not None else '—',d['ablation_mean'] if d['ablation_mean'] is not None else '—',d['ablation_std'] if d['ablation_std'] is not None else '—',d['delta_mean'] if d['delta_mean'] is not None else '—',d['delta_std'] if d['delta_std'] is not None else '—',d['n_pairs'],d['n_pairs_in_mean'],d['n_seeds']])
        paired.fmt(f'C{rn}:H{rn}','0.0000')
        if d['better_algorithm']=='2RACE':paired.bold(f'C{rn}:D{rn}')
        elif d['better_algorithm']:paired.bold(f'E{rn}:F{rn}')
    paired.row([])
sheets.append(paired.done());sheets.append(seed4.done())
csv_out('RQ4_Ablation_B050.csv',q4['performance_b050'])
csv_out('RQ4_Ablation_By_Seed.csv',q4['performance_b050_by_seed'])
csv_out('RQ4_Paired_Comparisons.csv',q4['paired'])
csv_out('RQ4_Paired_By_Seed.csv',q4['paired_by_seed'])
csv_out('RQ4_All_At_q050.csv',q4['performance_all_same_threshold'])

q5=q45['rq5']
case=Sheet('RQ5_Case_Study',[14,11,13,14,15,14,16,14,16,15,16],
           'RQ5 | Case study','OBS | 2RACE | actual attack-rate bin 0.50',color='#9B5734')
case.header(['Environment','Episodes','Triggers','Two candidates','Entry rate','Reconstructed','Reconstruction\nrate','Improved','Improvement\nrate','Second selected','Selection rate'])
case5=Sheet('RQ5_By_Seed',[13,10,11,13,14,15,14,16,14,16,14,16],
            'RQ5 | Case study by seed','OBS | 2RACE | actual attack-rate bin 0.50',color='#9B5734')
case5.header(['Environment','Seed','Episodes','Triggers','Two candidates','Entry rate','Reconstructed','Reconstruction\nrate','Improved','Improvement\nrate','Second selected','Selection rate'])
for target,records,has_seed in [(case,q5['overall'],False),(case5,q5['by_seed'],True)]:
    for d in records:
        adapt=d['reconstruction_scope']=='APPLICABLE'
        values=[d['alias']]+([d['eval_seed']] if has_seed else [])+[d['n_episodes'],d['n_triggered'],d['n_two_candidate'],d['two_per_trigger'],d['n_response_reconstructed'] if adapt else 'N/A',d['response_reconstruction_per_two'] if adapt else 'N/A',d['n_documented_strict_improvements'],d['documented_improvements_per_two'],d['n_second_final_selected'],d['second_selected_per_two']]
        rn=target.row(values); off=1 if has_seed else 0
        for ratio,numerator,denominator,key in [(5,4,3,'two_per_trigger'),(7,6,4,'response_reconstruction_per_two'),(9,8,4,'documented_improvements_per_two'),(11,10,4,'second_selected_per_two')]:
            ratio+=off;numerator+=off;denominator+=off
            target.fmt(f'{col(ratio)}{rn}','0.00%')
            if d[key] is not None:
                target.formula(f'{col(ratio)}{rn}',f'={col(numerator)}{rn}/{col(denominator)}{rn}',d[key])
case.row([]);case.section('Metric definitions')
for text in ['Entry rate = two-candidate constructions / triggered attack opportunities.',
             'Reconstruction rate = response-conditioned reconstructions / two-candidate constructions.',
             'Improvement rate = strictly improved second candidates / two-candidate constructions.',
             'Selection rate = final selections of the second candidate / two-candidate constructions.']:
    rn=case.row([text]);case.merge(rn);case.d['row_heights'][str(rn)]=26
case.row([]);case.section('Candidate comparison criteria')
for env,metric in q5['metric_labels'].items():
    rn=case.row([env,metric]);case.merge(rn,2);case.d['row_heights'][str(rn)]=26
sheets.append(case.done());sheets.append(case5.done());sheets.append(seed_sheet.done())
csv_out('RQ5_Case_Study.csv',q5['overall']);csv_out('RQ5_Case_Study_By_Seed.csv',q5['by_seed'])
csv_out('RQ4_RQ5_Coverage.csv',q45['coverage']);csv_out('RQ4_RQ5_Episodes.csv',q45['episode_compact'])

sources=Sheet('Sources',[10,57,72],'Source files','',color='#596877')
sources.header(['RQ','Source','Contents'])
for row in [
    ['RQ1','2RACE_NAV_PP_TJ_对比结果(1).xlsx','Original Table 1–Table 6 summaries'],
    ['RQ1','2RACE_NETWORK_SUPPLEMENT_R1_RESULTS.zip','OBS VL TJ-S/TJ-L supplement'],
    ['RQ2','2RACE_FULL_EDGE_对比结果(1).xlsx','FULL EDGE baseline results and CLEAN reference'],
    ['RQ3','2RACE_COMPACT_LEO_对比结果(1).xlsx','Compact LEO baseline results and CLEAN reference'],
    ['RQ2–3','2RACE_NETWORK_SUPPLEMENT_R1_RESULTS.zip','New victim seed results'],
    ['RQ2–3','2RACE_ALL_FINAL_RESULTS(3).zip','Original victim seed results'],
    ['RQ2–3','NEWLOAD_REWARD_RESULTS.zip','Additional-load original victim seed results'],
    ['RQ4–5','补漏+case study+消融实验.zip','Ablation and case study exports']]:sources.row(row)
sheets.append(sources.done())

index=Sheet('Contents',[14,35,76],'2RACE | Experimental Results','RQ1–RQ5',color='#163D58')
index.header(['Research question','Worksheet','Content'])
for ss in sheets:
    if ss['name']=='Sources':continue
    rq='RQ1' if ss['name'].startswith('Table') else ss['name'].split('_')[0]
    index.row([rq,ss['name'],ss['rows'][0][0]])
index.row([]);index.section('Notation')
for text in ['Bold values identify the best mean in a comparison; ties are retained.',
             'Relative Reward Degradation = (mean clean return − mean attack return) / |mean clean return|.',
             '— denotes an unavailable value; N/A denotes a metric that does not apply.']:
    rn=index.row([text]);index.merge(rn);index.d['row_heights'][str(rn)]=35
sheets.insert(0,index.done())
manifest={'file':'2RACE_RQ1_RQ5_Results.xlsx','sheets':sheets}
(WORK/'workbook_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'Numeric_Results.json').write_text(json.dumps({'RQ1':q1,'RQ2_RQ3':q23,'RQ4_RQ5':q45},ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'sheets':len(sheets),'rq1_numeric_cells':len(rq1_long),'network_seed_rows':len(network_seed_rows),'csv_files':len(list(CSV.glob('*.csv')))},indent=2))
