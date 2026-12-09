from pathlib import Path
import csv
import io
import json
import math
import statistics as st
import zipfile
from collections import Counter

import os
ROOT=Path(os.environ.get('TWORACE_WORK_ROOT', '.')).resolve()
SOURCE=Path(os.environ.get('TWORACE_ABLATION_ARCHIVE', str(ROOT/'exports'/'2RACE_OBS_ABLATION_RESULTS.zip')))
OUT=Path(os.environ.get('TWORACE_WORK_DIR', str(ROOT/'results_work')))/'rq45_analysis.json'
MODELS=['model_0','model_1','model_2']
SEEDS=list(range(5))
VARIANTS={'Nav':['FULL','NO_RESPONSE','SINGLE20'],'PP-O':['FULL','SINGLE20'],'TJ-S':['FULL','SINGLE20']}
LABELS={'FULL':'2RACE','NO_RESPONSE':'w/o response adaptation','SINGLE20':'Single-path PGD (20 steps)'}

def parse(v):
    if v=='': return None
    if v in ('True','False'):return v=='True'
    try:return int(v)
    except ValueError:pass
    try:return float(v)
    except ValueError:return v

with zipfile.ZipFile(SOURCE) as z:
    files={Path(n).name:n for n in z.namelist() if not n.endswith('/')}
    tables={name:[{k:parse(v) for k,v in r.items()} for r in csv.DictReader(io.StringIO(z.read(n).decode('utf-8-sig')))] for name,n in files.items() if name.endswith('.csv')}
    status=json.loads(z.read(files['EXPORT_STATUS.json']))

episodes=tables['EPISODES.csv']
assert len(episodes)==status['complete']==status['planned']==5250 and not status['partial']
assert len({r['task_id'] for r in episodes})==len(episodes)
assert sum(r['in_bin_050'] for r in episodes)==status['actual_bin_050']==1333
assert sum(r['diag_diagnostic_error'] for r in episodes)==status['diagnostic_errors']==0
for r in episodes:
    assert r['in_bin_050']==(3*r['steps']<8*r['trigger_count']<5*r['steps'])
    assert math.isclose(r['actual_attack_rate'],r['trigger_count']/r['steps'],rel_tol=1e-12,abs_tol=1e-12)
    assert r['diag_triggered']==r['trigger_count']
    assert r['max_delivered_L2_norm']<=1.0
    assert json.loads(r['costs']).get('pgd_iterations',0)==20*r['trigger_count']

def avg(v):return st.fmean(v) if v else None
def std(v):return st.stdev(v) if len(v)>1 else None
def equal(a,b):
    if a is None or b is None:return a is b
    if isinstance(a,bool) or isinstance(b,bool):return a==b
    if isinstance(a,(int,float)) and isinstance(b,(int,float)):
        return math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-11)
    return a==b

def seed_stats(rows,key):
    out=[]
    for seed in SEEDS:
        rows_seed=[r for r in rows if r['eval_seed']==seed]
        groups={m:[r[key] for r in rows_seed if r['model_id']==m] for m in MODELS}
        means=[avg(v) for v in groups.values() if v]
        out.append({'eval_seed':seed,'n_observations':len(rows_seed),'n_models':len(means),
                    'model_balanced_mean':avg(means) if len(means)==3 else None,
                    'available_model_mean':avg(means),'all_models_represented':len(means)==3,
                    **{m+'_n':len(v) for m,v in groups.items()},
                    **{m+'_mean':avg(v) for m,v in groups.items()}})
    return out

def summary(seed_rows):
    means=[r['model_balanced_mean'] for r in seed_rows if r['model_balanced_mean'] is not None]
    return {'mean':avg(means),'std':std(means),'n_seeds':len(means),'expected_seeds':5,
            'seed_ids':[r['eval_seed'] for r in seed_rows if r['model_balanced_mean'] is not None],
            'n_episodes':sum(r['n_observations'] for r in seed_rows),
            'n_episodes_in_mean':sum(r['n_observations'] for r in seed_rows if r['model_balanced_mean'] is not None)}

performance=[]
performance_all=[]
seed_return_rows=[]
for alias,variants in VARIANTS.items():
    for variant in variants:
        rows=[r for r in episodes if r['alias']==alias and r['variant']==variant]
        chosen=[r for r in rows if r['in_bin_050']]
        seeds=seed_stats(chosen,'team_return')
        original=next(r for r in tables['PERFORMANCE_B050.csv'] if r['alias']==alias and r['variant']==variant)
        calc=summary(seeds)
        for old,new in [('mean_of_seed_means','mean'),('sd_across_seed_means','std'),('n_seed_means','n_seeds'),('n_observations','n_episodes')]:
            assert equal(original[old],calc[new]),(alias,variant,old,original[old],calc[new])
        performance.append({'environment':alias,'variant':variant,'algorithm':LABELS[variant],'actual_bin':0.5,
                            **calc,'source_file':'PERFORMANCE_B050.csv','metric':'Full-episode team return','direction':'min'})
        for row in seeds:
            original_seed=next(r for r in tables['PERFORMANCE_B050_BY_SEED.csv'] if r['alias']==alias and r['variant']==variant and r['eval_seed']==row['eval_seed'])
            assert all(equal(v,original_seed[k]) for k,v in row.items())
            seed_return_rows.append({'environment':alias,'variant':variant,'algorithm':LABELS[variant],**row})
        performance_all.append({'environment':alias,'variant':variant,'algorithm':LABELS[variant],'q':0.5,
                                **summary(seed_stats(rows,'team_return')),'metric':'Full-episode team return','direction':'min'})
for group in (performance,performance_all):
    for alias in VARIANTS:
        selected=[r for r in group if r['environment']==alias]
        best=min(r['mean'] for r in selected if r['mean'] is not None)
        for r in selected:r['best']=equal(r['mean'],best)

lookup={(r['initial_id'],r['variant']):r for r in episodes}
pairs=tables['PAIRED_EPISODES.csv']
assert len(pairs)==3000
for p in pairs:
    full=lookup[p['initial_id'],'FULL']
    ablation=lookup[p['initial_id'],p['ablation']]
    assert equal(p['full_return'],full['team_return'])
    assert equal(p['ablation_return'],ablation['team_return'])
    assert equal(p['ablation_minus_full_return'],ablation['team_return']-full['team_return'])
    assert p['both_in_bin_050']==(full['in_bin_050'] and ablation['in_bin_050'])
paired=[]
paired_seeds=[]
for scope,source in [('BOTH_IN_BIN_050_CONDITIONAL','PAIRED_B050.csv'),('ALL_REGISTERED_EPISODES_SAME_THRESHOLD','PAIRED_ALL.csv')]:
    for alias,variants in VARIANTS.items():
        for variant in variants:
            if variant=='FULL':continue
            selected=[r for r in pairs if r['alias']==alias and r['ablation']==variant and (scope=='ALL_REGISTERED_EPISODES_SAME_THRESHOLD' or r['both_in_bin_050'])]
            seeds=seed_stats(selected,'ablation_minus_full_return')
            calc=summary(seeds)
            orig=next(r for r in tables[source] if r['alias']==alias and r['ablation']==variant)
            for old,new in [('mean_of_seed_means','mean'),('sd_across_seed_means','std'),('n_seed_means','n_seeds'),('n_observations','n_episodes')]:assert equal(orig[old],calc[new])
            full_calc=summary(seed_stats(selected,'full_return'))
            abl_calc=summary(seed_stats(selected,'ablation_return'))
            paired.append({'environment':alias,'ablation':variant,'ablation_label':LABELS[variant],'scope':scope,
                           'full_mean':full_calc['mean'],'full_std':full_calc['std'],
                           'ablation_mean':abl_calc['mean'],'ablation_std':abl_calc['std'],
                           'delta_mean':calc['mean'],'delta_std':calc['std'],'n_pairs':calc['n_episodes'],
                           'n_pairs_in_mean':calc['n_episodes_in_mean'],'n_seeds':calc['n_seeds'],
                           'seed_ids':calc['seed_ids'],'better_algorithm':None if calc['mean'] is None else ('2RACE' if calc['mean']>0 else LABELS[variant] if calc['mean']<0 else 'TIE'),
                           'delta_definition':'ablation_return - FULL_return'})
            for row in seeds:
                orig_seed=next(r for r in tables['PAIRED_BY_SEED.csv'] if r['scope']==scope and r['alias']==alias and r['ablation']==variant and r['eval_seed']==row['eval_seed'])
                assert all(equal(v,orig_seed[k]) for k,v in row.items())
                paired_seeds.append({'environment':alias,'ablation':variant,'scope':scope,**row})

cases=[]
for original in tables['CASE_STUDY_B050.csv']:
    selected=[r for r in episodes if r['alias']==original['alias'] and r['variant']=='FULL' and r['in_bin_050'] and (original['eval_seed']=='ALL' or original['eval_seed']==r['eval_seed'])]
    n2=sum(r['diag_two_executed'] for r in selected)
    nact=sum(r['diag_triggered'] for r in selected)
    nadapt=sum(r['diag_adapt_used'] for r in selected)
    nbetter=sum(r['diag_second_strictly_better'] for r in selected)
    ncomp=sum(r['diag_comparison_available'] for r in selected)
    calc={'n_episodes':len(selected),'n_environment_steps':sum(r['steps'] for r in selected),
          'n_triggered':nact,'n_two_candidate':n2,'two_per_trigger':n2/nact if nact else None,
          'n_response_reconstructed':nadapt if original['alias']=='Nav' else None,
          'response_reconstruction_per_two':nadapt/n2 if original['alias']=='Nav' and n2 else None,
          'n_legal_pairs':sum(r['diag_legal_pair'] for r in selected),'n_comparable_pairs':ncomp,
          'comparison_coverage_per_two':ncomp/n2 if n2 else None,
          'n_documented_strict_improvements':nbetter,'documented_improvements_per_two':nbetter/n2 if n2 else None,
          'improvements_per_comparable_pair':nbetter/ncomp if ncomp else None,
          'n_unassessed_two_candidate':n2-ncomp,
          'n_second_final_selected':sum(r['diag_second_final_selected'] for r in selected),
          'second_selected_per_two':sum(r['diag_second_final_selected'] for r in selected)/n2 if n2 else None,
          'n_diagnostic_errors':sum(r['diag_diagnostic_error'] for r in selected),
          'diagnostic_cpu_seconds':sum(r['diagnostic_cpu_seconds'] for r in selected)}
    assert all(equal(v,original[k]) for k,v in calc.items()),(original,calc)
    cases.append(original)

for c in tables['COVERAGE.csv']:
    selected=[r for r in episodes if all(r[k]==c[k] for k in ('alias','variant','model_id','eval_seed'))]
    assert c['planned']==c['complete']==len(selected)==50 and c['pending']==0
    assert sum(r['in_bin_050'] for r in selected)==c['in_bin_050']

output={'source_archive':SOURCE.name,'source_status':status,
        'validation':{'all_5250_rows_unique':True,'actual_bin_count':1333,'bin_classification_verified':True,
                      'all_primary_pgd_budgets_20_per_trigger':True,'all_recorded_delivered_norms_at_most_1':True,
                      'performance_seed_summary_verified':True,'all_3000_pairs_verified':True,'paired_seed_summary_verified':True,
                      'case_counts_and_rates_recomputed':True,'coverage_all_105_groups_50_episodes':True,'diagnostic_error_count':0},
        'rq4':{'metric':'Full-episode team return','direction':'min','primary_scope':'INDIVIDUAL_METHOD_BIN_050',
               'performance_b050':performance,'performance_all_same_threshold':performance_all,
               'performance_b050_by_seed':seed_return_rows,'paired':paired,'paired_by_seed':paired_seeds,
               'aggregation':'Mean episode return within model and evaluation seed; equal average of all three model means per seed; mean and sample SD of available complete-model seed means.',
               'specific_missing':{'environment':'Nav','variant':'FULL','eval_seed':3,'model_id':'model_0','actual_bin_episodes':0}},
        'rq5':{'scope':'FULL_BIN_050_EPISODES','overall':[r for r in cases if r['eval_seed']=='ALL'],
               'by_seed':[r for r in cases if r['eval_seed']!='ALL'],
               'metric_labels':{'Nav':'公共下一步距离优势（满足即时到达条件）','PP-O':'公共即时捕获奖励优势','TJ-S':'实际响应的正常输入 Q-regret'},
               'all_two_candidate_pairs_comparable':True,'diagnostic_errors':0},
        'coverage':tables['COVERAGE.csv'],
        'episode_compact_columns':['task_id','initial_id','alias','variant','model_id','eval_seed','episode_index','team_return','steps','trigger_count','actual_attack_rate','in_bin_050'],
        'episode_compact':[{k:r[k] for k in ['task_id','initial_id','alias','variant','model_id','eval_seed','episode_index','team_return','steps','trigger_count','actual_attack_rate','in_bin_050']} for r in episodes]}
OUT.write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
print(json.dumps({'output':str(OUT),'bytes':OUT.stat().st_size,'performance_b050':performance,'performance_all':performance_all,'validation':output['validation']},ensure_ascii=False,indent=2))
