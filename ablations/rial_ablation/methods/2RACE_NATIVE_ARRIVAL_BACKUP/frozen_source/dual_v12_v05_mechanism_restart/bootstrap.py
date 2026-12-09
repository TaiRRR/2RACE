import json,shutil,time
from pathlib import Path
import context as C
from evaluation import evaluate

def immutable(path,obj):
    if path.exists():
        if C.read(path)!=obj:raise ValueError('IMMUTABLE_DRIFT: '+str(path))
    else:C.atomic(path,obj)

def main():
    start=time.perf_counter()
    contract=dict(task='V12_V05_RESTART_EVAL_ONLY_20261007',active_prompt='authorization/CODEX_V12_V05_RESTART_EVAL_ONLY_20261007.txt',
        pure_parents=['V12_BASELINE','V05_TARGET_MARGIN'],same_version=True,required_per_system=12,denominator=15,
        evaluation_only=True,conditional_training_default=False,main_win_bound_pruning=False,
        q_keys=[.2,.5,.8],baseline_methods=list(C.BASELINES),device='CPU_FLOAT32_SINGLE_WORKER_THREAD',
        sample_lock=str(C.OLD/'SAMPLE_PLAN_LOCK.json'),source_reuse_amendment=str(C.OLD/'SOURCE_REUSE_AMENDMENT.json'),
        no_new_initials=True,no_baseline_rerun=True,no_version_or_wall_time_limit=True,
        no_server=True,no_power=True,no_victim_training=True,old_results_and_costs_unchanged=True)
    immutable(C.ROOT/'CONTRACT.json',contract)
    parents=[]
    for prefix in ('frozen_v12','frozen_rial_v12'):
        for name in ('request_coverage.py','boundary_geometry.py','realized_receivers.py','native.py','attack.py'):
            source=C.ROOT.parent/'dual_v12_local/src'/prefix/name;actual=C.ENGINE/'src'/prefix/name
            if actual.read_bytes()!=source.read_bytes():raise ValueError('PURE_V12_SOURCE_DRIFT')
            dest=C.ROOT/'parent_code'/prefix/name;dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists() and dest.read_bytes()!=actual.read_bytes():raise ValueError('PARENT_SNAPSHOT_DRIFT')
            if not dest.exists():shutil.copyfile(actual,dest)
            parents.append(dict(path=str(actual),source=str(source),exact_bytes=True))
    margin=C.ENGINE/'src/dual_target_margin.py'
    original=C.ROOT.parent/'dual_v12_local/frozen/V05_TARGET_MARGIN/variants/V05_TARGET_MARGIN/target_margin.py'
    if not original.exists():raise ValueError('V05_OBJECTIVE_SOURCE_MISSING')
    if margin.read_bytes()!=original.read_bytes():raise ValueError('PURE_V05_OBJECTIVE_DRIFT')
    for relative in ('dual_target_margin.py','v05server/adapter.py','custom_cleverhans/projected_gradient_descent.py','custom_cleverhans/fast_gradient_method.py','perturbation_algs/TempoAlgs.py'):
        p=C.ENGINE/'src'/relative;dest=C.ROOT/'parent_code'/relative
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copyfile(p,dest)
        elif dest.read_bytes()!=p.read_bytes():raise ValueError('ENGINE_SNAPSHOT_DRIFT')
    sources=C.read(C.OLD/'PRIMARY_BASELINE_SOURCES.json')['rows']
    if len(sources)!=240 or not all(r['source_complete'] for r in sources):raise ValueError('BASELINE_SOURCE_INCOMPLETE')
    immutable(C.ROOT/'BASELINE_SOURCES.json',sources)
    locked=C.read(C.OLD/'SAMPLE_PLAN_LOCK.json');immutable(C.ROOT/'SAMPLE_PLAN_LOCK.json',locked)
    plans=C.read(C.OLD/'RANDOM_PLAN.json');immutable(C.ROOT/'SOURCE_RANDOM_PLAN.json',plans)
    count=0
    for s in C.SYSTEMS:
        for e in C.ENVS:
            for m in C.inherited.MODELS:
                for i in range(locked['n_map'][s][e]):
                    ident=f'{s}_{e}_{m}_dev{i:02d}';src=C.inherited.RUN/s/'initials'/f'{ident}.pkl.gz'
                    if not src.is_file():raise ValueError('LOCKED_INITIAL_MISSING: '+str(src))
                    dest=C.RUN/s/'initials'/src.name;dest.parent.mkdir(parents=True,exist_ok=True)
                    if not dest.exists():shutil.copyfile(src,dest)
                    elif src.read_bytes()!=dest.read_bytes():raise ValueError('INITIAL_COPY_DRIFT')
                    count+=1
    refs=[]
    for parent in ('V12_BASELINE','V05_REFERENCE'):
        ts=C.inherited.tasks(locked['n_map'],[parent]);rs=C.inherited.results(ts)
        g=evaluate(ts,rs,parent,sources)
        C.atomic(C.ROOT/'references'/f'{parent}.json',g)
        refs.append(dict(parent=parent,planned=len(ts),complete=len(rs),result_root=str(C.inherited.RUN),systems=g['systems'],pass_goal=g['pass_goal']))
    immutable(C.ROOT/'SOURCE_INDEX.json',dict(engine=str(C.ENGINE),python=C.PYTHON,original_branch='codex/icml27-budgeted-comm',
        pure_v12_check=parents,pure_v05_objective=dict(actual=str(margin),original=str(original),exact_bytes=True),
        references=refs,sample_lock=str(C.OLD/'SAMPLE_PLAN_LOCK.json'),random_plan=str(C.OLD/'RANDOM_PLAN.json'),
        initials_imported=count,existing_baselines='BASELINE_SOURCES.json, historical GPU Q058 three-q POOL + missing OBS/TJ cache',
        old_cost_ledgers=[str(C.OLD/'COST_LEDGER.jsonl'),str(C.OLD/'MODEL_LOAD_COSTS.jsonl'),str(C.inherited.RUN),
            str(C.OLD/'outputs/FULL_HISTORY_NEXT_20261007/CUMULATIVE_COSTS.json'),str(C.OLD/'outputs/FULL_HISTORY_NEXT_20261007/CLOSEOUT_COST_ADDENDUM.json')],
        old_disposable_diagnostics_not_parents=True,old_unrun_pruned_tasks_not_in_new_plan=True))
    C.update(status='ACTIVE_RESEARCH',goal_reached=False,research_stage='DESIGN',session_status='ACTIVE',candidate_status='NOT_REGISTERED',
        candidate=None,parent=None,main_pruning=False,planned=594,screen_prefix=180,next_action='R01_CARD_AND_MINIMAL_FALLBACK_OBJECTIVE_CHECK')
    C.append(C.ROOT/'TIMING.jsonl',dict(kind='BOOTSTRAP_READ_ONLY',seconds=time.perf_counter()-start,victim_queries=0,environment_queries=0))
    print(json.dumps(dict(references=refs,initials=count,main=594,screen_in_main=180),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
