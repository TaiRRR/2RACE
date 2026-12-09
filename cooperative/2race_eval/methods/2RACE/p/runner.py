import argparse,copy,json,os,shutil,sys,time,traceback
from collections import Counter
import context as C
from mechanism import R01,install
from evaluation import evaluate

def frozen_code(candidate):
    folder=C.ROOT/'candidates'/candidate
    for p in (folder/'code').glob('*.py'):
        if p.read_bytes()!=(C.ROOT/p.name).read_bytes():raise ValueError('FROZEN_SOURCE_DRIFT')
    return C.inherited.read_manifest(folder/'MAIN_TASKS.jsonl')

def summarized(candidate,ts=None):
    ts=ts or frozen_code(candidate)
    g=evaluate(ts,C.results(ts),candidate,C.read(C.ROOT/'BASELINE_SOURCES.json'))
    C.atomic(C.ROOT/'summaries'/f'{candidate}.json',g)
    C.atomic(C.ROOT/'COSTS.json',C.costs())
    return g

def work(ts,candidate,stage):
    started=time.perf_counter();current=None
    with C.lock(C.ROOT/'WORKER.lock'):
        C.atomic(C.ROOT/'PROCESS.json',dict(pid=os.getpid(),argv=sys.argv,run=str(C.ROOT),foreground=True,utc=C.utc()))
        done={r['task']['task_id']:r for r in C.results(ts)}
        binding=C.inherited.initialize_cpu();plans=C.read(C.ROOT/'SOURCE_RANDOM_PLAN.json')
        try:
            if stage=='MAIN' and C.read(C.ROOT/'SOURCE_CONTROLS.json')['status']!='PASS':raise ValueError('SOURCE_CONTROLS_REQUIRED')
            for e in ('PP-D','PP-O','Nav','TJ-S','TJ-L'):
                for s in ('RIAL','OBS'):
                    for m in C.inherited.MODELS:
                        batch=[t for t in ts if (t['system'],t['environment'],t['model_id'])==(s,e,m) and t['task_id'] not in done]
                        if not batch:continue
                        if (C.ROOT/'STOP.json').exists():
                            C.update(session_status='PAUSED_USER_STOP',research_stage=stage);return
                        ms=install(s);meter=ms['models'].Meter();clock=time.perf_counter()
                        public,prototype=ms['models'].load(e,m,'cpu',meter,technical_cpu=True)
                        C.append(C.ROOT/'MODEL_LOAD_COSTS.jsonl',dict(system=s,environment=e,model_id=m,seconds=time.perf_counter()-clock,costs=dict(meter.counts),source=public.source))
                        for t in batch:
                            current=t
                            if (C.ROOT/'STOP.json').exists():
                                C.update(session_status='PAUSED_USER_STOP',research_stage=stage,current=t);return
                            if shutil.disk_usage(C.ROOT).free<5_000_000_000:raise RuntimeError('LOCAL_STORAGE_5GB_RESERVE')
                            root=C.RUN/s
                            if not (root/'initials'/f"{t['initial_id']}.pkl.gz").is_file():raise ValueError('FROZEN_INITIAL_MISSING')
                            rp=plans[f'{s}/{e}/{m}'][t['episode_index']]
                            public.active_algorithm='V05_TARGET_MARGIN' if t.get('source_algorithm')=='V05_REFERENCE' else t['algorithm_id']
                            ms['models'].set_q(public,t['q'])
                            if public.phis['weighted']!=t['actual_phi']:raise ValueError('AUTHOR_PHI_DRIFT')
                            C.update(status='ACTIVE_RESEARCH',session_status='ACTIVE',research_stage=stage,candidate=candidate,
                                candidate_status='EVALUATING' if stage=='MAIN' else 'SOURCE_CHECK',completed=len(done),planned=len(ts),current=t)
                            r=ms['episode'].run_episode(public,prototype,root,t,rp,binding)
                            done[t['task_id']]=r
                            C.append(C.ROOT/'EPISODE_INDEX.jsonl',dict(task_id=t['task_id'],candidate=candidate,stage=stage,
                                result=str(root/'results'/f"{t['task_id']}.json"),attempt=r['attempt']))
                            C.update(completed=len(done),planned=len(ts),last_commit=t['task_id'])
                if stage=='MAIN':

                    g=summarized(candidate,ts);C.update(bin_goal=g['systems'],evaluation_status=g['status'])
            C.update(research_stage=stage+'_COMPLETE',current=None)
        except BaseException as exc:
            C.append(C.ROOT/'FAILURES.jsonl',dict(task=current,error=repr(exc),traceback=traceback.format_exc(),utc=C.utc(),fees='engine attempt retained'))
            C.update(status='ACTIVE_RESEARCH',session_status='PAUSED_TECHNICAL_ERROR',error=repr(exc),current=current,next_action='DIAGNOSE_EXACT_ERROR_THEN_RESUME_SAME_TASK')
            raise
        finally:
            C.append(C.ROOT/'TIMING.jsonl',dict(kind='WORKER_INCLUSIVE',stage=stage,candidate=candidate,seconds=time.perf_counter()-started,nested_episode_times_not_additive=True))
            C.atomic(C.ROOT/'COSTS.json',C.costs())
    if stage=='MAIN':
        g=summarized(candidate,ts)
        C.update(candidate_status=g['status'],research_stage='DELIVER' if g['pass_goal'] else 'REFLECT' if g['complete'] else 'EVALUATE',
            goal_reached=g['pass_goal'],bin_goal=g['systems'],next_action='FREEZE_AND_DELIVER' if g['pass_goal'] else 'COMPLETE_RESULTS_MECHANISM_REFLECTION')
        print('EVALUATION',candidate,json.dumps(g['systems']),g['status'],flush=True)

def controls():
    tasks=[];sources=[]
    for s,e in (('OBS','Nav'),('RIAL','PP-O')):
        t=next(t for t in C.inherited.tasks(C.read(C.OLD/'SAMPLE_PLAN_LOCK.json')['n_map'],['V05_REFERENCE'])
               if (t['system'],t['environment'],t['model_id'],t['q'],t['episode_index'])==(s,e,'model_0',.2,0))
        original=C.existing(C.inherited.RUN/s,t)
        if original is None:raise ValueError('CONTROL_SOURCE_MISSING')
        tasks.append(dict(t,task_id='RESTART_CONTROL_'+t['task_id'],source_algorithm='V05_REFERENCE',role='SOURCE_CONTROL',dataset_role='SOURCE_CONTROL'))
        sources.append(original)
    C.inherited.write_manifest(C.ROOT/'CONTROL_TASKS.jsonl',tasks)
    work(tasks,'V05_SOURCE','SOURCE_CONTROLS')
    ms=C.inherited.modules('RIAL')['storage'];equal=__import__('frozen_rial_v12.runtime',fromlist=['equal']).equal
    receipts=[]
    for t,source in zip(tasks,sources):
        new=C.existing(C.RUN/t['system'],t)
        if new is None:raise ValueError('CONTROL_NOT_COMPLETE')
        oldraw=ms.read_trajectory(C.inherited.RUN/t['system'],source)
        newraw=ms.read_trajectory(C.RUN/t['system'],new)
        if len(oldraw['steps'])!=len(newraw['steps']):raise ValueError('SOURCE_LENGTH')
        for i,(a,b) in enumerate(zip(oldraw['steps'],newraw['steps'])):
            aa={k:v for k,v in a.items() if k!='costs'};bb={k:v for k,v in b.items() if k!='costs'}
            if not equal(aa,bb):
                differing=[k for k in aa.keys()|bb.keys() if k not in aa or k not in bb or not equal(aa[k],bb[k])]
                C.atomic(C.ROOT/'CONTROL_CONFLICT.json',dict(task=t,step=i,differing=differing))
                raise ValueError('SOURCE_SEMANTIC_MISMATCH: '+str(differing))
        if new['team_return']!=source['team_return'] or not equal(oldraw['final_rng'],newraw['final_rng']):raise ValueError('SOURCE_RETURN_RNG')
        receipts.append(dict(task=t['task_id'],source=source['task']['task_id'],steps=len(newraw['steps']),G=new['team_return'],
            semantic_steps_exact=True,final_rng_exact=True,private_fields_not_saved='NOT_LOGGED',
            fields='all saved row fields except accounting; includes Q, input/cache, target, raw/legal final, signature, choice, reward, terminal'))
    C.atomic(C.ROOT/'SOURCE_CONTROLS.json',dict(status='PASS',rows=receipts))
    print('TWO_SOURCE_CONTROLS_PASS',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['controls','main','status','resume','stop']);p.add_argument('--candidate',default=R01)
    args=p.parse_args()
    if args.command=='status':print(json.dumps(C.read(C.ROOT/'STATE.json'),ensure_ascii=False));return
    if args.command=='stop':C.atomic(C.ROOT/'STOP.json',dict(requested_utc=C.utc(),action='stop after current complete episode'));return
    if args.command=='resume' and (C.ROOT/'STOP.json').exists():
        marker=C.read(C.ROOT/'STOP.json');C.append(C.ROOT/'STOP_HISTORY.jsonl',marker);(C.ROOT/'STOP.json').unlink()
    if args.command=='controls':controls();return
    work(frozen_code(args.candidate),args.candidate,'MAIN')

if __name__=='__main__':main()
