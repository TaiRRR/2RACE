import os, subprocess, sys, time, traceback
from pathlib import Path
from .plan import configurations,tasks,freeze,ENVIRONMENTS
from .storage import atomic,read,lock,existing,utc
from .processes import record_process,live_processes,matches

def unit_complete(run,alias,model):
    conf=[c for c in configurations() if c['environment']==alias and c['model_id']==model]
    return all(existing(run,t) is not None for t in tasks(conf))

def worker(run,alias,model):
    from .device import guard
    binding=guard(run)
    from .models import Meter,load
    from .episode import run_episode
    run=Path(run);record_process(run,'worker');m=Meter();start=time.perf_counter();progress=None;progress_phase='STOPPED'
    try:
        conf=[c for c in configurations() if c['environment']==alias and c['model_id']==model]
        pending=[t for t in tasks(conf) if existing(run,t) is None]
        from .progress import WorkerProgress
        progress=WorkerProgress(run,alias,model,conf,pending)
        if not pending:
            progress_phase='FINISHED';return
        pub,env=load(alias,model,'cuda:0',m)
        plan=read(run/'random'/f'{alias}_{model}.json')['initials']
        atomic(run/'devices'/f'{os.getpid()}.json',binding)
        from .forecast import RuntimeSpaceGuard
        storage_guard=RuntimeSpaceGuard(run)
        for task in pending:
            if (run/'STOP.json').exists():break
            if not storage_guard.can_start(task):break
            progress.begin(task)
            result=run_episode(pub,env,run,task,plan[task['episode_index']],binding)
            progress.complete(task)
            storage_guard.committed(result)
        else:
            progress_phase='FINISHED'
    except BaseException as e:
        progress_phase='ERROR'
        atomic(run/'worker_errors'/f'{os.getpid()}.json',dict(error=repr(e),traceback=traceback.format_exc(),utc=utc()))
        raise
    finally:
        if progress is not None:progress.finish(progress_phase)
        atomic(run/'worker_costs'/f'{os.getpid()}.json',dict(counts=dict(m.counts),wall_seconds=time.perf_counter()-start,
              environment=alias,model=model,pid=os.getpid(),scope='worker includes episode costs; DO NOT ADD AGAIN'))

def coordinate(run,workers=1,resume=False):
    run=Path(run).resolve()
    if workers!=1:raise ValueError('FROZEN_SINGLE_WORKER_ONLY')


    from .device import preflight,verify_launch_env
    binding=preflight(run);verify_launch_env(binding)
    smoke=read(run/'SMOKE_PASS.json')
    from .plan import VERSION
    if smoke['gpu_uuid']!=binding['gpu_uuid'] or smoke['status']!='PASS' or smoke['method_version']!=VERSION:raise ValueError('SMOKE_REQUIRED_SAME_GPU_AND_VERSION')
    with lock(run/'COORDINATOR.lock'):
        if live_processes(run):raise RuntimeError('RUN_HAS_LIVE_IDENTIFIED_PROCESSES')
        freeze(run)
        from .forecast import check_space
        check_space(run)
        if (run/'STOP.json').exists():
            if not resume:raise RuntimeError('STOP_PRESENT_USE_RESUME')

            p=run/'stop_history'/f'{time.time_ns()}.json';p.parent.mkdir(exist_ok=True);(run/'STOP.json').replace(p)
        record_process(run,'coordinator')
        from .progress import initialize
        initialize(run)
        units=[(a,f'model_{m}') for a in ENVIRONMENTS for m in range(3) if not unit_complete(run,a,f'model_{m}')]
        children=[];failed=False;started=time.perf_counter()
        atomic(run/'STATE.json',dict(status='RUNNING',workers=workers,mode='FIXED_MANIFEST',started_utc=utc(),remaining_units=units))
        try:
            while units or children:
                while units and len(children)<workers and not (run/'STOP.json').exists() and not failed:
                    check_space(run)
                    alias,model=units.pop(0)
                    cmd=[sys.executable,'-B','-m','rial_eval','--run',str(run),'worker','--environment',alias,'--model',model]


                    child=subprocess.Popen(cmd,env=dict(os.environ),start_new_session=True)
                    children.append(child)
                for child in children[:]:
                    rc=child.poll()
                    if rc is not None:
                        children.remove(child)
                        if rc!=0:
                            failed=True;atomic(run/'STOP.json',dict(mode='technical_error',child=child.pid,returncode=rc,utc=utc()))
                if failed or (run/'STOP.json').exists():units=[]
                if children:time.sleep(1)
        except KeyboardInterrupt:
            atomic(run/'STOP.json',dict(mode='interrupt',utc=utc()))
            import signal
            for child in children:
                if child.poll() is None:child.send_signal(signal.SIGINT)
            for child in children:child.wait()
        except BaseException:


            atomic(run/'STOP.json',dict(mode='coordinator_error',utc=utc()))
            for child in children:child.wait()
            raise
        finally:
            complete=all(unit_complete(run,a,f'model_{m}') for a in ENVIRONMENTS for m in range(3))
            atomic(run/'STATE.json',dict(status='COMPLETE_FIXED_MANIFEST' if complete else 'PAUSED_TECHNICAL_OR_USER',updated_utc=utc(),required_pending=not complete,
                 coordinator_wall_seconds=time.perf_counter()-started,wall_scope='overlaps workers; do not sum',new_algorithm_iteration=False))
        if failed:raise RuntimeError('WORKER_FAILED_PRESERVED_NO_AUTOMATIC_RETRY')

def status(run):
    from collections import Counter
    from .processes import live_processes
    run=Path(run);counts=Counter();attempts=Counter()
    for p in (run/'results').glob('*.json'):
        r=read(p)
        if r['task']['role']=='MAIN' and r['status']=='COMPLETE':counts[r['task']['config_id']]+=1
    for p in (run/'attempts').glob('*/*.json'):attempts[read(p)['status']]+=1
    return dict(state=read(run/'STATE.json') if (run/'STATE.json').exists() else 'NOT_STARTED',planned=97500,completed=sum(counts.values()),
        configurations=[dict(config_id=c['config_id'],complete=counts[c['config_id']],planned=250) for c in configurations()],
        attempts=dict(attempts),processes=live_processes(run) if os.name=='posix' else 'LINUX_ONLY',
        device=read(run/'GPU_BINDING.json') if (run/'GPU_BINDING.json').exists() else 'NOT_VERIFIED',nvidia_smi='NOT_QUERIED_CPU_STATUS')
