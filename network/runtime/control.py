from __future__ import annotations
import argparse
from collections import Counter
import csv
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from supplement.state import (CAMPAIGN, GPU_UUID, atomic, read, utc, kernel_lock,
                              process_identity, is_live, recover, publish)
from supplement.plan import build_tasks, freeze

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'runs' / CAMPAIGN


def paths():
    home = Path.home()
    values = dict(
        package_root=ROOT,
        full_root=Path(os.environ.get('TMC_FULL_ROOT',str(ROOT.parent/'base_framework'))),
        legacy_root=Path(os.environ.get('TMC_LEGACY_ROOT',str(ROOT.parent/'base_framework'))),
        applications_root=Path(os.environ.get('TMC_APPLICATIONS_ROOT',str(ROOT))),
        obs_root=Path(os.environ.get('TMC_OBS_PACKAGE_ROOT',str(ROOT.parents[1]/'cooperative'/'2race_eval'))))
    values = {key:value.resolve() for key,value in values.items()}
    for key,value in values.items():
        if key == 'package_root':
            continue
        if value == RUN or value in RUN.parents or RUN in value.parents:
            raise ValueError('New campaign output overlaps old resource root: '+key)
    return values


def update(**fields):
    p = RUN/'progress.json'
    old = read(p) if p.is_file() else {}
    old.update(fields,updated_utc=utc())
    atomic(p,old)


def bind_gpu():
    global GPU_UUID
    gpu_idx = os.environ.get('TMC_GPU_INDEX', '0')
    query = subprocess.run(['nvidia-smi','--query-gpu=index,uuid,name',
        '--format=csv,noheader'],check=True,capture_output=True,text=True,timeout=15)
    matches = [r for r in csv.reader(query.stdout.splitlines()) if r and r[0].strip()==gpu_idx]
    if len(matches)!=1:
        raise RuntimeError(f'Physical GPU{gpu_idx} identity could not be resolved')
    GPU_UUID = matches[0][1].strip()
    os.environ['TMC_GPU_UUID'] = GPU_UUID
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = GPU_UUID
    import supplement.state as state_module
    state_module.GPU_UUID = GPU_UUID
    return dict(physical_index=int(gpu_idx),physical_uuid=GPU_UUID,process_device='cuda:0',
        name=matches[0][2].strip(),sharing='ALLOWED',recorded_utc=utc())

def python_for(task, resources):
    env = task['environment']
    if env == 'edge':
        key='TMC_EDGE_PYTHON'; default=resources['full_root']/'.venvs/edge/bin/python'
    elif env == 'leo':
        key='TMC_LEO_ATTACK_PYTHON'; default=resources['legacy_root']/'.venvs/edge/bin/python'
    else:
        key='TMC_OBS_PYTHON'; default=resources['legacy_root']/'.venvs/obs/bin/python'
    interpreter = Path(os.environ.get(key,str(default)))
    if not interpreter.is_file():
        raise FileNotFoundError(str(interpreter))
    return interpreter


def worker_environment(task, attempt, resources, fd):
    name='full' if task['environment']=='edge' else 'legacy' if task['environment']=='leo' else 'obs'
    original=resources['full_root' if name=='full' else 'legacy_root' if name=='legacy' else 'obs_root']
    cache=RUN/'runtime_cache';temp=attempt/'tmp'
    for p in (temp,cache/'cuda',cache/'xdg',cache/'matplotlib',cache/'numba'):
        p.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU_UUID,PYTHONDONTWRITEBYTECODE='1',
        PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        NUMEXPR_NUM_THREADS='1',TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1',
        CUBLAS_WORKSPACE_CONFIG=':4096:8',
        PYTHONPATH=os.pathsep.join(map(str,[ROOT/'native'/name/'src',ROOT/'native'/name,ROOT,original])),
        TMC_APP_LOCK_FDS=str(fd),TMC_RUN_ROOT=str(RUN),
        TMC_FULL_RESOURCE_ROOT=str(resources['full_root']),
        TMC_LEGACY_RESOURCE_ROOT=str(resources['legacy_root']),
        TMC_SUPPLEMENT_ROOT=str(ROOT),TMC_SUPPLEMENT_CAMPAIGN=CAMPAIGN,
        TMC_LEO_GPU_REVISION='RTX3090_SERVER_LEO_GPU_FIX3_R1',
        LEO_PYTHON=os.environ.get('TMC_LEO_PYTHON',str(resources['legacy_root']/'.venvs/leo_gpu/bin/python')),
        TMPDIR=str(temp),TMP=str(temp),TEMP=str(temp),CUDA_CACHE_PATH=str(cache/'cuda'),
        XDG_CACHE_HOME=str(cache/'xdg'),MPLCONFIGDIR=str(cache/'matplotlib'),NUMBA_CACHE_DIR=str(cache/'numba'))
    env['TMC_GPU_UUID'] = GPU_UUID
    env['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    env['PYTHONFAULTHANDLER'] = '1'

    for key in ('TMC_LEO_TRIAL_DEADLINE_MONOTONIC','TMC_LEO_FIX2_TRIAL'):
        env.pop(key,None)
    return env


def next_attempt(task):
    parent=RUN/'attempts'/task['task_id'];parent.mkdir(parents=True,exist_ok=True)
    previous=sorted(parent.glob('attempt_*'))
    for out in previous:
        p=out/'attempt.json'
        if p.is_file():
            record=read(p)
            if record.get('status')=='RUNNING':
                record.update(status='INTERRUPTED',interruption_observed_utc=utc())
                atomic(p,record)
    number=max([int(p.name.split('_')[-1]) for p in previous]+[0])+1
    out=parent/f'attempt_{number:03d}';out.mkdir()
    return out,number


def relay_progress(attempt):
    candidates=[attempt/'step_progress.json',attempt/'leo_step_progress.json']
    available=[p for p in candidates if p.is_file()]
    if not available:
        return
    path=max(available,key=lambda p:p.stat().st_mtime_ns)
    try:
        row=read(path)
    except (OSError,ValueError):
        return
    update(step=row.get('cycle_completed'),total_steps=row.get('total_cycles'),
           stage=row.get('stage'),step_updated_utc=row.get('updated_utc'))


def coordinator(fd):
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    def boundary_stop(*_):
        atomic(RUN/'STOP.json',dict(reason='own_coordinator_signal',utc=utc()))
    signal.signal(signal.SIGTERM,boundary_stop)
    try:
        tasks=build_tasks();resources=paths();freeze(RUN,tasks,resources)
        atomic(RUN/'owner.json',dict(coordinator=process_identity(os.getpid()),child=None))
        done=set();counts=Counter();configs=Counter();training={}
        for task in tasks:
            result=recover(RUN,task)
            if result is not None:
                done.add(task['task_id']);counts[task['scope']]+=1;configs[task['config_id']]+=1
                if task['phase']=='train_victim':
                    key=(task['environment'],task['victim_seed'])
                    entry=training.setdefault(key,dict(rows=[]))
                    entry.update(task=task,result=result)
                    entry['rows'].append(dict(episode=task['episode_index']+1,
                        checkpoint=result['checkpoint'],task_id=task['task_id']))
        update(status='STARTING',registered_total=len(tasks),completed=len(done),
               by_scope=dict(counts),current=None,error=None)
        if len(done)!=len(tasks):
            atomic(RUN/'device.json',bind_gpu())
        from supplement.retention import retain
        for entry in training.values():
            retain(RUN,entry['task'],entry['result'],keep=3,recovered=entry['rows'])
        for task in tasks:
            if task['task_id'] in done:
                continue
            if (RUN/'STOP.json').is_file():
                update(status='STOPPED',current=None);return 0
            attempt,number=next_attempt(task)
            request=dict(task=task,attempt=number,attempt_dir=str(attempt),run_root=str(RUN),
                         paths={k:str(v) for k,v in resources.items()})
            atomic(attempt/'request.json',request)
            update(status='RUNNING',current=task,attempt_dir=str(attempt),step=0,
                total_steps=task.get('resolved',{}).get('H',task.get('horizon')),
                stage='native_initialize',completed=len(done),by_scope=dict(counts),
                config_done=configs[task['config_id']],error=None)
            with (attempt/'worker.log').open('ab',buffering=0) as log:
                child=subprocess.Popen([str(python_for(task,resources)),'-B',str(ROOT/'worker.py'),
                    '--request',str(attempt/'request.json')],cwd=ROOT,
                    env=worker_environment(task,attempt,resources,fd),stdin=subprocess.DEVNULL,
                    stdout=log,stderr=log,pass_fds=(fd,))
                atomic(RUN/'owner.json',dict(coordinator=process_identity(os.getpid()),
                                            child=process_identity(child.pid)))
                while child.poll() is None:
                    relay_progress(attempt)
                    time.sleep(1)
                rc=child.returncode
            atomic(RUN/'owner.json',dict(coordinator=process_identity(os.getpid()),child=None))
            complete=attempt/'complete.json'
            if complete.is_file():
                result=publish(RUN,task,complete)
                done.add(task['task_id']);counts[task['scope']]+=1;configs[task['config_id']]+=1
                if task['phase']=='train_victim':
                    retain(RUN,task,result,keep=3)
                update(completed=len(done),by_scope=dict(counts),config_done=configs[task['config_id']],
                       step=result.get('steps_count'),stage='COMMITTED')
            if not complete.is_file():
                error=read(attempt/'error.json') if (attempt/'error.json').is_file() else dict(message=f'worker exit {rc}')
                update(status='FAILED',error=error)
                return rc or 2

        from supplement.exporter import export
        export(RUN,tasks,ROOT)
        update(status='COMPLETE',completed=len(done),current=None,error=None)
        return 0
    except BaseException as error:
        traceback.print_exc()
        update(status='FAILED',error=dict(type=type(error).__name__,message=str(error),utc=utc()))
        return 2
    finally:
        atomic(RUN/'owner.json',dict(coordinator=None,child=None,finished_utc=utc()))
        os.close(fd)


def start(attach=True):
    RUN.mkdir(parents=True,exist_ok=True)
    fd=kernel_lock(RUN/'worker.lock')
    if fd is None:
        print('当前补充队列已运行，直接进入监控。',flush=True)
    else:
        try:
            owner=read(RUN/'owner.json') if (RUN/'owner.json').is_file() else {}
            if any(is_live(owner.get(k)) for k in ('coordinator','child')):
                raise RuntimeError('A live worker for this campaign still owns unfinished work')
            tasks=build_tasks();freeze(RUN,tasks,paths())
            stop=RUN/'STOP.json'
            if stop.exists():
                folder=RUN/'stop_history';folder.mkdir(exist_ok=True)
                os.replace(stop,folder/(str(time.time_ns())+'.json'))
            update(status='STARTING',registered_total=len(tasks),current=None,error=None)
            with (RUN/'launcher.log').open('ab',buffering=0) as log:
                process=subprocess.Popen([sys.executable,'-B',str(ROOT/'control.py'),
                    '_coordinator','--lock-fd',str(fd)],cwd=ROOT,stdin=subprocess.DEVNULL,
                    stdout=log,stderr=log,start_new_session=True,pass_fds=(fd,))
            print(f'补充实验已启动/恢复：PID {process.pid}，共 {len(tasks)} 个新增回合。',flush=True)
        finally:
            os.close(fd)
    if attach:
        monitor()


def monitor(once=False):
    try:
        while True:
            p=RUN/'progress.json';row=read(p) if p.is_file() else {}
            task=row.get('current') or {}
            if not once and sys.stdout.isatty():
                print('\033[2J\033[H',end='')
            print(CAMPAIGN,flush=True)
            print('状态:',row.get('status','STARTING'),
                  '  已完成:',row.get('completed',0),'/',row.get('registered_total','…'))
            if task:
                model=task.get('model_id',task.get('victim_seed',''))
                print('任务:',task.get('scope'),task.get('phase'),task.get('method'),
                      '模型/seed:',model,'负载:',task.get('load','—'),'q:',task.get('q','—'))
                print('当前回合:',task.get('episode_index',0)+1,
                      '  步数:',row.get('step',0),'/',row.get('total_steps','—'),
                      '  阶段:',row.get('stage',''))
            if row.get('status')=='FAILED':
                print('记录:',RUN/'progress.json')
                print('详情:',(row.get('error') or {}).get('message',''))
            print('更新时间:',row.get('updated_utc','—'))
            print('Ctrl+C 只退出监控；任务在后台继续。',flush=True)
            if once or row.get('status') in ('COMPLETE','FAILED','STOPPED'):
                return
            time.sleep(5)
    except KeyboardInterrupt:
        print('\n已退出监控；后台任务继续运行。')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('start','resume','monitor','stop','export','plan','_coordinator'))
    parser.add_argument('--detach',action='store_true')
    parser.add_argument('--once',action='store_true')
    parser.add_argument('--lock-fd',type=int)
    args=parser.parse_args()
    if args.command in ('start','resume'):
        start(attach=not args.detach)
    elif args.command=='monitor':
        monitor(args.once)
    elif args.command=='stop':
        atomic(RUN/'STOP.json',dict(reason='user_boundary_stop',utc=utc()))
        print('将在当前完整回合提交后停止。')
    elif args.command=='export':
        from supplement.exporter import export
        print(export(RUN,build_tasks(),ROOT))
    elif args.command=='plan':
        from supplement.plan import summary
        import json
        print(json.dumps(summary(build_tasks()),ensure_ascii=False,indent=2))
    elif args.lock_fd is not None:
        return coordinator(args.lock_fd)
    else:
        raise ValueError('Coordinator requires its inherited kernel lock')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
