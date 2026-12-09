import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from .common import ROOT, atomic_json, read_json, read_jsonl, now
from .store import Store
from .gpu import bind

def process_identity(pid):
    if sys.platform!='linux':return {'pid':pid,'platform':sys.platform}
    p=Path('/proc')/str(pid)

    stat=(p/'stat').read_text();start=stat[stat.rfind(')')+2:].split()[19]
    return dict(pid=pid,start_ticks=start,cmdline=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace'))

def same_process(identity):
    try:
        current=process_identity(identity['pid'])
        return current.get('start_ticks')==identity.get('start_ticks') and (identity.get('pending_exec') or current.get('cmdline')==identity.get('cmdline'))
    except (OSError,KeyError,ValueError):return False

class NativeWorker:
    def __init__(self,run_root,env):self.run_root=run_root;self.env=env;self.child=None;self.key=None;self.log=None
    def close(self):
        if self.child:
            if self.child.poll() is None:
                self.child.stdin.write('{"command":"quit"}\n');self.child.stdin.flush();self.child.wait(timeout=60)
            self.child=None
        if self.log:self.log.close();self.log=None
    def execute(self,task,directory):
        key='obs' if task['suite']=='obs_rial' else task['environment']
        if key!=self.key or self.child is None or self.child.poll() is not None:
            self.close();self.key=key

            interpreter='edge' if key=='leo' else key
            executable=ROOT/'.venvs'/interpreter/'bin/python'
            if not executable.is_file():raise RuntimeError('Missing isolated interpreter: '+str(executable))
            self.log=(self.run_root/'worker_native.log').open('a',encoding='utf-8')
            self.env['TMC_EXPECTED_COORDINATOR_PID']=str(os.getpid())
            self.child=subprocess.Popen([str(executable),'-m','launcher.backend_worker'],cwd=ROOT,env=self.env,
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,encoding='utf-8',bufsize=1)
            atomic_json(self.run_root/'native_worker.json',dict(process_identity(self.child.pid),interpreter=key,parent_pid=os.getpid()))
        self.child.stdin.write(json.dumps(dict(task=task,run_root=str(self.run_root),attempt_dir=str(directory)))+'\n');self.child.stdin.flush()
        line=self.child.stdout.readline()
        if not line:raise RuntimeError('Native worker exited before response')
        result=json.loads(line)
        if not result['ok']:raise RuntimeError(result['error'])
        return result['result']

def run(run_root):
    run_root=Path(run_root).resolve()
    if sys.platform!='linux':raise RuntimeError('Native server execution is Linux-only; local build has zero native episodes')
    manifest=read_json(run_root/'run.json')
    if manifest.get('authorization')!='--confirm-server-run':raise RuntimeError('Missing explicit authorization')
    tasks=list(read_jsonl(run_root/'tasks.jsonl'));store=Store(run_root,tasks)
    env,binding=bind(run_root);worker=NativeWorker(run_root,env)
    env['PYTHONPATH']=str(ROOT)+os.pathsep+str(ROOT/'src');env['PYTHONNOUSERSITE']='1'
    for name,relative in {'TMPDIR':'tmp','TMP':'tmp','TEMP':'tmp','MPLCONFIGDIR':'.cache/matplotlib',
        'KERAS_HOME':'.cache/keras','TORCH_HOME':'.cache/torch','XDG_CACHE_HOME':'.cache'}.items():
        path=ROOT/relative;path.mkdir(parents=True,exist_ok=True);env[name]=str(path)
    identity=dict(process_identity(os.getpid()),run_id=run_root.name,run_root=str(run_root),release_id=manifest['release_id'])
    atomic_json(run_root/'owner.json',identity);atomic_json(ROOT/'runs/worker.lock',identity)
    stopping=False
    blocked_groups={}
    pending_resources=set()
    def request_stop(*_):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,request_stop)

    signal.signal(signal.SIGHUP,signal.SIG_IGN);signal.signal(signal.SIGINT,signal.SIG_IGN)
    try:
        for task in tasks:
            if task['task_id'] in store.committed:continue
            queue=task['suite'] if task['suite']=='obs_rial' else 'tmc-'+task['environment']
            resource_group='obs_rial' if task['suite']=='obs_rial' else task['environment']
            if manifest.get('technical_campaign') and resource_group not in manifest['allowed_resource_groups']:
                pending_resources.add(resource_group);continue
            if queue in blocked_groups:continue
            if stopping or (run_root/'STOP_REQUEST.json').exists():
                store.snapshot(state='STOPPED');return
            task=dict(task,device_binding=binding)
            try:
                if task['suite']=='tmc' and (task['phase'] in ('train_attacker','validate_attacker','evaluate') or task.get('technical_group')=='post_training'):
                    from suites.tmc_compact.runner import aggregate_calibration
                    task['calibration_checkpoint']=str(aggregate_calibration(run_root,task,store.committed,store.tasks))
                if task['suite']=='tmc' and (task['phase']=='evaluate' or task.get('technical_group')=='post_training'):
                    from suites.tmc_compact.runner import freeze
                    freeze(run_root,task,store.committed,store.tasks)
                if store.recover_result(task):continue
                recovered=store.recovery_boundary(task)
                if recovered:
                    payload=worker.execute(task,recovered)
                    if not payload.get('recovered_from_backend_receipt') and payload.get('native_episode_started_in_this_attempt') is not False:
                        raise RuntimeError('Boundary recovery must prove zero new physical episodes')
                    store.commit(task,recovered,payload);continue
            except Exception as exc:
                blocked_groups[queue]=dict(task_id=task['task_id'],pre_native_error=str(exc))
                atomic_json(run_root/'blocked_queues.json',blocked_groups);continue
            success=False
            for retry in range(2):


                try:
                    if store.recover_result(task):success=True;break
                    boundary=store.recovery_boundary(task)
                    if boundary:
                        payload=worker.execute(task,boundary)
                        if not payload.get('recovered_from_backend_receipt') and payload.get('native_episode_started_in_this_attempt') is not False:
                            raise RuntimeError('Metadata recovery cannot start a new native episode')
                        store.commit(task,boundary,payload);success=True;break
                except Exception as exc:
                    blocked_groups[queue]=dict(task_id=task['task_id'],recovery_error=str(exc));break
                try:directory=store.begin(task)
                except RuntimeError as exc:
                    blocked_groups[queue]=dict(task_id=task['task_id'],error=str(exc));break
                try:
                    if task['phase']=='technical':
                        from .smoke import charge_technical
                        charge_technical(task,directory)
                    payload=worker.execute(task,directory)
                    store.commit(task,directory,payload);success=True;break
                except Exception as exc:
                    store.failure(task,directory,exc)

                    if any(word in str(exc) for word in ('Missing','RESOURCE','mismatch','Calibration','TEST_ONLY','checkpoint','configuration','RETRY_LIMIT','uncommitted','boundary')):break
            if not success:
                blocked_groups[queue]=task['task_id']
                atomic_json(run_root/'blocked_queues.json',blocked_groups)
                continue
        state='FAILED' if blocked_groups else ('RESOURCE_INCOMPLETE' if pending_resources else 'COMPLETE')
        store.snapshot(state=state,message='See blocked_queues.json' if blocked_groups else None)
    except Exception:
        store.snapshot(state='FAILED',message='Coordinator failed; inspect retained log');raise
    finally:
        try:worker.close()
        except Exception:
            store.snapshot(state='FAILED',message='Native child cleanup failed; retain lock and process identity');raise
        lock=ROOT/'runs/worker.lock'
        if lock.exists() and read_json(lock).get('pid')==os.getpid():
            atomic_json(run_root/'owner_finished.json',dict(identity,finished_utc=now()))
            lock.unlink()

if __name__=='__main__':run(sys.argv[1])
