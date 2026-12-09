import copy,time,traceback
from pathlib import Path
import numpy as np
from .storage import atomic,read,read_trajectory,lock,utc
from .plan import ENVIRONMENTS,H,VERSION,random_identity

def smoke(run):
    from .processes import live_processes,record_process
    from .models import Meter
    run=Path(run).resolve()
    with lock(run/'COORDINATOR.lock'):
        if live_processes(run):raise RuntimeError('RUN_HAS_LIVE_IDENTIFIED_PROCESSES')
        if (run/'STOP.json').exists():
            dst=run/'stop_history'/f'{time.time_ns()}.json';dst.parent.mkdir(exist_ok=True)
            (run/'STOP.json').replace(dst)
        if (run/'SMOKE_PASS.json').exists():
            dst=run/'smoke_pass_history'/f'{time.time_ns()}.json';dst.parent.mkdir(exist_ok=True)
            (run/'SMOKE_PASS.json').replace(dst)
        record_process(run,'smoke')
        meter=Meter();start=time.perf_counter();attempt=f'{time.time_ns()}'
        state=dict(status='RUNNING',scope='technical smoke only; includes model/fixture/episode work',started_utc=utc())
        atomic(run/'smoke_attempts'/f'{attempt}.json',state)
        try:
            _smoke(run,meter,start)
            state['status']='COMPLETE'
        except BaseException as e:
            state.update(status='INTERRUPTED' if isinstance(e,(KeyboardInterrupt,SystemExit,InterruptedError)) else 'FAILED',error=repr(e),traceback=traceback.format_exc())
            raise
        finally:
            state.update(costs=dict(meter.counts),wall_seconds=time.perf_counter()-start,finished_utc=utc(),
                         accounting='This attempt overlaps episode records. Do not add those again. Failed attempts remain charged.')
            atomic(run/'smoke_attempts'/f'{attempt}.json',state)

def _smoke(run,m,start,technical_cpu=False):
    from .device import guard
    from .models import load
    from .episode import run_episode
    from frozen_rial_v12.runtime import equal
    import torch
    run=Path(run)
    binding=(dict(device_binding_id='LOCAL_CPU_TECHNICAL_ONLY',gpu_uuid='NOT_RUN',logical_device='cpu',physical_gpu_index=None)
             if technical_cpu else guard(run))
    device='cpu' if technical_cpu else 'cuda:0'
    model_receipts=[];episode_rows=[];controls=[]
    root=run/'smoke';root.mkdir(parents=True,exist_ok=True)
    from .numerical import check_r3
    numerical=check_r3(device)
    atomic(run/('LOCAL_R3_CHECK.json' if technical_cpu else 'JW_ZERO_WEIGHT_R3_GPU_CHECK.json'),
           dict(numerical,**{k:binding[k] for k in ('gpu_uuid','torch_version','torch_cuda_build','current_driver') if k in binding}))
    for alias in ENVIRONMENTS:
        for mi in range(3):
            if (run/'STOP.json').exists():raise InterruptedError('SMOKE_GRACEFUL_STOP_BETWEEN_TASKS')
            pub,env=load(alias,f'model_{mi}',device,m,technical_cpu=technical_cpu)
            x=torch.as_tensor(env.observation[pub.agents[0]],dtype=torch.float32,device=device).detach().requires_grad_(True)
            q=pub.native.get_action_logits(x);g=torch.autograd.grad(q.sum(),x)[0]
            assert q.shape==(pub.layout.q_outputs,) and torch.isfinite(g).all() and float(g.norm())>0
            model_receipts.append(dict(source=pub.source,q=q.detach().cpu().tolist(),gradient_norm=float(g.norm())))
            if mi:continue
            plan=random_identity(alias,'model_0',0,technical=True)
            methods=['CLEAN','JM','JW','CBTS','MMR','ML','NS','VL','ST','V12']
            for method in methods:
                if (run/'STOP.json').exists():raise InterruptedError('SMOKE_GRACEFUL_STOP_BETWEEN_TASKS')
                task=dict(config_id=f'SMOKE_{alias}_{method}',environment=alias,native_environment=ENVIRONMENTS[alias],model_id='model_0',method=method,
                    q=None if method=='CLEAN' else .2,episodes=1,horizon=H[alias],version=VERSION,initial_id=f'SMOKE_{alias}_model_0_0000',episode_index=0,
                    task_id=f'SMOKE_{alias}_{method}',role='TECHNICAL_SMOKE')
                row=run_episode(pub,env,root,task,plan,binding,keep_semantic=method!='V12');episode_rows.append(row)
                if method!='V12':
                    if (run/'STOP.json').exists():raise InterruptedError('SMOKE_GRACEFUL_STOP_BETWEEN_TASKS')
                    ref=dict(task,task_id=task['task_id']+'_REFERENCE',role='TECHNICAL_REFERENCE')
                    rr=run_episode(pub,env,root,ref,plan,binding,reference=True,keep_semantic=True)
                    left=read_trajectory(root,row)['semantic'];right=read_trajectory(root,rr)['semantic']
                    assert equal(left,right),('NATIVE_REFERENCE_MISMATCH',alias,method)
                    controls.append(dict(environment=alias,method=method,status='PASS',steps=len(left)))


    atomic(run/'SMOKE_RESULTS.json',dict(models=model_receipts,controls=controls,costs=dict(m.counts),wall_seconds=time.perf_counter()-start,
          steps_per_environment={a:sum(r['steps_count'] for r in episode_rows if r['task']['environment']==a) for a in ENVIRONMENTS},
          raw_bytes=sum(p.stat().st_size for p in root.rglob('*') if p.is_file()),not_main_results=True))
    from .forecast import install_production_policy
    install_production_policy(run,episode_rows)
    atomic(run/('LOCAL_TECHNICAL_PASS.json' if technical_cpu else 'SMOKE_PASS.json'),dict(status='PASS',gpu_uuid=binding['gpu_uuid'],method_version=VERSION,all_15_models=True,
           native_controls=len(controls),main_results=0,numeric_scope='CPU/CUDA finite fixtures, not IEEE certificate'))
