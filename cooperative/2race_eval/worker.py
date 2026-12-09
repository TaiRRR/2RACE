from __future__ import annotations
import argparse
from collections import Counter
import copy
import gzip
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback
from control import ROOT, RUN, METHODS, atomic, read, digest, update_progress, utc

MODULES={'2RACE':'nav_native_backup_candidate'}


def plain(x):
    if hasattr(x,'detach'):return x.detach().cpu().tolist()
    if hasattr(x,'tolist'):return x.tolist()
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [plain(v) for v in x]
    if isinstance(x,Path):return str(x)
    return x


def random_plan(task):
    import numpy as np
    seed=task['random_seed']
    def draw(role,t=0):return int(np.random.SeedSequence([seed,role,t]).generate_state(1)[0])
    return {'namespace':'OBS_RIAL_R04_R31_FORMAL250_NEW_PLAN_V1','initial_id':task['initial_id'],
            'registered_seed':seed,'reset_seed':draw(0),'future_seed':draw(1),
            'search':[dict(BASE=draw(2,t),ALT=draw(3,t),SELECTION=draw(4,t)) for t in range(task['horizon'])],
            'keys_exclude':'method/q/attempt/PID/worker order','historical_pairing':'HISTORICAL_UNPAIRED'}


def reset_state(env):
    e=env.env
    names=('step_num','done','uncaught_prey','total_fail_catch','dist_to_goal','at_goal','prev_pos',
           'active_agents','agent_route','agent_progress','agent_duration','collisions','complete_routes')
    out={k:plain(getattr(e,k)) for k in names if hasattr(e,k)}
    s=getattr(e,'state',None)
    if s is not None and not callable(s):
        out['native_state']={k:plain(getattr(s,k)) for k in ('agent_positions','landmark_positions','bounded') if hasattr(s,k)}
    return out


def mechanism_scalars(data):
    fixed={'selection','q','candidates','normal_actions','normal_signature','normal_receiver_input'}
    out={}
    for key,v in data.items():
        if key in fixed:continue
        if isinstance(v,(str,bool,int,float)) or v is None:out[key]=v
        elif isinstance(v,dict):
            scalars={k:plain(x) for k,x in v.items() if x is None or isinstance(x,(str,bool,int,float))}
            if scalars:out[key]=scalars
    return out


def load_runtime(first,device,baseline_root):
    import torch
    import numpy as np
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('Existing OBS venv has no usable CUDA build or visible GPU1. No CPU fallback.')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=device['physical_uuid']:
        raise RuntimeError('GPU1 visibility mismatch')
    method=first['method'];short=first['method_short']
    if short not in METHODS or METHODS[short]!=method:
        raise ValueError('Task method identity does not match the fixed 2RACE binding')
    method_root=ROOT/'methods'/short
    engine=method_root/'e'
    project=method_root/'p'
    for required in (engine/'src',project,method_root/'b/core.py',
                     project/'context.py',project/(MODULES[short]+'.py'),
                     engine/'profiles'/first['system']/'MODEL_INDEX.json'):
        if not required.exists():
            raise FileNotFoundError('Short-path package file missing: '+str(required))

    sys.path.insert(0,str(engine/'src'));sys.path.insert(0,str(project))
    module=importlib.import_module(MODULES[first['method_short']])
    if module.PROPOSAL!=method:raise ValueError('Wrong frozen proposal')
    ms=module.install(first['system'])
    if ms['methods'].execute.__module__!=module.__name__:
        raise ValueError('Wrong installed decision dispatcher')
    if ms['episode'].execute is not ms['methods'].execute:
        raise ValueError('Episode and method dispatcher differ')

    profile=engine/'profiles'/first['system']
    index=read(profile/'MODEL_INDEX.json')
    entry=next(x for x in index if x['environment']==first['environment'] and x['model_id']==first['model_id'])
    packaged=profile/entry['path'];live=Path(baseline_root)/first['model_path']
    if not live.is_file():raise FileNotFoundError('Baseline weight missing: '+str(live))
    model_hash=digest(packaged)
    if digest(live)!=model_hash:raise ValueError('Bundled victim differs from the actual baseline weight: '+str(live))
    meter=ms['models'].Meter()
    public,prototype=ms['models'].load(first['alias'],first['model_id'],'cuda:0',meter)
    public.active_algorithm=method
    expected=read(ROOT/'data/MODEL_BINDINGS.json')[f"{first['system']}/{first['environment']}/{first['model_id']}"]
    cfg=copy.deepcopy(expected['config']);cfg['msg']['enumerate_actions']=False
    if public.source['parameters']!=cfg:raise ValueError('Native environment configuration differs from baseline')
    if public.layout.horizon!=first['horizon']:raise ValueError('Native horizon differs from baseline')
    binding=dict(device,torch_version=torch.__version__,torch_cuda_build=torch.version.cuda,
                 model_sha256=model_hash,baseline_model=str(live),model_source=entry,
                 method_module=module.__name__,method_module_sha256=digest(project/(module.__name__+'.py')),
                 runtime='original R1 evaluation runner; relocated files and two filesystem-binding helpers only',
                 path_layout_revision='OBS_RIAL_SHORTPATH_BINDING_R1_20261104',
                 method_source_root=str(project),engine_source_root=str(engine))
    import utils
    rng=importlib.import_module(('v12eval' if first['system']=='OBS' else 'rial_eval')+'.rng').IsolatedRNG
    native=importlib.import_module(('frozen_v12' if first['system']=='OBS' else 'frozen_rial_v12')+'.native')
    return ms,public,cfg,utils.create_env,rng,native,binding


def evaluate(task,ms,public,cfg,factory,RNG,native,binding,progress):
    import numpy as np
    import torch
    tid=task['task_id'];parent=RUN/'attempts'/tid;parent.mkdir(parents=True,exist_ok=True)
    num=max([int(p.name.split('_')[-1]) for p in parent.glob('attempt_*') if p.is_dir()]+[0])+1
    attempt=parent/f'attempt_{num:03d}';attempt.mkdir()
    start=time.perf_counter();m=public.meter;before=Counter(m.counts);plan=random_plan(task)
    state={'task':task,'attempt':num,'status':'RUNNING','started_utc':utc(),'last_completed_step':None,
           'random_plan':plan,'costs':{},'device':binding}
    atomic(attempt/'attempt.json',state)
    public.active_algorithm=task['method'];ms['models'].set_q(public,task['q'])
    if public.phis['weighted']!=task['phi']:raise ValueError('Model-specific weighted phi differs from captured baseline')
    env=None;trace_path=attempt/'steps.jsonl.gz';count=0;G=0.;totals=Counter();previous={};maxnorm=0.
    last_update=0.
    try:

        with RNG(plan['reset_seed']).use():
            env,width,agents,msg,actions=factory('TrafficJunctionEnv' if task['alias'].startswith('TJ') else 'PredatorPreyEnv',copy.deepcopy(cfg))
        m.add('environment_factory_calls');m.add('factory_reset_calls',2);m.add('physical_episode_starts')
        if width!=public.layout.width or tuple(agents)!=public.agents or msg!=public.layout.message:
            raise ValueError('Model/environment layout mismatch')
        with RNG(plan['reset_seed']).use():obs,_=env.reset()
        m.add('registered_reset_calls')
        atomic(attempt/'initial_identity.json',{'observations':plain(obs),'messages':plain(env.message),
                  'actual_reset_state':reset_state(env),'random_plan':plan,'model_sha256':binding['model_sha256']})
        future=RNG(plan['future_seed'])
        with gzip.open(trace_path,'wt',encoding='utf-8',compresslevel=3) as stream:
            while True:
                t=env.env.step_num
                if not 0<=t<task['horizon']:raise ValueError('Unexpected environment timestep')
                previous_cost=Counter(m.counts)
                delivered,data=ms['methods'].execute(public,obs,plan['search'][t],'V12',reference=False,t=t)
                native.frozen(public)
                for agent in public.agents:
                    if not np.array_equal(np.asarray(obs[agent])[:public.layout.physical],env.env.get_observation(agent)):
                        raise ValueError('Attack edited physical observation')
                if sum(c['iterations'] for c in data['candidates'])!=20*int(data['trigger']):
                    raise ValueError('Primary construction budget changed')
                selected=None
                if data.get('chosen') is not None and data.get('candidates'):
                    c=data['candidates'][data['chosen']]
                    if c['point'] is not None:
                        r=c.get('receiver',data['receiver']);base=np.asarray(obs[r],np.float32)
                        norm=native.check(base,c['point'],public.layout,c['slot'])[0]
                        if norm>1.:raise ValueError('Delivered perturbation violates original L2<=1')
                        maxnorm=max(maxnorm,norm)
                        lo=public.layout.physical+c['slot']*public.layout.message
                        selected={'receiver':r,'slot':c['slot'],'norm':norm,
                                  'legal_message':plain(c['point'][lo:lo+public.layout.message]),
                                  'iterations':c['iterations'],'known_normal_option':bool(c.get('known_normal_option'))}
                normal=data['normal_actions']
                if task['system']=='RIAL':
                    normal_response=native.response(normal,public.agents,public.layout)
                    actual_response=native.response(delivered,public.agents,public.layout)
                    message_changed=int(normal_response['discrete_msg_index']!=actual_response['discrete_msg_index'])
                    joint_changed=int(normal_response['joint_index']!=actual_response['joint_index'])
                    totals['message_changed']+=message_changed;totals['joint_changed']+=joint_changed
                else:
                    normal_response=native.response(normal,public.agents);actual_response=native.response(delivered,public.agents)
                m.add('environment_steps')
                with future.use():nxt,reward,terminated,truncated,_=env.step(delivered)
                reward=float(reward)
                if not math.isfinite(reward):raise ValueError('Nonfinite native reward')
                G+=reward;count+=1
                metric=ms['episode'].task_metric(env,task['alias'],reward,previous);previous=metric
                for k in ('trigger','sent','env_changed','full_changed','merge','two_choice'):
                    totals[k]+=int(data[k])
                if task['alias']=='Nav':totals['S1']+=metric['agents_at_goal'];totals['S2']+=metric['g2']
                if task['alias'].startswith('TJ'):totals['time_penalty_total']+=metric['time_penalty']
                stream.write(json.dumps(plain({'t':t,'reward':reward,'terminated':bool(terminated),'truncated':bool(truncated),
                    'metric':metric,'normal_response':normal_response,'actual_response':actual_response,
                    'selected_input':selected,'chosen':data.get('chosen'),'trigger':bool(data['trigger']),
                    'costs':dict(m.counts-previous_cost),'mechanism':mechanism_scalars(data)}),
                    ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
                obs=nxt
                now=time.monotonic()
                if now-last_update>=5:
                    state.update(last_completed_step=t,costs=dict(m.counts-before),elapsed_seconds=time.perf_counter()-start)
                    atomic(attempt/'attempt.json',state)
                    update_progress(status='RUNNING',current=task,step=count,**progress)
                    stream.flush();last_update=now
                if terminated or truncated:break
        if count!=env.env.step_num or (count!=task['horizon'] and not terminated):raise ValueError('Incomplete native tail')
        with trace_path.open('rb') as f:os.fsync(f.fileno())
        native.frozen(public)
        result={'status':'COMPLETE','task':task,'attempt':num,'team_return':G,'steps_count':count,
                'attacked_step':totals['trigger'],'rho':totals['trigger']/count,
                'nonzero_deliveries':totals['sent'],'action_changed':totals['env_changed'],
                'mechanism':dict(totals),'metrics':previous,'maximum_delivered_norm':maxnorm,
                'costs':dict(m.counts-before),'elapsed_seconds':time.perf_counter()-start,
                'phi':public.phis['weighted'],'source':plain(public.source),'device':binding,
                'physical_tail_complete':True,'training_updates':0,'victim_updates':0,
                'trajectory':str(trace_path.relative_to(RUN)),
                'trajectory_scope':'passive scalar, actual responses and selected legal input; not full gradient/raw replay',
                'initial_identity':str((attempt/'initial_identity.json').relative_to(RUN)),
                'random_plan':plan,'completed_utc':utc(),
                'baseline_pairing':'registered R04/R31 plan reused; verify saved initial identity for any paired claim',
                'historical_eight_baselines_pairing':'HISTORICAL_UNPAIRED'}

        atomic(RUN/'results'/(tid+'.json'),result)
        state.update(status='COMPLETE',costs=result['costs'],elapsed_seconds=result['elapsed_seconds'],finished_utc=utc())
        atomic(attempt/'attempt.json',state)
        print('COMPLETE',tid,'G=',G,flush=True)
        return result
    except BaseException as e:
        if not (RUN/'results'/(tid+'.json')).exists():
            state.update(status='FAILED' if not isinstance(e,(KeyboardInterrupt,SystemExit)) else 'INTERRUPTED',
                         error=repr(e),traceback=traceback.format_exc(),costs=dict(m.counts-before),
                         elapsed_seconds=time.perf_counter()-start,finished_utc=utc(),unflushed_cost='UNKNOWN_AFTER_LAST_DURABLE_RECORD')
            atomic(attempt/'attempt.json',state)
        raise
    finally:
        if env is not None and hasattr(env,'close'):
            try:env.close()
            except Exception:pass


def main():
    a=argparse.ArgumentParser();a.add_argument('--group',required=True);args=a.parse_args()
    group=read(args.group);ts=group['tasks'];first=ts[0]
    def signal_stop(*_):atomic(RUN/'STOP.json',{'requested_utc':utc(),'reason':'worker_signal_boundary_stop'})
    signal.signal(signal.SIGTERM,signal_stop);signal.signal(signal.SIGHUP,signal.SIG_IGN)
    done=set(group['done_ids']);completed=group['done_total'];by_bench=Counter(group['by_benchmark'])
    try:
        update_progress(status='RUNNING',current=first,step=0,completed=completed,by_benchmark=dict(by_bench),config_done=0)
        ms,public,cfg,factory,rng,native,binding=load_runtime(first,group['device'],group['baseline_root'])
        atomic(RUN/'groups'/(group['key'].replace('|','__')+'_model.json'),
               {'device':binding,'loaded_utc':utc(),'loading_costs':dict(public.meter.counts)})
        config_done=Counter(t['config_id'] for t in ts if t['task_id'] in done)
        for task in ts:
            if (RUN/'STOP.json').exists():break
            if task['task_id'] in done:continue
            progress={'completed':completed,'by_benchmark':dict(by_bench),'config_done':config_done[task['config_id']]}
            update_progress(status='RUNNING',current=task,step=0,**progress)
            evaluate(task,ms,public,cfg,factory,rng,native,binding,progress)
            completed+=1;by_bench[task['alias']]+=1;config_done[task['config_id']]+=1
            update_progress(status='RUNNING',current=task,step=task['horizon'],completed=completed,
                            by_benchmark=dict(by_bench),config_done=config_done[task['config_id']])
        return 0
    except BaseException as e:
        traceback.print_exc()
        error={'type':type(e).__name__,'message':str(e),'group':group['key'],'utc':utc(),'traceback':traceback.format_exc()}
        atomic(RUN/'last_error.json',error);update_progress(status='FAILED',error=error)
        return 2


if __name__=='__main__':raise SystemExit(main())
