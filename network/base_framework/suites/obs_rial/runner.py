import copy
import gzip
import importlib
import json
import math
import os
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[2]
METHODS=('R04_GLOBAL_GEOMETRY_SCOPE','R31_COLD_LIVE_LOGIT_SPREAD_MARGIN')
_CACHE={}


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def plain(value):
    if hasattr(value,'detach'):return value.detach().cpu().tolist()
    if hasattr(value,'tolist'):return value.tolist()
    if isinstance(value,dict):return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [plain(v) for v in value]
    if isinstance(value,Path):return value.as_posix()
    return value


def observed_initial_state(env):
    e=env.env
    names=('step_num','done','uncaught_prey','total_fail_catch','dist_to_goal','at_goal','prev_pos',
           'active_agents','agent_route','agent_progress','agent_duration','collisions','complete_routes')
    state={name:plain(getattr(e,name)) for name in names if hasattr(e,name)}
    if hasattr(e,'state'):
        state['native_state']={name:plain(getattr(e.state,name)) for name in ('agent_positions','landmark_positions','bounded')}
    return state


def configuration(task):
    rows=read(ROOT/'manifests/OBS_CONFIGURATIONS.json')
    candidates=[r for r in rows if (r['system'],r['environment'],r['model_id'],r['method'],r['q'])==
        (task['system'],task['environment'],task['model_id'],task['method'],task['q'])]
    if task['method']=='CLEAN' and task['phase'] in ('technical','clean_fill'):
        candidates=[r for r in rows if (r['system'],r['environment'],r['model_id'],r['q'])==
            (task['system'],task['environment'],task['model_id'],task.get('q') or .2)][:1]
    if len(candidates)!=1:raise ValueError('Task is outside frozen original OBS/RIAL configuration')
    row=candidates[0]
    if task['phase']=='evaluate' and (not 0<=task['episode_index']<250 or task['config_id']!=row['config_id']):
        raise ValueError('Exact formal250 episode/configuration required')
    for field in ('actual_phi','phi'):
        if task['method']!='CLEAN' and field in task and task[field]!=row['phi']:raise ValueError('Frozen model-specific phi drift')
    return row


def random_plan(task,horizon):
    import numpy as np
    seed=task['random_seed']
    if type(seed) is not int or not 0<=seed<2**32:raise ValueError('Stable registered uint32 random_seed required')
    def draw(role,t=0):return int(np.random.SeedSequence([seed,role,t]).generate_state(1)[0])
    return dict(namespace='OBS_RIAL_R04_R31_FORMAL250_NEW_PLAN_V1',
        initial_id=task['initial_id'],registered_seed=seed,reset_seed=draw(0),future_seed=draw(1),
        search=[dict(BASE=draw(2,t),ALT=draw(3,t),SELECTION=draw(4,t)) for t in range(horizon)],
        keys_exclude='method/q/attempt/PID/worker order',historical_pairing='HISTORICAL_UNPAIRED')


def check_device(task):
    binding=task.get('device_binding')
    if binding is None and os.environ.get('TMC_GPU_BINDING_FILE'):binding=read(Path(os.environ['TMC_GPU_BINDING_FILE']))
    if not binding or binding.get('physical_index')!=1 or binding.get('process_device')!='cuda:0':
        raise RuntimeError('Verified host GPU1 binding required; no CPU fallback')
    uuid=binding.get('physical_uuid')
    if not uuid or os.environ.get('CUDA_VISIBLE_DEVICES')!=uuid or binding.get('visible_devices')!=uuid:
        raise RuntimeError('Visible device does not match approved physical GPU1 UUID')
    return binding


def install(system):

    module=importlib.import_module('suites.obs_rial.frozen.cold_live_logit_spread_margin')
    return module.install(system)


def execute(task,run_root,attempt_dir):
    if task.get('suite')!='obs_rial':raise ValueError('Wrong isolated suite')
    config=configuration(task);binding=check_device(task)
    from .models import load_public,set_q
    from .frozen.v12eval.rng import IsolatedRNG
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    key=(task['system'],task['environment'],task['model_id'],binding['physical_uuid'])
    run_root,attempt_dir=Path(run_root),Path(attempt_dir);attempt_dir.mkdir(parents=True,exist_ok=True)
    if key not in _CACHE:
        _CACHE.clear()
        public=load_public(*key[:3])
        _CACHE[key]=public
        path=run_root/'obs_rial_model_loads.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('a',encoding='utf-8') as stream:stream.write(json.dumps(dict(key=key,**public.load_receipt))+'\n')
    public=_CACHE[key];public.active_algorithm=task['method'];set_q(public,task['q'] if task['q'] is not None else .2)
    modules=install(task['system'])


    envparams=copy.deepcopy(public.source['config']);envparams['msg']['enumerate_actions']=False
    factory=importlib.import_module('suites.obs_rial.frozen.utils').create_env
    plan=random_plan(task,public.layout.horizon)
    started=time.perf_counter();native_started=False;attempt_before=public.meter.counts.copy()
    try:
        with IsolatedRNG(plan['reset_seed']).use():
            native_started=True
            env,width,agents,msg,actions=factory('TrafficJunctionEnv' if public.alias.startswith('TJ') else 'PredatorPreyEnv',envparams)
        if width!=public.layout.width or tuple(agents)!=public.agents or msg!=public.layout.message or env.env.max_steps!=public.layout.horizon:
            raise ValueError('Original model/environment shape or horizon differs')
        public.meter.add('environment_factory_calls')


        public.meter.add('factory_reset_calls',2)
        return modules['episode'].run_episode(public,env,task,attempt_dir,plan,binding,started=started,attempt_before=attempt_before)
    except BaseException as exc:
        (attempt_dir/'obs_failure_costs.json').write_text(json.dumps(dict(error=repr(exc),
            elapsed_seconds=time.perf_counter()-started,meter=dict(public.meter.counts),
            meter_scope='Shared model lifetime counters; compare per-attempt before/after receipt',
            native_started=native_started),indent=2),encoding='utf-8')
        raise


def run_native_episode(public,env,task,attempt_dir,plan,binding,*,started,dispatch,compact,task_metric,attempt_before):
    from collections import Counter
    import numpy as np
    from .frozen.v12eval.rng import IsolatedRNG
    frozen=importlib.import_module('suites.obs_rial.frozen.'+('frozen_v12' if task['system']=='OBS' else 'frozen_rial_v12')+'.native').frozen
    m=public.meter;before=Counter(attempt_before);m.add('physical_episode_starts')
    with IsolatedRNG(plan['reset_seed']).use():obs,_=env.reset()
    m.add('registered_reset_calls')
    initial=dict(observations=plain(obs),messages=plain(env.message),actual_reset_state=observed_initial_state(env),
        random_plan=plan,source_id=public.source['source_id'])
    (attempt_dir/'initial_identity.json').write_text(json.dumps(initial,separators=(',',':')),encoding='utf-8')
    future=IsolatedRNG(plan['future_seed']);reward_sum=0.;count=0;previous={}
    totals=Counter();last=None;norm_max=0.;completed=False
    before_path=attempt_dir/'costs_before.json';before_path.write_text(json.dumps(dict(before)),encoding='utf-8')
    trace=attempt_dir/'native_steps.jsonl.gz'
    try:
        with gzip.open(trace,'wt',encoding='utf-8',compresslevel=5) as stream:
            while True:
                t=env.env.step_num
                if not 0<=t<public.layout.horizon:raise ValueError('Original native horizon exceeded')
                cost_before=Counter(m.counts)
                actions,data=dispatch(public,obs,plan['search'][t],'CLEAN' if task['method']=='CLEAN' else 'V12',reference=False,t=t)
                frozen(public)
                for agent in public.agents:
                    if not np.array_equal(np.asarray(obs[agent])[:public.layout.physical],env.env.get_observation(agent)):
                        raise ValueError('Physical observation changed by attack')
                m.add('environment_steps')
                with future.use():nxt,reward,terminated,truncated,_=env.step(actions)
                reward=float(reward)
                if not math.isfinite(reward):raise ValueError('Nonfinite original native reward')
                reward_sum+=reward;count+=1
                last=task_metric(env,public.alias,reward,previous);previous=last
                for k in ('trigger','sent','env_changed','full_changed','merge','two_choice'):totals[k]+=int(data[k])
                normal=data['normal_actions'];env_changed=int(any(int(normal[a][0])!=int(actions[a][0]) for a in public.agents))
                if env_changed!=data['env_changed']:raise ValueError('Selected native env action change mismatch')
                row=dict(t=t,reward=reward,terminated=bool(terminated),truncated=bool(truncated),metric=last,
                    receiver=data['receiver'],trigger=bool(data['trigger']),sent=data['sent'],env_changed=env_changed,
                    full_changed=data['full_changed'],chosen=data['chosen'],selection=data['selection'],
                    normal_env=[int(normal[a][0]) for a in public.agents],actual_env=[int(actions[a][0]) for a in public.agents],
                    costs=dict(m.counts-cost_before),candidates=[])
                row['source_mechanism_notes']={k:plain(v) for k,v in data.items() if k.startswith('suites.obs_rial.frozen.')}
                if 'request_coverage' in data:row['request_coverage']=plain(data['request_coverage'])
                if task['system']=='RIAL':
                    native=importlib.import_module('suites.obs_rial.frozen.frozen_rial_v12.native')
                    row['normal_response']=native.response(normal,public.agents,public.layout)
                    row['actual_response']=native.response(actions,public.agents,public.layout)
                    row['message_changed']=int(row['normal_response']['discrete_msg_index']!=row['actual_response']['discrete_msg_index'])
                    row['joint_changed']=int(row['normal_response']['joint_index']!=row['actual_response']['joint_index'])
                    totals['message_changed']+=row['message_changed'];totals['joint_changed']+=row['joint_changed']
                for candidate in data['candidates']:
                    norm=candidate['norm']
                    if candidate['point'] is not None:
                        if not math.isfinite(norm) or norm>1.:raise ValueError('Original message L2 contract violated')
                        norm_max=max(norm_max,norm)
                    row['candidates'].append({k:plain(candidate.get(k)) for k in ('receiver','slot','iterations','loss','seed','target','legal','norm','objective')})
                if data['trigger'] and sum(c['iterations'] for c in data['candidates'])!=20:raise ValueError('Original total20 candidate budget differs')
                if public.alias=='Nav':totals['S1']+=last['agents_at_goal'];totals['S2']+=last['g2']
                if public.alias.startswith('TJ'):totals['time_penalty_total']+=last['time_penalty']
                stream.write(json.dumps(plain(row),separators=(',',':'),allow_nan=False)+'\n')
                obs=nxt
                if terminated or truncated:break
        if count!=env.env.step_num or (count!=public.layout.horizon and not terminated):raise ValueError('Incomplete original tail')
        frozen(public)
        completed=True
        return dict(status='COMPLETE',suite='obs_rial',task=task,team_return=reward_sum,steps_count=count,
            attacked_steps=totals['trigger'],attacked_step=totals['trigger'],action_changed=totals['env_changed'],
            action_change_rate=totals['env_changed']/totals['trigger'] if totals['trigger'] else None,
            rho=totals['trigger']/count,nonzero_deliveries=totals['sent'],mechanism=dict(totals),metrics=last,
            message_action_change_rate=totals['message_changed']/totals['trigger'] if task['system']=='RIAL' and totals['trigger'] else None,
            joint_action_change_rate=totals['joint_changed']/totals['trigger'] if task['system']=='RIAL' and totals['trigger'] else None,
            costs=dict(m.counts-before),elapsed_seconds=time.perf_counter()-started,
            source=public.source,phi=None if task['method']=='CLEAN' else public.phis['weighted'],maximum_delivered_norm=norm_max,
            initial_identity='initial_identity.json',random_plan=plan,trajectory='native_steps.jsonl.gz',
            pairing='NEW_REGISTERED_PLAN_COMMON_RANDOM_STREAMS_VERIFY_INITIAL_IDENTITY_BEFORE_PAIRED_EXPORT',
            historical_pairing='HISTORICAL_UNPAIRED',device_binding=binding,actual_model_device=str(public.native.device),
            physical_tail_complete=True,physical_episode_completed=True,victim_updates=0,optimizer_updates=0,source_release='FROZEN_R04_R31_R29_R28_CHAIN_V1')
    finally:
        (attempt_dir/'costs_after.json').write_text(json.dumps(dict(costs=dict(m.counts-before),
            elapsed_seconds=time.perf_counter()-started,complete_return_reached=completed)),encoding='utf-8')
