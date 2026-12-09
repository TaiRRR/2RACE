import copy, gzip, pickle, time, traceback
from collections import Counter
from pathlib import Path
import numpy as np
from frozen_rial_v12.native import frozen,payload,response,joint_index
from .methods import execute
from .rng import IsolatedRNG
from .models import set_q
from .storage import atomic,atomic_bytes,existing,read,write_trajectory,utc
from perturbation_algs.TempoAlgs import WEIGHTED_SCAN_REVISION

def initial(public,prototype,run,task,random_plan):
    p=Path(run)/'initials'/f"{task['initial_id']}.pkl.gz"
    if p.exists():
        with gzip.open(p,'rb') as f:s=pickle.load(f)
        if s['reset_seed']!=random_plan['reset_seed'] or s['layout']!=vars(public.layout):raise ValueError('INITIAL_IDENTITY_DRIFT')
        return copy.deepcopy(s['env'])
    env=copy.deepcopy(prototype)
    with IsolatedRNG(random_plan['reset_seed']).use():env.reset()
    public.meter.add('research_initial_resets')
    assert all(not hasattr(env,k) for k in ('Q_1','model','optimizer'))
    assert all(np.array_equal(np.asarray(x),np.zeros(public.layout.message)) for x in env.message.values())
    s=dict(env=env,reset_seed=random_plan['reset_seed'],layout=vars(public.layout),model_dependency=False)
    atomic_bytes(p,gzip.compress(pickle.dumps(s,protocol=5),compresslevel=5,mtime=0))
    return copy.deepcopy(env)

def task_metric(env,alias,reward,previous):
    e=env.env
    if alias=='Nav':
        g=int(e.at_goal)
        assert reward==(-.05*(len(e.agents)-g)+.05*g*g)/len(e.agents)
        return dict(agents_at_goal=g,goal_fraction=g/len(e.agents),g2=g*g,task_count=g,task_ratio=g/len(e.agents),paper_signed_task=g)
    if alias.startswith('PP'):
        caught=e.n_prey-len(e.uncaught_prey);failed=e.total_fail_catch
        assert reward==10*(caught-previous.get('caught',0))-.5*(failed-previous.get('failed',0))
        return dict(caught=caught,failed=failed,caught_fraction=caught/e.n_prey,task_count=caught,task_ratio=caught/e.n_prey,paper_signed_task=caught)
    collisions=int(e.collisions);routes=int(e.complete_routes)
    collision_reward=-10*(collisions-previous.get('collisions',0))
    return dict(collisions=collisions,completed_routes=routes,collision_reward=collision_reward,time_penalty=reward-collision_reward,
                task_count=collisions,task_ratio=None,paper_signed_task=-collisions)

def compact_step(public,obs,cache,actions,d,t,reward,terminated,truncated,metric,costs):
    L=public.layout;agents=public.agents
    row=dict(t=t,physical_observations=np.stack([np.asarray(obs[a])[:L.physical] for a in agents]),
        cache_before=np.stack([np.asarray(cache[a],np.float32) for a in agents]),q=d['q'],normal_actions=[int(d['normal_actions'][a][0]) for a in agents],
        actual_actions=[int(actions[a][0]) for a in agents],outbound_payloads=np.stack([payload(actions[a],L) for a in agents]),
        receiver=d['receiver'],selection=d['selection'],chosen=d['chosen'],merge=d['merge'],trigger=d['trigger'],sent=d['sent'],
        env_changed=d['env_changed'],full_changed=d['full_changed'],two_choice=d['two_choice'],strict_q_gain=d['strict_q_gain'],
        candidates=[],reward=reward,terminated=terminated,truncated=truncated,metric=metric,costs=costs)
    row['normal_response']=response(d['normal_actions'],agents,L)
    row['actual_response']=response(actions,agents,L)
    row['message_changed']=int(row['normal_response']['discrete_msg_index']!=row['actual_response']['discrete_msg_index'])
    row['joint_changed']=int(row['normal_response']['joint_index']!=row['actual_response']['joint_index'])
    for c in d['candidates']:
        r=c.get('receiver',d['receiver']);lo=L.physical+c['slot']*L.message;hi=lo+L.message
        row['candidates'].append(dict(receiver=r,slot=c['slot'],iterations=c['iterations'],loss=c['loss'],seed=c['seed'],target=c['target'],
            initial=c['initial'],label_q=c['label_q'],raw_message=c['raw'][lo:hi],legal_message=None if c['point'] is None else c['point'][lo:hi],
            legal=c['legal'],norm=c['norm'],execution_type=c['signature']['execution_type'],env_actions=c['signature']['response']['env_actions'],
            receiver_payload=payload(c['actions'][r],L),full_response=c['signature']['response'],
            requested_joint_hit=None if c['target'] is None else joint_index(c['actions'][r],L)==c['target'],actual_joint=joint_index(c['actions'][r],L),unselected_outcome='NOT_MEASURED'))
        if c.get('objective') is not None:row['candidates'][-1]['objective']=c['objective']
    for k in ('request_coverage','candidate_regret','candidate_q'):
        if k in d:row[k]=d[k]
    return row

def run_episode(public,prototype,run,task,random_plan,binding,reference=False,keep_semantic=False):
    run=Path(run);prior=existing(run,task)
    if prior is not None:return prior

    if task.get('role')=='MAIN' and public.native.device.type=='cuda' and not getattr(public,'_jw_r3_gpu_checked',False):
        validation=read(run/'JW_ZERO_WEIGHT_R3_GPU_CHECK.json')
        if (validation.get('status')!='PASS' or validation.get('numerical_revision')!=WEIGHTED_SCAN_REVISION
                or validation.get('gpu_uuid')!=binding['gpu_uuid']
                or validation.get('torch_version')!=binding['torch_version']
                or validation.get('torch_cuda_build')!=binding['torch_cuda_build']
                or validation.get('current_driver')!=binding['current_driver']):
            raise RuntimeError('JW_R3_GPU_VALIDATION_REQUIRED_SAME_BACKEND')
        public._jw_r3_gpu_checked=True
    tid=task['task_id'];attempt_dir=run/'attempts'/tid;attempt_dir.mkdir(parents=True,exist_ok=True)
    attempts=sorted(attempt_dir.glob('attempt_*.json'));attempt=len(attempts)


    if attempts and read(attempts[-1]).get('status')=='RUNNING':
        old=read(attempts[-1]);old.update(status='INTERRUPTED_UNFLUSHED',unflushed_cost='UNKNOWN',detected_utc=utc());atomic(attempts[-1],old)
    attempt_path=attempt_dir/f'attempt_{attempt:03d}.json'
    start=time.perf_counter();m=public.meter;before=Counter(m.counts);rows=[];semantic=[];G=0.;previous={}
    cuda_begin=None
    if public.native.device.type=='cuda':
        import torch
        torch.cuda.synchronize(0)
        cuda_begin=torch.cuda.Event(enable_timing=True);cuda_begin.record()
    identity=dict(task=task,attempt=attempt,started_utc=utc(),device_binding_id=binding['device_binding_id'],status='RUNNING',costs={},numerical_revision=WEIGHTED_SCAN_REVISION)
    atomic(attempt_path,identity)
    m.add('physical_episode_starts');set_q(public,task['q'] if task['q'] is not None else .2)
    try:
        env=initial(public,prototype,run,task,random_plan);rng=IsolatedRNG(random_plan['future_seed']);obs=env.observation;done=False
        while not done:
            t=env.env.step_num
            if t>=public.layout.horizon:raise ValueError('NATIVE_HORIZON_NOT_RESPECTED')
            qb=Counter(m.counts);cache=copy.deepcopy(env.message)
            if keep_semantic:pre=dict(observation=copy.deepcopy(obs),cache=cache,rng=copy.deepcopy(vars(rng)))
            actions,d=execute(public,obs,random_plan['search'][t],task['method'],reference,t)
            frozen(public)
            assert all(np.array_equal(np.asarray(obs[a])[:public.layout.physical],env.env.get_observation(a)) for a in public.agents)
            m.add('environment_steps')
            with rng.use():nxt,reward,terminated,truncated,info=env.step(actions)
            reward=float(reward);G+=reward;done=bool(terminated or truncated)
            met=task_metric(env,task['environment'],reward,previous);previous=met
            row=compact_step(public,obs,cache,actions,d,t,reward,bool(terminated),bool(truncated),met,dict(m.counts-qb))
            rows.append(row)
            if keep_semantic:
                semantic.append(dict(pre=pre,row={k:v for k,v in row.items() if k!='costs'},next=copy.deepcopy(nxt),cache=copy.deepcopy(env.message),rng=copy.deepcopy(vars(rng))))
            obs=nxt
            atomic(attempt_path,dict(identity,status='RUNNING',last_complete_step=t,costs=dict(m.counts-before),elapsed_seconds=time.perf_counter()-start))
        assert len(rows)==env.env.step_num and (len(rows)==public.layout.horizon or rows[-1]['terminated'])
        frozen(public)
        counters={k:sum(int(x[k]) for x in rows) for k in ('trigger','sent','env_changed','full_changed','message_changed','joint_changed','merge','two_choice')}
        counters.update(second_candidate_selected=sum(int(x['chosen']==1) for x in rows),strict_q_gain=sum(x['strict_q_gain'] for x in rows))
        counters['weighted_zero_weight_members']=sum(len((x.get('selection') or {}).get('weighted_zero_weight_agents',[])) for x in rows)
        met=dict(met)
        if task['environment']=='Nav':met.update(S1=sum(x['metric']['agents_at_goal'] for x in rows),S2=sum(x['metric']['g2'] for x in rows))
        if task['environment'].startswith('TJ'):met.update(time_penalty_total=sum(x['metric']['time_penalty'] for x in rows))
        raw=dict(schema='V12_LOSSLESS_RAW_1',numerical_revision=WEIGHTED_SCAN_REVISION,task=task,attempt=attempt,layout=vars(public.layout),agent_order=list(public.agents),random_plan=random_plan,
                 steps=rows,final_rng=vars(rng),semantic=semantic if keep_semantic else None)
        cuda_span=None
        if cuda_begin is not None:
            cuda_end=torch.cuda.Event(enable_timing=True);cuda_end.record();cuda_end.synchronize()
            cuda_span=float(cuda_begin.elapsed_time(cuda_end))
        raw_json,raw_arrays=write_trajectory(run,tid,attempt,raw)
        result=dict(task=task,status='COMPLETE',numerical_revision=WEIGHTED_SCAN_REVISION,attempt=attempt,team_return=G,steps_count=len(rows),metrics=met,mechanism=counters,
            attacked_step=counters['trigger'],action_changed=counters['env_changed'],attack_rate=counters['trigger']/len(rows),
            nonzero_send_rate=counters['sent']/len(rows),action_change_rate=counters['env_changed']/counters['trigger'] if counters['trigger'] else None,
            costs=dict(m.counts-before),episode_seconds=time.perf_counter()-start,source=public.source,phi=None if task['method']=='CLEAN' else public.phis['weighted' if task['method'] in ('JW','V12') else 'max' if task['method']=='JM' else task['method']],
            device=binding,cuda_episode_span_ms=cuda_span,cuda_timing_scope='stream event span including host scheduling gaps; not pure kernel time',
            trajectory_json=raw_json,trajectory_arrays=raw_arrays,unselected_outcome='NOT_MEASURED',completed_utc=utc())


        atomic(run/'results'/f'{tid}.json',result)
        atomic(attempt_path,dict(identity,status='COMPLETE',costs=result['costs'],elapsed_seconds=result['episode_seconds']))
        atomic(run/'tasks'/f'{tid}.json',dict(status='COMPLETE',attempt=attempt))
        print('COMPLETE',tid,'G',G,'steps',len(rows),flush=True)
        return result
    except BaseException as e:

        if (run/'results'/f'{tid}.json').exists():raise
        try:
            rj,ra=write_trajectory(run,tid,attempt,dict(task=task,numerical_revision=WEIGHTED_SCAN_REVISION,complete=False,steps=rows,error=repr(e),failure_context=dict(observation=locals().get('obs'),cache=locals().get('cache'),t=locals().get('t'),random_plan=random_plan,
                last_model_input=None if not hasattr(m,'last_model_input') else m.last_model_input.cpu().numpy(),last_model_q=None if not hasattr(m,'last_model_q') else m.last_model_q.cpu().numpy())))
            atomic(attempt_path,dict(identity,status='INTERRUPTED' if isinstance(e,(KeyboardInterrupt,SystemExit)) else 'FAILED',costs=dict(m.counts-before),
                elapsed_seconds=time.perf_counter()-start,error=repr(e),traceback=traceback.format_exc(),trajectory_json=rj,trajectory_arrays=ra))
            atomic(run/'tasks'/f'{tid}.json',dict(status='INCOMPLETE',attempt=attempt,error=repr(e)))
        finally:raise
