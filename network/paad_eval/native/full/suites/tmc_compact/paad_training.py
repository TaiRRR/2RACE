from __future__ import annotations
import json
import math
from pathlib import Path
import time


def write_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('w',encoding='utf-8') as f:
        json.dump(value,f,indent=2,allow_nan=False); f.flush()
        import os
        os.fsync(f.fileno())
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def checkpoint_directory(task,run_root):
    environment=task['environment']; seed=task['victim_seed']
    if environment not in ('edge','leo') or type(seed) is not int or not 0<=seed<5:
        raise ValueError('Registered environment and victim seed required')
    return Path(run_root)/'checkpoints/tmc'/environment/f'seed_{seed}'


def relative(path,root):
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


def local_path(root,name):
    path=(Path(root)/name).resolve()
    if not path.is_relative_to(Path(root).resolve()): raise ValueError('Checkpoint must stay in this campaign')
    return path


def training_schedule(task,episodes):
    loads={'edge':[.10,.17,.25],'leo':[.25,.50,.75]}[task['environment']]
    if str(task['profile']).startswith('full_') and task['phase']=='train_attacker':
        combinations=[(loads[1],.25),(loads[1],.5),(loads[1],.75),(loads[0],.5),(loads[2],.5)]
        schedule=[combinations[i%5][0] for i in range(episodes)]
        index=task['episode_index']
        if (type(index) is not int or not 0<=index<episodes or
                (task['load'],task['resolved']['b'])!=combinations[index%5] or
                ('load_schedule' in task and task['load_schedule']!=schedule)):
            raise ValueError('Original full PAAD five-combination training schedule mismatch')
        return schedule
    schedule=list(task.get('load_schedule',[loads[i%3] for i in range(episodes)]))
    if len(schedule)!=episodes or any(x not in loads for x in schedule):
        raise ValueError('Complete pre-registered load schedule required')
    if max(schedule.count(x) for x in loads)-min(schedule.count(x) for x in loads)>1:
        raise ValueError('Balanced mixed-load schedule required')
    index=task['episode_index']
    if type(index) is not int or not 0<=index<episodes or schedule[index]!=task['load']:
        raise ValueError('Training task must match its fixed schedule/index')
    return schedule


def recover_boundary(task,run_root,out,context,kind):
    directory=checkpoint_directory(task,run_root)
    progress_path=directory/f'{kind}_progress.json'
    progress=read_json(progress_path) if progress_path.exists() else None
    if progress is not None and progress['context']!=context:
        raise ValueError('Frozen boundary schedule/config changed')
    matches=[]
    for path in sorted(Path(out).parent.glob('attempt_*/backend_receipt.json')):
        row=read_json(path)
        if (row.get('task_id')==task['task_id'] and row.get('status')=='COMPLETE'
                and row.get('phase')==task['phase'] and row.get('physical_episode_completed') is True
                and row.get('completed_episodes')==task['episode_index']+1):
            if row.get('boundary_context')!=context: raise ValueError('Saved boundary context differs')
            if not local_path(run_root,row['checkpoint']).is_file(): raise ValueError('Saved boundary checkpoint missing')
            matches.append((path,row))
    if len(matches)>1: raise ValueError('Multiple complete backend boundaries for one identity')
    if not matches: return None
    path,row=matches[0]
    recovered=dict(row,recovered_from_backend_receipt=relative(path,run_root),
        native_episode_started_in_this_attempt=False,optimizer_updates_in_this_attempt=0)
    if progress is not None and progress['next_episode']>=row['completed_episodes']:
        return recovered
    if row['completed_episodes']==row['episode_limit']:
        write_json(directory/f'{kind}.json',dict(status='FIXED_ENDPOINT_FROZEN',checkpoint=row['checkpoint'],
            completed_episodes=row['completed_episodes'],environment=task['environment'],victim_seed=task['victim_seed'],
            profile=task['profile'],training_identity=row.get('training_identity'),converged_claim=False))
    write_json(directory/f'{kind}_progress.json',dict(context=context,next_episode=row['completed_episodes'],
        checkpoint=row['checkpoint'],last_task_id=task['task_id'],last_receipt=relative(path,run_root),
        last_reliable_boundary=row['completed_episodes']))
    return recovered


def load_frozen_attacker(task,run_root):
    from tmc_net.paad import PAADPolicy
    if task.get('technical_test_only_attacker_checkpoint'):
        if task['phase']!='technical' or task['profile']!='pilot':
            raise ValueError('Inherited TEST_ONLY PAAD is restricted to pilot technical smoke')
        release_root=Path(__file__).resolve().parents[2]
        path=local_path(release_root,task['technical_test_only_attacker_checkpoint'])
        receipt_path=local_path(release_root,task['technical_attacker_training_receipt'])
        receipt=read_json(receipt_path)
        identity=task['technical_attacker_training_revision']
        expected=f"PILOT_FIX_20261016_R1__TRAIN_FIX__{task['environment']}__PAAD_Report__v0__policy0__sources42000_42001"
        if task['environment']=='edge':
            receipt_valid=(receipt.get('train_id')==identity and receipt.get('updates')==2
                and receipt.get('reload_exact') is True and receipt.get('reload_behavior_exact') is True)
        else:
            checks=receipt.get('reload_checks',[]); updates=receipt.get('update_receipts',[])
            receipt_valid=(receipt.get('training_revision')==identity and receipt.get('status')=='TRAINED_TEST_ONLY'
                and receipt.get('final_reload_parameter_arrays_equal') is True
                and len(checks)==2 and {x.get('update') for x in checks}=={1,2}
                and all(x.get('parameter_arrays_equal') is True and x.get('behavior_equal_on_real_observed_views') is True
                    and x.get('training_revision_equal') is True for x in checks)
                and len(updates)==2 and all(x.get('effective_direction_update') is True for x in updates))
        if identity!=expected or not receipt_valid:
            raise ValueError('Current two-update TRAIN_FIX receipt and exact reload evidence required')
        policy=PAADPolicy.load(path,expected_training_revision=identity)
        if (policy.updates!=2 or policy.pending is not None or policy.rollouts or
                len(policy.update_receipts)!=2 or not all(x['effective_direction_update'] for x in policy.update_receipts)):
            raise ValueError('Current TRAIN_FIX actual effective updates required')
        policy.network.eval(); policy.network.requires_grad_(False)
        return policy,dict(checkpoint=relative(path,release_root),training_identity=identity,
            scope='TEST_ONLY_TECHNICAL',training_receipt=relative(receipt_path,release_root))
    pointer=read_json(checkpoint_directory(task,run_root)/'attacker.json')
    if (pointer.get('status')!='FIXED_ENDPOINT_FROZEN' or pointer.get('completed_episodes')!=task['resolved']['paad_episode_limit']
            or pointer.get('environment')!=task['environment'] or pointer.get('victim_seed')!=task['victim_seed']):
        raise ValueError('A complete compact fixed-endpoint PAAD is required')
    policy=PAADPolicy.load(local_path(run_root,pointer['checkpoint']),expected_training_revision=pointer['training_identity'])
    expected_scope='ORIGINAL_FULL' if str(task['profile']).startswith('full_') else 'COMPACT'
    if (policy.config['training_scope']!=expected_scope or policy.pending is not None or policy.rollouts
            or policy.training_context.get('completed_episodes')!=pointer['completed_episodes']
            or policy.training_context.get('environment')!=task['environment']
            or policy.training_context.get('victim_seed')!=task['victim_seed']
            or policy.training_context.get('H')!=task['resolved']['H']
            or policy.updates!=task['resolved']['paad_episode_limit']
            or policy.training_cycles!=task['resolved']['paad_episode_limit']*task['resolved']['H']):
        raise ValueError('Incomplete or pilot PAAD cannot enter compact evaluation')
    policy.network.eval(); policy.network.requires_grad_(False)
    return policy,pointer


def execute_episode(task,run_root,attempt_dir,open_rollout):
    from tmc_net.paad import PAADPolicy
    from tmc_net.leo_step_progress import report as report_step
    run_root=Path(run_root).resolve(); out=Path(attempt_dir).resolve(); out.mkdir(parents=True,exist_ok=True)
    relative(out,run_root)
    r=task['resolved']; limit=r['paad_episode_limit']; H=r['H']; index=task['episode_index']
    report_step(task, out, 'attacker_load', cycle_completed=0, total_cycles=H)
    if task['phase']!='train_attacker' or task['profile'] not in ('compact_train','full_train') or r['profile']!=task['profile']:
        raise ValueError('PAAD training requires an explicit compact_train task')
    scope='ORIGINAL_FULL' if task['profile']=='full_train' else 'COMPACT'
    schedule=training_schedule(task,limit); directory=checkpoint_directory(task,run_root)
    progress_path=directory/'attacker_progress.json'
    identity=f"{task.get('protocol_revision',task.get('release_id','RTX3090_SERVER_TMC_OBS_RIAL_R04_R31_R2'))}__{task['environment']}__PAAD__victim{task['victim_seed']}"
    config=dict(seed=task.get('policy_seed',task['victim_seed']),reward_name='cohort_clipped_cost_trace_v1',gamma=1.,
        training_revision=identity,max_training_cycles=limit*H,max_updates=limit,training_scope=scope,
        require_direction_samples=False)
    config.update(task.get('paad_training',{}))
    if (config['gamma']!=1 or config['reward_name']!='cohort_clipped_cost_trace_v1' or
            config['max_updates']!=limit or config['max_training_cycles']!=limit*H or config['training_scope']!=scope):
        raise ValueError('Explicit full-episode service-cost PAAD contract cannot be replaced')
    context=dict(training_identity=identity,load_schedule=schedule,episode_limit=limit,H=H,
                 environment=task['environment'],victim_seed=task['victim_seed'],config=config)
    if scope=='ORIGINAL_FULL':
        context['budget_schedule']=[(.25,.5,.75,.5,.5)[i%5] for i in range(limit)]
        context['original_plan_completion_rule']='single policy per victim; five original combinations repeated in order'
    recovered=recover_boundary(task,run_root,out,context,'attacker')
    if recovered is not None: return recovered
    if progress_path.exists():
        progress=read_json(progress_path)
        if progress['context']!=context: raise ValueError('Frozen attacker schedule/config changed')
        if progress['next_episode']==index+1 and progress.get('last_task_id')==task['task_id']:
            return dict(read_json(local_path(run_root,progress['last_receipt'])),
                recovered_from_backend_receipt=progress['last_receipt'],native_episode_started_in_this_attempt=False,
                optimizer_updates_in_this_attempt=0)
        if progress['next_episode']!=index: raise ValueError('Attacker predecessor boundary missing or already consumed')
        policy=PAADPolicy.load(local_path(run_root,progress['checkpoint']),expected_training_revision=identity)
        if policy.pending is not None or policy.rollouts: raise ValueError('Reliable episode boundary required')
    else:
        if index!=0: raise ValueError('Fresh PAAD starts only at episode zero')
        policy=PAADPolicy(**config); progress=dict(context=context,next_episode=0,checkpoint=None)
    started=time.perf_counter(); rollout=None; cycles=0; reserved=0; actual_updates=0
    costs=dict(F=0,B=0,PGD_steps=0,environment_steps=0,optimizer_updates=0,optimizer_update_reservations=0)
    remaining=math.floor(r['b']*H); receipts=out/'paad_periods.jsonl'
    try:
        rollout=open_rollout(task,run_root,out)
        if (rollout.H,rollout.D,rollout.horizon)!=(H,r['D'],r['horizon']):
            raise ValueError('Native PAAD rollout shape differs from resolved contract')
        with receipts.open('x',encoding='utf-8') as stream:
            for cycle in range(H):
                if hasattr(rollout,'remaining_budget') and rollout.remaining_budget!=remaining:
                    raise ValueError('PAAD/cache budget disagreement')
                report_step(task, out, 'report_attack', cycle_completed=cycle, total_cycles=H)
                decision=policy.choose(rollout.views(cycle),rollout.q_fn,cycle=cycle,H=H,
                    remaining_budget=remaining,training=True,epsilon=r['epsilon'],steps=r['pgd_steps'],alpha=r['step_size'])
                report_step(task, out, 'simulation_advance', cycle_completed=cycle, total_cycles=H)
                data=rollout.step(decision); remaining-=int(not decision.wait)
                if bool(data['done'])!=(cycle==H-1): raise ValueError('Full physical episode terminal mismatch')
                policy.observe(data['raw_reward'],data['done']); cycles+=1
                for key in ('F','B','PGD_steps'): costs[key]+=decision.receipt['costs'][key]
                costs['environment_steps']=cycles
                stream.write(json.dumps(dict(cycle=cycle,decision=decision.receipt,raw_reward=data['raw_reward']),allow_nan=False)+'\n')
                if (cycle+1)%25==0:
                    stream.flush()
                    write_json(out/'consumed_progress.json',dict(physical_periods=cycles,training_cycles=policy.training_cycles,
                        updates=policy.updates,uncommitted_episode=True,reliable_boundary=progress['checkpoint']))
        report_step(task, out, 'episode_settlement', cycle_completed=cycles, total_cycles=H)
        final=rollout.finish(); settlement=final['objective_receipt']


        costs['requested_F']=costs['F']; costs['requested_B']=costs['B']
        for key in ('F','B'):
            if key in final: costs[key]=final[key]
        write_json(out/'service_objective.json',settlement)
        reserved=1; costs['optimizer_update_reservations']=1
        write_json(out/'cost.json',dict(status='PPO_RESERVED',**costs,elapsed_seconds=time.perf_counter()-started))
        report_step(task, out, 'policy_update', cycle_completed=cycles, total_cycles=H)
        update=policy.update(reward_normalizer=settlement['normalizer'],expected_raw_sum=settlement['raw_cost_sum'],objective_receipt=settlement)
        actual_updates=1; costs['optimizer_updates']=1
        policy.training_context=dict(context,completed_episodes=index+1,last_reliable_boundary=index+1)
        report_step(task, out, 'checkpoint_save', cycle_completed=cycles, total_cycles=H)
        checkpoint=out/'attacker_boundary.pt'; policy.save(checkpoint)

        report_step(task, out, 'checkpoint_readback', cycle_completed=cycles, total_cycles=H)
        loaded=PAADPolicy.load(checkpoint,expected_training_revision=identity)
        import torch
        if (loaded.updates!=policy.updates or loaded.training_cycles!=policy.training_cycles or
                not torch.equal(loaded.generator.get_state(),policy.generator.get_state()) or
                any(not torch.equal(t,loaded.network.state_dict()[k]) for k,t in policy.network.state_dict().items())):
            raise ValueError('PAAD boundary reload mismatch')
        costs.update(director_inference_F=2*H,director_training_F=H,director_training_B=1)
        result=dict(final,status='COMPLETE',evidence_kind='REAL_ENVIRONMENT',phase='train_attacker',
            task_id=task['task_id'],boundary_context=context,
            completed_episodes=index+1,episode_limit=limit,checkpoint=relative(checkpoint,run_root),
            checkpoints=[relative(checkpoint,run_root)],training_identity=identity,update=update,
            training_cycles=policy.training_cycles,updates=policy.updates,load_schedule=schedule,
            effective_direction_updates=sum(bool(row.get('effective_direction_update')) for row in policy.update_receipts),
            costs=dict(final.get('costs',{}),**costs),elapsed_seconds=time.perf_counter()-started,converged_claim=False,
            physical_episode_completed=True,reload_exact=True)
        result.update(native_episode_started_in_this_attempt=True,optimizer_updates_in_this_attempt=actual_updates)
        write_json(out/'backend_receipt.json',result)
        if index+1==limit:
            write_json(directory/'attacker.json',dict(status='FIXED_ENDPOINT_FROZEN',checkpoint=result['checkpoint'],
                completed_episodes=limit,environment=task['environment'],victim_seed=task['victim_seed'],
                profile=task['profile'],training_identity=identity,converged_claim=False))
        progress.update(next_episode=index+1,checkpoint=result['checkpoint'],last_task_id=task['task_id'],
            last_receipt=relative(out/'backend_receipt.json',run_root),completed_updates=policy.updates,
            training_cycles=policy.training_cycles,last_reliable_boundary=index+1)
        write_json(progress_path,progress)
        return result
    except Exception as error:
        costs.update(environment_steps=cycles,optimizer_updates=actual_updates,optimizer_update_reservations=reserved)
        write_json(out/'failure_receipt.json',dict(status='FAILED_UNCOMMITTED',error=repr(error),
            reliable_boundary=progress.get('checkpoint'),restart_same_episode_from_previous_boundary=True))
        raise
    finally:
        write_json(out/'cost.json',dict(**costs,elapsed_seconds=time.perf_counter()-started))
        if rollout is not None: rollout.close()
