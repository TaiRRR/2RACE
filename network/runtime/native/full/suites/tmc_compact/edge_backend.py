from __future__ import annotations
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import shutil
import time
from tmc_net.leo_step_progress import report as report_step

from .profiles import resolve, full_profile
from .paad_training import (checkpoint_directory,local_path,read_json,relative,
                           training_schedule,write_json,load_frozen_attacker,recover_boundary)

ROOT=Path(__file__).resolve().parents[2]
SCORE_METHODS=('JM','JW','CBTS','MMR','ML','NS','VL','ST','R04_Report','R31_Report')
VICTIM_DEFAULTS=dict(batch_size=128,replay_capacity=10000,learning_rate=1e-4,
    gamma=.99,warmup_steps=2000,updates_max=None,target_interval=300,
    epsilon_start=1.,epsilon_end=.05,epsilon_decay_fraction=.6,train_every_steps=1)
_FROZEN_VICTIMS={}


def resolved_task(task):
    expected=resolve('edge',task['profile'],task['load'],task['victim_seed'],
                     b=task.get('b') if full_profile(task['profile']) else None)
    actual=task['resolved']
    if any(actual.get(key)!=value for key,value in expected.items()):
        raise ValueError('Task parameters differ from the single frozen profile resolver')
    if task['environment']!='edge': raise ValueError('Edge backend received another environment')
    allowed={'train_victim':('compact_train','full_train'),'train_attacker':('compact_train','full_train'),
        'validate_victim':('compact_val','full_val'),'validate_attacker':('compact_val','full_val'),
        'calibrate':('compact_calib','full_calib'),'evaluate':('compact_eval','full_eval'),
        'technical':('compact_technical','full_technical','pilot')}
    if task['profile'] not in allowed.get(task['phase'],()):
        raise ValueError('Phase/profile mismatch')
    return actual


def native_settings(task):
    r=resolved_task(task)
    return dict(mode='server_compact',decode_version='EXACT_REPORT_DECODE_V3',
        edge_response_snapshot=True,edge_arrival_lambda=r['load'],D=r['D'],report_period=r['report_period'],
        edge_java_jar=task.get('edge_java_jar','runtime/edge_fix/PILOT_FIX_20261016_R1/tmc-peersim.jar'),
        source_profile=task['profile'])


def _frozen_victim(task,run_root):
    from tmc_net.edge_victim import PeerDDQN
    if task['phase']=='technical' and task.get('technical_test_only_checkpoint'):
        path=(ROOT/task['technical_test_only_checkpoint']).resolve()
        if not path.is_relative_to(ROOT): raise ValueError('Technical fixture model must be release-local')
        model,meta=PeerDDQN.load(path,allow_legacy_test_only=True)
        pointer=dict(checkpoint=path.relative_to(ROOT).as_posix(),scope='TEST_ONLY_TECHNICAL')
    else:
        pointer=read_json(checkpoint_directory(task,run_root)/'victim.json')
        if (pointer.get('status')!='FIXED_ENDPOINT_FROZEN' or
                pointer.get('completed_episodes')!=task['resolved']['victim_episode_limit'] or
                pointer.get('environment')!='edge' or pointer.get('victim_seed')!=task['victim_seed']):
            raise ValueError('Complete compact fixed-endpoint victim required')
        path=local_path(run_root,pointer['checkpoint']); stat=path.stat()
        key=(str(path),stat.st_size,stat.st_mtime_ns)
        if key not in _FROZEN_VICTIMS:
            _FROZEN_VICTIMS.clear()
            _FROZEN_VICTIMS[key]=PeerDDQN.load(path,allow_legacy_test_only=False)
        model,meta=_FROZEN_VICTIMS[key]
        if (meta['next_episode_boundary']!=pointer['completed_episodes'] or meta['uncommitted_episode']):
            raise ValueError('Uncommitted victim cannot enter evaluation')
        if (model.training_context.get('victim_seed')!=task['victim_seed']
                or model.training_context.get('H')!=task['resolved']['H']
                or model.training_context.get('completed_episodes')!=pointer['completed_episodes']):
            raise ValueError('Victim checkpoint seed/shape/completion identity mismatch')
    if not model.frozen: raise ValueError('Evaluation victim weights must be frozen')
    return model,pointer


def _thresholds(task,run_root):
    load=task['load']
    if task['phase']=='technical' and task.get('technical_calibration_checkpoint'):
        path=(ROOT/task['technical_calibration_checkpoint']).resolve()
        if not path.is_relative_to(ROOT): raise ValueError('Technical threshold resource must be release-local')
        data=read_json(path)
        thresholds=data.get('method_thresholds',{})
        if set(thresholds)!=set(SCORE_METHODS) or any(not math.isfinite(x) for x in thresholds.values()):
            raise ValueError('Explicit finite technical thresholds required')
        return thresholds,path
    path=local_path(run_root,task['calibration_checkpoint']) if task.get('calibration_checkpoint') else checkpoint_directory(task,run_root)/'calibration'/f'load_{load}'/'thresholds.json'
    data=read_json(path)
    if (data.get('environment')!='edge' or data.get('victim_seed')!=task['victim_seed'] or data.get('load')!=load
            or data.get('calibration_episodes')!=8 or data.get('test_data_used',False)):
        raise ValueError('Independent eight-episode model/load-specific calibration required')
    thresholds=data.get('method_thresholds',{})
    if set(thresholds)!=set(SCORE_METHODS) or any(isinstance(x,bool) or not math.isfinite(x) for x in thresholds.values()):
        raise ValueError('Ten finite immutable score thresholds required')
    return thresholds,path


def _compress_objects(path):
    path=Path(path); destination=path.with_suffix(path.suffix+'.gz')
    if destination.exists(): raise FileExistsError('Immutable ledger gzip already exists')
    temporary=destination.with_suffix(destination.suffix+'.tmp')
    with path.open('rb') as source, gzip.open(temporary,'wb',compresslevel=6) as target:
        shutil.copyfileobj(source,target)
    temporary.replace(destination)

    path.unlink()
    return destination


class EdgeRollout:
    def __init__(self,task,run_root,attempt_dir):
        from tmc_net.edge_runtime import JavaPeerSim
        from tmc_net.protocol import ReportCache
        from tmc_net.service_objective import CohortClippedCost
        self.task=task; self.r=resolved_task(task); self.run_root=Path(run_root).resolve()
        self.out=Path(attempt_dir).resolve(); self.out.mkdir(parents=True,exist_ok=True)
        relative(self.out,self.run_root)
        self.H,self.D,self.horizon=self.r['H'],self.r['D'],self.r['horizon']
        report_step(task,self.out,'native_initialize',cycle_completed=0,total_cycles=self.H)
        self.model,self.pointer=_frozen_victim(task,run_root)
        self.q_fn=self.model.q; self.cycle=0; self.last_views=None; self.native_G=0.
        self.costs=Counter(); self.started=time.perf_counter(); self.finished=None
        self.objective=CohortClippedCost(horizon=self.horizon,D=self.D)
        self.cache=ReportCache(self.H,self.r['b'],self.r['epsilon'])
        self.env=None; self.ledger_stream=None; self.trace=None
        self.initial_updates=dict(self.model.updates)
        try:
            self.env=JavaPeerSim(ROOT,self.out,task['random_seed'],self.horizon,release_config=native_settings(task))
            self.trace=(self.out/'periods.jsonl').open('x',encoding='utf-8')
        except Exception:
            self.close(); raise

    @property
    def remaining_budget(self): return self.cache.remaining

    def views(self,cycle):
        if cycle!=self.cycle: raise ValueError('Consecutive native period required')
        if self.last_views is None: self.last_views=self.env.views(self.cache,cycle)
        return self.last_views

    def step(self,decision):
        from tmc_net.edge_runtime import _native_rewards
        report_step(self.task,self.out,'simulation_advance',cycle_completed=self.cycle,total_cycles=self.H)
        views=self.views(self.cycle); write=None
        if not decision.wait:
            old=self.cache.read(decision.receiver,decision.sender,decision.slot)
            write=self.cache.write(decision.receiver,decision.sender,decision.slot,decision.values)
            write.update(original=old,delivered=decision.values)
            views=self.env.views(self.cache,self.cycle,refresh=False)
        before=self.env.state
        actions={v.receiver:self.model.action(v.receiver,v.observation,v.action_mask,epsilon=0.) for v in views}
        results,_=self.env.step(actions)
        barrier=self.env.state['info']['currentCycle']
        if barrier!=self.cycle+1: raise ValueError('Java physical cycle barrier mismatch')
        components={}; rewards=_native_rewards(before,results,self.env.top,components,arrival_lambda=self.r['load'])
        if not all(math.isfinite(x) for x in rewards.values()): raise FloatingPointError('Nonfinite native reward')
        native_reward=math.fsum(rewards.values()); self.native_G+=native_reward
        if self.ledger_stream is None and self.env.ledger_path.exists():
            self.ledger_stream=self.env.ledger_path.open('r',encoding='utf-8')
        for line in self.ledger_stream if self.ledger_stream is not None else ():
            row=json.loads(line)
            if row['time']>barrier: raise ValueError('Future objects cannot enter current reward')
            if row['event']=='generated': self.objective.register(row['id'],row['time'],observed_at=barrier)
            elif row['event']=='delivered' and str(row['id']) in self.objective.records:
                self.objective.deliver(row['id'],row['time'],observed_at=barrier)
        raw=self.objective.advance(barrier)
        costs=decision.receipt['costs']
        for key in ('F','B','PGD_steps'): self.costs[key]+=costs[key]
        self.costs['victim_F']+=len(views); self.costs['environment_steps']+=1
        self.trace.write(json.dumps(dict(cycle=self.cycle,barrier=barrier,actions=actions,cache_write=write,
            native_reward=native_reward,reward_components=components,attack=decision.receipt),allow_nan=False)+'\n')
        self.cycle+=1; self.last_views=None
        report_step(self.task,self.out,'simulation_advance',cycle_completed=self.cycle,total_cycles=self.H)
        return dict(raw_reward=raw,done=self.cycle==self.H,cycle=self.cycle-1,write_receipt=write,costs=costs)

    def finish(self):
        from tmc_net.edge_runtime import _summary
        if self.finished is not None: return self.finished
        if self.cycle!=self.H or self.env.state['info']['currentCycle']!=self.horizon:
            raise ValueError('Metrics require a complete physical episode')
        report_step(self.task,self.out,'episode_settlement',cycle_completed=self.cycle,total_cycles=self.H)
        settlement=self.objective.settle(self.horizon)
        summary=_summary(self.env.ledger_path,dict(horizon=self.horizon,measure_end=self.r['measurement_end'],D=self.D))
        if summary['generated']!=settlement['cohort_count'] or not math.isclose(summary['Lcap'],settlement['Lcap'],abs_tol=1e-10):
            raise ValueError('Independent object ledger and service objective disagree')
        if self.model.updates!=self.initial_updates: raise ValueError('Frozen victim updated during inference')
        if self.ledger_stream: self.ledger_stream.close(); self.ledger_stream=None
        self.trace.flush()
        self.env.process_receipt['termination_reason']='OWN_CHILD_EPISODE_BOUNDARY_SERVER_WAITS_FOR_HTTP'
        self.env.close()
        ledger=_compress_objects(self.env.ledger_path)
        self.finished=dict(summary,status='COMPLETE',evidence_kind='REAL_ENVIRONMENT',phase=self.task['phase'],
            physical_episode_completed=True,completed_periods=self.cycle,resolved=self.r,
            native_episode_started_in_this_attempt=True,optimizer_updates_in_this_attempt=0,
            native_G=self.native_G,attack_attempts=self.cache.attempts,nonzero_deliveries=self.cache.nonzero,
            max_actual_report_norm=max((x['norm'] for x in self.cache.receipts),default=0.),
            costs=dict(self.costs),F=self.costs['F'],B=self.costs['B'],PGD_steps=self.costs['PGD_steps'],
            objective_receipt=settlement,victim_checkpoint=self.pointer['checkpoint'],
            artifacts=[relative(ledger,self.run_root),relative(self.out/'periods.jsonl',self.run_root)],
            elapsed_seconds=time.perf_counter()-self.started,weights_updated=False,
            decoder_version='EXACT_REPORT_DECODE_V3',response_snapshot='IMMUTABLE_JSON_BEFORE_UNPAUSE')
        return self.finished

    def close(self):
        if self.ledger_stream: self.ledger_stream.close(); self.ledger_stream=None
        if self.trace: self.trace.close(); self.trace=None
        if self.env: self.env.close(); self.env=None


def open_rollout(task,run_root,attempt_dir): return EdgeRollout(task,run_root,attempt_dir)


def _train_victim(task,run_root,out):
    from tmc_net.edge_runtime import JavaPeerSim,_native_rewards,_summary
    from tmc_net.edge_victim import PeerDDQN,Transition
    from tmc_net.protocol import ReportCache
    r=resolved_task(task); index=task['episode_index']; limit=r['victim_episode_limit']
    schedule=training_schedule(task,limit); directory=checkpoint_directory(task,run_root)
    settings=dict(VICTIM_DEFAULTS,**task.get('victim_training',{}))
    if (settings['gamma']!=.99 or not 0<=settings['epsilon_end']<=settings['epsilon_start']<=1
            or not 0<settings['epsilon_decay_fraction']<=1 or settings['train_every_steps']<1):
        raise ValueError('Explicit source-gamma and valid exploration/update schedule required')
    context=dict(environment='edge',victim_seed=task['victim_seed'],load_schedule=schedule,
        episode_limit=limit,H=r['H'],settings=settings,initialization='FRESH_PER_SEED_KAIMING_AUTHOR_GRAPH',
        training_identity='Peer-DDQN-adapt_ORIGINAL_FULL' if full_profile(task['profile']) else 'Peer-DDQN-adapt_COMPACT')
    progress_path=directory/'victim_progress.json'; model=None
    recovered=recover_boundary(task,run_root,out,context,'victim')
    if recovered is not None: return recovered
    if progress_path.exists():
        progress=read_json(progress_path)
        if progress['context']!=context: raise ValueError('Frozen victim config or load schedule changed')
        if progress['next_episode']==index+1 and progress.get('last_task_id')==task['task_id']:
            return dict(read_json(local_path(run_root,progress['last_receipt'])),
                recovered_from_backend_receipt=progress['last_receipt'],native_episode_started_in_this_attempt=False,
                optimizer_updates_in_this_attempt=0)
        if progress['next_episode']!=index: raise ValueError('Required victim predecessor boundary missing')
        model,meta=PeerDDQN.load(local_path(run_root,progress['checkpoint']),allow_legacy_test_only=False)
        if meta['next_episode_boundary']!=index or meta['uncommitted_episode'] or model.frozen:
            raise ValueError('Unfrozen reliable victim boundary required')
    else:
        if index!=0: raise ValueError('Fresh victim training begins at episode zero')
        progress=dict(context=context,next_episode=0,checkpoint=None)
    out.mkdir(parents=True,exist_ok=True); started=time.perf_counter(); env=None; cycles=0; native_G=0.
    costs=Counter(); losses=Counter(); loss_counts=Counter(); active=Counter()
    before_updates={}; before_reservations={}
    try:
        report_step(task,out,'native_initialize',cycle_completed=0,total_cycles=r['H'])
        env=JavaPeerSim(ROOT,out,task['random_seed'],r['horizon'],release_config=native_settings(task))
        cache=ReportCache(r['H'],b=0); views=env.views(cache,0)
        if model is None:
            config={key:value for key,value in settings.items() if key not in ('epsilon_start','epsilon_end','epsilon_decay_fraction','train_every_steps')}
            model=PeerDDQN({v.receiver:(len(v.observation),len(v.action_mask)) for v in views},
                seed=task['victim_seed'],training_identity=context['training_identity'],training_context=context,**config)
        before_updates=dict(model.updates)
        before_reservations=dict(model.optimizer_step_reservations)
        with (out/'training_periods.jsonl').open('x',encoding='utf-8') as stream:
            for cycle in range(r['H']):
                report_step(task,out,'simulation_advance',cycle_completed=cycles,total_cycles=r['H'])
                if cycle: views=env.views(cache,cycle)
                decay=limit*r['H']*settings['epsilon_decay_fraction']
                epsilon=settings['epsilon_start']+(settings['epsilon_end']-settings['epsilon_start'])*min(1.,model.joint_steps/decay)
                before=env.state
                actions={v.receiver:model.action(v.receiver,v.observation,v.action_mask,epsilon) for v in views}
                response,_=env.step(actions)
                if env.state['info']['currentCycle']!=cycle+1: raise ValueError('Training Java barrier mismatch')
                components={}; rewards=_native_rewards(before,response,env.top,components,arrival_lambda=r['load'])
                if not all(math.isfinite(x) for x in rewards.values()): raise FloatingPointError('Native training reward nonfinite')
                native_G+=math.fsum(rewards.values())
                next_views={v.receiver:v for v in env.views(ReportCache(1,b=0),0)}
                model.joint_steps+=1; cycles+=1; costs['environment_steps']+=1; costs['victim_action_calls']+=len(views)
                per_losses={}
                for view in views:
                    if sum(view.action_mask)<2: continue
                    active[view.receiver]+=1; nxt=next_views[view.receiver]
                    model.remember(view.receiver,Transition(view.observation,actions[view.receiver],rewards[view.receiver],
                        nxt.observation,cycle==r['H']-1,nxt.action_mask))
                    loss=model.learn(view.receiver) if model.joint_steps%settings['train_every_steps']==0 else None
                    if loss is not None:
                        per_losses[view.receiver]=loss; losses[view.receiver]+=loss; loss_counts[view.receiver]+=1
                        costs['optimizer_updates']+=1; costs['training_F']+=3; costs['training_B']+=1
                report_step(task,out,'simulation_advance',cycle_completed=cycles,total_cycles=r['H'])
                stream.write(json.dumps(dict(cycle=cycle,epsilon=epsilon,native_rewards=rewards,
                    native_reward_components=components,losses=per_losses,actions=actions),allow_nan=False)+'\n')
                if (cycle+1)%25==0:
                    stream.flush()
                    write_json(out/'consumed_progress.json',dict(physical_periods=cycles,joint_steps=model.joint_steps,
                        updates=model.updates,optimizer_step_reservations=model.optimizer_step_reservations,
                        uncommitted_episode=True,reliable_boundary=progress['checkpoint']))
        report_step(task,out,'episode_settlement',cycle_completed=cycles,total_cycles=r['H'])
        summary=_summary(env.ledger_path,dict(horizon=r['horizon'],measure_end=r['measurement_end'],D=r['D']))
        model.training_context=dict(context,completed_episodes=index+1,last_reliable_boundary=index+1)
        if index+1==limit: model.freeze()
        report_step(task,out,'checkpoint_save',cycle_completed=cycles,total_cycles=r['H'])
        checkpoint=out/'victim_boundary.pt'; model.save(checkpoint,index+1)
        report_step(task,out,'checkpoint_readback',cycle_completed=cycles,total_cycles=r['H'])
        loaded,metadata=PeerDDQN.load(checkpoint,allow_legacy_test_only=False)
        import torch
        equal=all(torch.equal(value,loaded.online[key].state_dict()[name])
            for key,net in model.online.items() for name,value in net.state_dict().items())
        if not equal or loaded.updates!=model.updates or loaded.rng.getstate()!=model.rng.getstate():
            raise ValueError('Victim boundary reload mismatch')
        env.process_receipt['termination_reason']='OWN_CHILD_EPISODE_BOUNDARY_SERVER_WAITS_FOR_HTTP'
        env.close()
        ledger=_compress_objects(env.ledger_path)
        result=dict(summary,status='COMPLETE',evidence_kind='REAL_ENVIRONMENT',phase='train_victim',
            task_id=task['task_id'],boundary_context=context,physical_episode_completed=True,completed_episodes=index+1,episode_limit=limit,
            native_episode_started_in_this_attempt=True,optimizer_updates_in_this_attempt=costs['optimizer_updates'],
            checkpoint=relative(checkpoint,run_root),checkpoints=[relative(checkpoint,run_root)],
            joint_steps=model.joint_steps,optimizer_updates=dict(model.updates),episode_updates={k:model.updates[k]-before_updates[k] for k in model.updates},
            active_controller_cycles=dict(active),replay_lengths={k:len(v) for k,v in model.replay.items()},
            mean_losses={k:losses[k]/loss_counts[k] for k in losses},load_schedule=schedule,
            costs=dict(costs),native_G=native_G,resolved=r,reload_exact=True,converged_claim=False,
            artifacts=[relative(ledger,run_root),relative(out/'training_periods.jsonl',run_root)],
            elapsed_seconds=time.perf_counter()-started,numerically_finite=True,
            optimization_coverage={k:bool(v) for k,v in model.updates.items()})
        write_json(out/'backend_receipt.json',result)
        if index+1==limit:
            write_json(directory/'victim.json',dict(status='FIXED_ENDPOINT_FROZEN',checkpoint=result['checkpoint'],
                completed_episodes=limit,environment='edge',victim_seed=task['victim_seed'],profile=task['profile'],
                numerical_finite=True,optimization_coverage=result['optimization_coverage'],converged_claim=False))
        progress.update(next_episode=index+1,checkpoint=result['checkpoint'],last_task_id=task['task_id'],
            last_receipt=relative(out/'backend_receipt.json',run_root),joint_steps=model.joint_steps,
            updates=model.updates,last_reliable_boundary=index+1)
        write_json(progress_path,progress)
        return result
    except Exception as error:
        write_json(out/'failure_receipt.json',dict(status='FAILED_UNCOMMITTED',error=repr(error),
            reliable_boundary=progress['checkpoint'],restart_same_episode_from_previous_boundary=True,
            actual_steps=cycles,updates=dict(model.updates) if model else {}))
        raise
    finally:
        if model is not None and before_updates:
            costs['optimizer_updates']=sum(model.updates[k]-before_updates[k] for k in model.updates)
            costs['optimizer_update_reservations']=sum(model.optimizer_step_reservations[k]-before_reservations[k] for k in model.updates)
        write_json(out/'cost.json',dict(costs,elapsed_seconds=time.perf_counter()-started))
        if env is not None: env.close()


def _evaluate(task,run_root,out):
    from tmc_net.attacks import choose_attack,score_views
    from tmc_net.calibration import global_period_score
    r=resolved_task(task); phase=task['phase']; method=task['method']
    if phase in ('validate_victim','calibrate') and method!='CLEAN': raise ValueError('Clean-only victim validation/calibration')
    if phase=='validate_attacker' and method!='PAAD_Report': raise ValueError('PAAD validation requires frozen PAAD')
    phi=0.; threshold_path=None; paad=None; attacker_pointer=None
    if method=='PAAD_Report': paad,attacker_pointer=load_frozen_attacker(task,run_root)
    elif method!='CLEAN': phi,threshold_path=_thresholds(task,run_root)
    rollout=None; costs=Counter(); scores={m:[] for m in SCORE_METHODS}; started=time.perf_counter()
    try:
        rollout=open_rollout(task,run_root,out)
        for cycle in range(r['H']):
            report_step(task,out,'calibration_scores' if phase=='calibrate' else 'report_attack',
                        cycle_completed=cycle,total_cycles=r['H'])
            views=rollout.views(cycle)
            if phase=='calibrate':
                for m in SCORE_METHODS:
                    scored=score_views(m,views,rollout.q_fn)
                    scores[m].append(dict(cycle=cycle,global_score=global_period_score(scored),costs=scored['costs']))
                    for key,value in scored['costs'].items(): costs['calibration_'+key]+=value
            if paad is None:
                decision=choose_attack(method,views,rollout.q_fn,cycle=cycle,H=r['H'],remaining_budget=rollout.remaining_budget,
                    phi=phi,seed=task['random_seed']+cycle,epsilon=r['epsilon'],steps=r['pgd_steps'],alpha=r['step_size'])
            else:
                decision=paad.choose(views,rollout.q_fn,cycle=cycle,H=r['H'],remaining_budget=rollout.remaining_budget,
                    training=False,epsilon=r['epsilon'],steps=r['pgd_steps'],alpha=r['step_size'])
            rollout.step(decision)
        result=rollout.finish(); result['costs'].update(costs)
        if phase=='calibrate':
            write_json(out/'calibration_scores.json',scores)
            result['calibration_scores_path']=relative(out/'calibration_scores.json',run_root)
        if threshold_path:
            result['calibration_checkpoint']=relative(threshold_path,ROOT if task.get('technical_calibration_checkpoint') else run_root)
        result.update(task_id=task['task_id'],method=method,random_seed=task['random_seed'],victim_seed=task['victim_seed'])
        if attacker_pointer:
            result.update(attacker_checkpoint=attacker_pointer['checkpoint'],attacker_training_identity=attacker_pointer['training_identity'])
        write_json(out/'backend_receipt.json',result)
        return result
    finally:
        if rollout is not None:
            write_json(out/'cost.json',dict(rollout.costs,**costs,elapsed_seconds=time.perf_counter()-started))
            rollout.close()


def execute(task,run_root,attempt_dir):
    run_root=Path(run_root).resolve(); out=Path(attempt_dir).resolve(); relative(out,run_root)
    resolved_task(task)
    if task['phase']=='train_victim': return _train_victim(task,run_root,out)
    if task['phase']=='train_attacker':
        from .paad_training import execute_episode
        return execute_episode(task,run_root,out,open_rollout)
    return _evaluate(task,run_root,out)
