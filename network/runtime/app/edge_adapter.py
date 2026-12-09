from __future__ import annotations

from collections import Counter
import gzip
import json
import math
import os
from pathlib import Path
import shutil
import time


REVISION = '2RACE_APPLICATIONS_R2'
GPU_UUID = os.environ.get("TMC_GPU_UUID", "UNBOUND")
FULL_RUN_ID = 'ORIGINAL_FULLV1_R8_AFTER_R2_FIX1_2026-10-16T08-46-12.504156_00-00'
SCORE_METHODS = {'JM','JW','CBTS','MMR','ML','NS','VL','ST','R04_Report','R31_Report'}
METHODS = {'2RACE_ReportPublicModel_V2'}


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + '.pending')
    with pending.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)


def _asset(root, name):
    root = Path(root).resolve()
    candidate = (root / name).resolve()
    if not candidate.is_relative_to(root) or candidate == root:
        raise ValueError('Read-only asset reference escapes its bound root')
    return candidate


def validate_task(task):
    r = task['resolved']
    if (task['environment'] != 'edge' or task['phase'] != 'evaluate'
            or task['profile'] != 'full_eval' or task['method'] not in METHODS
            or type(task['victim_seed']) is not int or task['victim_seed'] not in range(5)
            or type(task['random_seed']) is not int):
        raise ValueError('Application Edge accepts FULL evaluation identities only')
    b = task.get('b', r.get('b'))
    if (task['load'], b) not in ((.1,.5),(.17,.25),(.17,.5),(.17,.75),(.25,.5)):
        raise ValueError('FULL Edge physical load/budget condition changed')
    expected = dict(environment='edge',profile='full_eval',load=task['load'],victim_seed=task['victim_seed'],
        horizon=1000,H=1000,D=100,report_period=1,measurement_start=0,measurement_end=900,
        background_until=1000,workers=19,controllers=14,sources=12,epsilon=.1,
        pgd_steps=20,step_size=.01,b=b,B=math.floor(b*1000),victim_episode_limit=300,
        full_physical_episode=True,final_checkpoint_only=True)
    if any(r.get(key) != value for key,value in expected.items()):
        raise ValueError('FULL Edge physical/random template does not match the fixed protocol')
    return r


def load_asset_metadata(task, baseline_root, baseline_run_root, attempt_dir):
    r = validate_task(task)
    baseline_root, baseline_run_root, out = map(lambda p: Path(p).resolve(),
                                               (baseline_root, baseline_run_root, attempt_dir))
    if not baseline_run_root.is_relative_to(baseline_root / 'runs'):
        raise ValueError('FULL asset campaign must belong to its explicit baseline installation')
    if baseline_run_root.name != FULL_RUN_ID:
        raise ValueError('Wrong baseline campaign: final FULL Edge assets are required')
    if out.is_relative_to(baseline_root) or baseline_root.is_relative_to(out):
        raise ValueError('New results must not overlap the read-only baseline installation')
    directory = baseline_run_root / 'checkpoints/tmc/edge' / f"seed_{task['victim_seed']}"
    pointer_path = directory / 'victim.json'
    pointer = _read(pointer_path)
    if (pointer.get('status') != 'FIXED_ENDPOINT_FROZEN' or pointer.get('completed_episodes') != 300
            or pointer.get('environment') != 'edge' or pointer.get('victim_seed') != task['victim_seed']
            or pointer.get('profile') != 'full_train'):
        raise ValueError('Read-only FULL final300 victim pointer mismatch')
    model_path = _asset(baseline_run_root, pointer['checkpoint'])
    if not model_path.is_file():
        raise FileNotFoundError('Exact FULL final300 victim missing: ' + str(model_path))
    calibration_path = directory / 'calibration' / f"load_{r['load']}" / 'thresholds.json'
    data = _read(calibration_path)
    values = data.get('method_thresholds', {})
    if (data.get('environment') != 'edge' or data.get('victim_seed') != task['victim_seed']
            or data.get('load') != task['load'] or data.get('calibration_episodes') != 8
            or data.get('test_data_used') is not False or set(values) != SCORE_METHODS
            or any(isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v) for v in values.values())):
        raise ValueError('FULL model/load independent eight-CALIB threshold metadata mismatch')
    sources = data.get('source_attempts', data.get('sources', []))
    if len(sources) != 8 or len(set(sources)) != 8:
        raise ValueError('Eight distinct immutable calibration source identities required')
    if _asset(baseline_run_root, data['victim_checkpoint']) != model_path:
        raise ValueError('Calibration belongs to another victim checkpoint')
    return dict(model_path=str(model_path),pointer=pointer,pointer_path=str(pointer_path),
        calibration_path=str(calibration_path),calibration_sources=sources,phi=float(values['R31_Report']),
        calibration_score_identity='tmc_net.attacks._scan(R31_Report)',threshold_method='R31_Report',
        baseline_root=str(baseline_root),baseline_run_root=str(baseline_run_root),
        final_victim_training_episodes=300,asset_access='READ_ONLY_NO_PER_EPISODE_COPY')


class FrozenGPUVictim:
    def __init__(self, task, binding):
        import torch
        from tmc_net.edge_victim import PeerDDQN
        if os.environ.get('CUDA_VISIBLE_DEVICES') != GPU_UUID:
            raise RuntimeError('GPU1 UUID must be bound before importing/loading the victim')
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('Exactly the bound physical GPU1 must be visible; no CPU fallback')
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model, meta = PeerDDQN.load(Path(binding['model_path']), allow_legacy_test_only=False)
        if (model.config['training_identity'] != 'Peer-DDQN-adapt_ORIGINAL_FULL'
                or not model.frozen or meta['next_episode_boundary'] != 300 or meta['uncommitted_episode']
                or model.training_context.get('victim_seed') != task['victim_seed']
                or model.training_context.get('H') != 1000
                or model.training_context.get('completed_episodes') != 300):
            raise ValueError('Exact frozen FULL checkpoint content identity mismatch')
        self.model, self.torch = model, torch
        self.device = torch.device('cuda:0')
        for net in model.online.values():
            net.to(self.device).eval().requires_grad_(False)
            if any(not bool(torch.isfinite(p).all()) for p in net.parameters()):
                raise FloatingPointError('Nonfinite frozen FULL victim parameters')
        self.initial_updates = dict(model.updates)
        self.attack_queries_started = self.attack_queries_completed = self.action_queries = 0

    def q(self, receiver, observation):
        self.attack_queries_started += 1


        value = self.model.q(receiver, observation.to(self.device)).to(observation.device)
        if not bool(self.torch.isfinite(value).all()):
            raise FloatingPointError('Nonfinite frozen victim Q')
        self.attack_queries_completed += 1
        return value

    def action(self, view):
        t = self.torch
        with t.no_grad():
            q = self.model.q(view.receiver, t.tensor(view.observation,dtype=t.float32,device=self.device))
            if not bool(t.isfinite(q).all()):
                raise FloatingPointError('Nonfinite victim action Q')
            mask = t.tensor(view.action_mask,dtype=t.bool,device=self.device)
            action = int(q.masked_fill(~mask,-t.inf).argmax())
        self.action_queries += 1
        return action

    def assert_frozen(self):
        if self.model.updates != self.initial_updates or not self.model.frozen:
            raise RuntimeError('Evaluation cannot update the frozen victim')


def public_state(env, views, cache, cycle, H, model_identity):
    observed = {str(row['nodeId']): row for row in env.state['state']['observedState']}
    receivers = {}
    for view in views:
        node = int(view.receiver)
        raw_task = observed[view.receiver]['nextTask']
        active = raw_task is not None and raw_task.get('id') != 'dummy' and not raw_task.get('processedLocally', False)
        current = None if not active else dict(
            instructions=float(raw_task.get('totalInstructions',0)),
            progress=float(raw_task.get('progress',0)),
            input_size_native_mb=float(raw_task.get('inputSizeBytes',0)),
            input_bits=float(raw_task.get('inputSizeBytes',0))*8e6,
            output_size_native_mb=float(raw_task.get('outputSizeBytes',0)),
            task_size_unit='NATIVE_DECIMAL_MB')
        reports = []
        for report in view.reports:
            record = cache._cache[(view.receiver,report.sender,report.slot)]
            reports.append(dict(sender=report.sender,slot=report.slot,
                clean_values=list(record.clean),current_values=list(record.values),
                refresh_cycle=record.refresh_cycle,refresh_identity=[record.refresh_cycle,report.sender,report.slot]))
        neighbours = env.neighbours[node]


        queue_observations = {}
        for slot, sender in enumerate(neighbours):
            queue_observations[str(sender)] = (float(view.observation[0]) if sender == node
                else float(cache._cache[(view.receiver,str(sender),str(slot))].clean[0]))
        receivers[view.receiver] = dict(context_id=str(raw_task['id']) if active else None,
            observation=list(view.observation),action_mask=list(view.action_mask),
            action_nodes=[str(x) for x in neighbours],own_capacity=env.top['capacities'][node],
            reports=reports,task=current,queue_observations=queue_observations,
            capacities={str(x):env.top['capacities'][x] for x in neighbours},
            powers={str(x):env.top['powers'][x] for x in neighbours},
            coordinates={str(x):list(env.top['nodes'][x][1]['coordinates']) for x in neighbours})
    return dict(environment='edge',cycle=cycle,H=H,D=100,report_period=1,
        model_identity=model_identity,receivers=receivers,
        controller_ids=[str(v.receiver) for v in views],
        model_assumptions=['DECLARED_EDGE_QUEUE_FLIGHT_SERVICE_V2'],
        next_input_status='UNDETERMINED_EXOGENOUS_ARRIVALS_AND_FIFO')


def _compress(path):
    final = path.with_suffix(path.suffix+'.gz')
    if final.exists():
        raise FileExistsError('Immutable attempt object ledger already exists')
    pending = final.with_suffix(final.suffix+'.pending')
    with path.open('rb') as source, gzip.open(pending,'xb',compresslevel=6) as target:
        shutil.copyfileobj(source,target)
    os.replace(pending,final)
    path.unlink()
    return final


def evaluate(task, attempt_dir, baseline_root, baseline_run_root, progress_callback=None):
    from tmc_net.edge_runtime import JavaPeerSim, _native_rewards, _summary
    from tmc_net.protocol import ReportCache
    from tmc_net.service_objective import CohortClippedCost
    from app.attacks import make_strategy
    r = validate_task(task)
    out = Path(attempt_dir).resolve()
    binding = load_asset_metadata(task,baseline_root,baseline_run_root,out)
    out.mkdir(parents=True,exist_ok=True)
    _write(out/'baseline_binding.json',binding)
    begun = time.monotonic()
    env = victim = strategy = ledger_stream = periods = None
    cycle = 0; native_G = 0.; completed = False; last_progress = -math.inf
    costs = Counter(F=0,B=0,PGD_steps=0,victim_F=0,environment_steps=0)
    mechanisms = Counter()
    cache = ReportCache(r['H'],r['b'],r['epsilon'])
    objective = CohortClippedCost(horizon=r['horizon'],D=r['D'])

    def save_cost(*, force=False, failed=False):
        nonlocal last_progress
        now = time.monotonic()
        if not force and now-last_progress < 5.:
            return
        value = dict(costs,elapsed_seconds=now-begun,steps_count=cycle,
            attack_attempts=cache.attempts,optimizer_updates=0,victim_updates=0,
            physical_tail_complete=completed,scope='OBSERVED_COMPLETED_CALLS',
            unobserved_work='UNKNOWN' if failed else None)
        if victim is not None:
            value.update(attack_F_observed=victim.attack_queries_completed,
                attack_query_calls_started=victim.attack_queries_started,victim_F=victim.action_queries)
        if strategy is not None and hasattr(strategy,'snapshot_costs'):
            value['strategy_observed'] = strategy.snapshot_costs()
        _write(out/'costs.json',value)
        if progress_callback is not None:
            progress_callback(cycle,value)
        last_progress = now

    try:
        save_cost(force=True)
        victim = FrozenGPUVictim(task,binding)
        identity = str(Path(binding['model_path']).resolve())
        strategy = make_strategy(task['method'],environment='edge',model_identity=identity,
            public_rules={'D':100.,'report_period':1.})
        env = JavaPeerSim(Path(baseline_root),out,task['random_seed'],r['horizon'],release_config=dict(
            mode='server_compact',decode_version='EXACT_REPORT_DECODE_V3',edge_response_snapshot=True,
            edge_arrival_lambda=r['load'],D=r['D'],report_period=r['report_period'],
            edge_java_jar='runtime/edge_fix/PILOT_FIX_20261016_R1/tmc-peersim.jar',source_profile='full_eval'))
        periods = (out/'periods.jsonl').open('x',encoding='utf-8')
        for current_cycle in range(r['H']):
            views = env.views(cache,current_cycle)
            state = public_state(env,views,cache,current_cycle,r['H'],identity)
            decision = strategy.choose(views,victim.q,cycle=current_cycle,H=r['H'],
                remaining_budget=cache.remaining,phi=binding['phi'],seed=task['random_seed']+current_cycle,
                public_state=state)
            receipt = decision.receipt
            paid = receipt['costs']
            for key in ('F','B','PGD_steps'):
                if type(paid[key]) is not int or paid[key] < 0:
                    raise ValueError('Nonnegative actual attack compute counts required')
                costs[key] += paid[key]
            if paid['PGD_steps'] > 20:
                raise ValueError('Fixed total PGD20 exceeded')
            write = None
            if not decision.wait:
                old = cache._cache[(decision.receiver,decision.sender,decision.slot)]
                write = cache.write(decision.receiver,decision.sender,decision.slot,decision.values)
                write.update(original=list(old.clean),before=list(old.values),delivered=list(decision.values),
                             refresh_cycle=old.refresh_cycle)
                views = env.views(cache,current_cycle,refresh=False)
            actions = {v.receiver:victim.action(v) for v in views}
            before = env.state
            results,_ = env.step(actions)
            barrier = env.state['info']['currentCycle']
            if barrier != current_cycle+1:
                raise ValueError('Actual Java physical barrier differs from registered cycle')
            costs['environment_steps'] += 1
            cycle = current_cycle+1
            components = {}
            rewards = _native_rewards(before,results,env.top,components,arrival_lambda=r['load'])
            if not all(math.isfinite(v) for v in rewards.values()):
                raise FloatingPointError('Nonfinite native reward')
            native_reward = math.fsum(rewards.values()); native_G += native_reward
            if ledger_stream is None and env.ledger_path.exists():
                ledger_stream = env.ledger_path.open('r',encoding='utf-8')
            for line in ledger_stream if ledger_stream is not None else ():
                event = json.loads(line)
                if event['time'] > barrier:
                    raise ValueError('Native ledger includes unobserved future events')
                if event['event'] == 'generated':
                    objective.register(event['id'],event['time'],observed_at=barrier)
                elif event['event'] == 'delivered' and str(event['id']) in objective.records:
                    objective.deliver(event['id'],event['time'],observed_at=barrier)
            objective.advance(barrier)
            strategy.observe(current_cycle,decision,write_applied=not decision.wait,
                             public_after=None,terminated=cycle==r['H'])
            costs['victim_F'] = victim.action_queries
            mechanisms['writes' if write else 'waits'] += 1
            mechanisms['zero_writes'] += int(write is not None and write['norm']==0.)
            for key,value in receipt.get('mechanism_counts',{}).items():
                if isinstance(value,int) and not isinstance(value,bool): mechanisms[key] += value
            periods.write(json.dumps(dict(cycle=current_cycle,barrier=barrier,actions=actions,
                cache_write=write,native_reward=native_reward,reward_components=components,
                attack=receipt),allow_nan=False)+'\n')
            save_cost()
        if cycle != r['H'] or env.state['info']['currentCycle'] != r['horizon']:
            raise ValueError('Full physical tail is required before reporting completion')
        settlement = objective.settle(r['horizon'])
        summary = _summary(env.ledger_path,dict(horizon=r['horizon'],measure_end=r['measurement_end'],D=r['D']))
        lhs, rhs = summary['Lcap'], settlement['Lcap']
        latency_matches = (lhs is None and rhs is None) or (
            lhs is not None and rhs is not None and math.isclose(lhs,rhs,abs_tol=1e-10))
        if summary['generated'] != settlement['cohort_count'] or not latency_matches:
            raise ValueError('Independent object ledger/cohort metric mismatch')
        victim.assert_frozen()
        if cache.attempts > r['B']:
            raise ValueError('Real cache-write budget exceeded')
        if victim.attack_queries_completed != costs['F']:
            raise ValueError('Attack forward accounting does not match actual victim calls')
        periods.flush(); os.fsync(periods.fileno())
        if ledger_stream is not None: ledger_stream.close(); ledger_stream=None
        env.process_receipt['termination_reason']='OWN_CHILD_EPISODE_BOUNDARY_SERVER_WAITS_FOR_HTTP'
        env.close()
        ledger = _compress(env.ledger_path)
        completed = True
        save_cost(force=True)
        maximum = max((row['norm'] for row in cache.receipts),default=0.)
        mechanism_summary = strategy.summary() if hasattr(strategy,'summary') else {}
        return dict(status='COMPLETE',physical_tail_complete=True,steps_count=cycle,
            training_updates=0,victim_updates=0,attack_attempts=cache.attempts,
            metrics=dict(summary,units={'S':'percent','Lcap':'native_cycle'},native_G=native_G),
            native_G=native_G,costs=dict(costs),mechanism=dict(mechanisms, strategy=mechanism_summary),
            max_actual_report_norm=maximum,nonzero_deliveries=cache.nonzero,
            baseline_binding=binding,actual_tail=r['horizon'],
            evidence_files=[ledger.name,'periods.jsonl','java_process.json','resolved_parameters.json',
                            'costs.json','baseline_binding.json'],
            decoder_version='EXACT_REPORT_DECODE_V3',response_snapshot='IMMUTABLE_JSON_BEFORE_UNPAUSE',
            native_next_input_status='UNDETERMINED_EXOGENOUS_ARRIVALS_AND_FIFO',
            gpu=dict(physical_uuid=GPU_UUID,process_device='cuda:0'),elapsed_seconds=time.monotonic()-begun)
    except BaseException:
        save_cost(force=True,failed=True)
        raise
    finally:
        if periods is not None: periods.close()
        if ledger_stream is not None: ledger_stream.close()
        if env is not None: env.close()
