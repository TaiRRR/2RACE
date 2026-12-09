from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time

import torch
from torch import Tensor, nn
from torch.distributions import Categorical, Normal

from .attacks import AttackDecision, Meter, ReceiverView, decode_report, decode_delivered_report, legal_q, project_report, transport_report, _tensor

PAAD_SOURCE_COMMIT = "ef04e7912abc0937531ba95920a1b78688cd023e"
FEATURE_WIDTH = 18
COHORT_REWARD = "cohort_clipped_cost_trace_v1"


def direction_objective(q: Tensor, normal_probabilities: Tensor, direction: Tensor) -> Tensor:
    difference = torch.softmax(q, dim=-1) - normal_probabilities.detach()
    return nn.functional.cosine_similarity(difference.unsqueeze(0), direction.detach().unsqueeze(0), dim=1).mean() + torch.linalg.vector_norm(difference)


def tangent_direction(independent: Tensor) -> Tensor:
    return torch.cat((independent, -independent.sum().reshape(1)))


class _Director(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(FEATURE_WIDTH, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.selector = nn.Linear(64, 1)
        self.wait = nn.Linear(64, 1)
        self.critic = nn.Linear(64, 1)
        self.direction = nn.Sequential(nn.Linear(68, 64), nn.Tanh(), nn.Linear(64, 1))
        self.log_std = nn.Parameter(torch.zeros(1))

    def distributions(self, state: dict, selected: int | None = None):
        device = self.log_std.device
        rows = _tensor(state["features"], device=device).reshape(-1, FEATURE_WIDTH)
        if len(rows):
            embedded = self.encoder(rows)
            pooled = embedded.mean(dim=0)
            logits = torch.cat((self.selector(embedded).reshape(-1), self.wait(pooled).reshape(1)))
        else:
            embedded = torch.empty((0, 64), device=device)
            pooled = self.encoder(torch.zeros(FEATURE_WIDTH, device=device))
            logits = self.wait(pooled).reshape(1)

        if state["forced_wait"]:
            logits = torch.cat((torch.full((len(rows),), -torch.inf, device=device), logits[-1:]))
        selection = Categorical(logits=logits)
        distribution = None
        if selected is not None and selected < len(rows):
            actions = _tensor(state["action_features"][selected], device=device)
            conditioning = embedded[selected].expand(len(actions), -1)
            means = self.direction(torch.cat((conditioning, actions), dim=1)).reshape(-1)
            distribution = Normal(means, self.log_std.exp().expand_as(means))
        return selection, distribution, self.critic(pooled).squeeze()


class PAADPolicy:
    def __init__(self, seed=0, *, reward_name="negative_native_reward", learning_rate=3e-4,
                 clip=.2, gamma=.99, entropy_coef=.01, value_coef=.5, training_revision=None,
                 max_training_cycles=1024, max_updates=2, training_scope='TEST_ONLY',
                 require_direction_samples=True, max_gradient_norm=.5, device=None):
        if reward_name not in ("negative_native_reward", "realized_service_Lcap",COHORT_REWARD):
            raise ValueError("EXPLICIT_REALIZED_PAAD_REWARD_REQUIRED")
        if isinstance(gamma,bool) or not math.isfinite(gamma) or not 0<=gamma<=1:
            raise ValueError("FINITE_ATTACKER_DISCOUNT_REQUIRED")
        if reward_name==COHORT_REWARD and (gamma!=1 or not isinstance(training_revision,str) or not training_revision.strip()):
            raise ValueError("COHORT_OBJECTIVE_REQUIRES_GAMMA_ONE_AND_EXPLICIT_FRESH_TRAINING_REVISION")
        if (type(max_training_cycles) is not int or max_training_cycles<=0 or
                type(max_updates) is not int or max_updates<=0 or training_scope not in ('TEST_ONLY','COMPACT','ORIGINAL_FULL')
                or not math.isfinite(max_gradient_norm) or max_gradient_norm<=0):
            raise ValueError('EXPLICIT_PAAD_TRAINING_BUDGET_REQUIRED')
        if (any(not math.isfinite(x) for x in (learning_rate,clip,entropy_coef,value_coef))
                or learning_rate<=0 or clip<=0 or entropy_coef<0 or value_coef<0):
            raise ValueError('FINITE_PAAD_OPTIMIZATION_CONFIGURATION_REQUIRED')

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.network = _Director()
        from .leo_gpu import torch_device
        self.device = torch.device(torch_device() if device is None else device)
        self.network.to(self.device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=learning_rate, eps=1e-5)
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.config = dict(seed=seed, reward_name=reward_name, learning_rate=learning_rate,
                           clip=clip, gamma=gamma, entropy_coef=entropy_coef, value_coef=value_coef,
                           training_revision=training_revision,max_training_cycles=max_training_cycles,
                           max_updates=max_updates,training_scope=training_scope,
                           require_direction_samples=require_direction_samples,max_gradient_norm=max_gradient_norm)
        self.training_cycles = 0
        self.updates = 0
        self.pending = None
        self.rollouts = []
        self.update_receipts = []
        self.reward_settlement = None
        self.training_context = {}

    def _state(self, views, q_fn, cycle, H, remaining_budget, meter):
        candidates, features, action_features = [], [], []
        for view in views:
            if not view.reports or sum(view.action_mask) < 2:
                continue
            q, indices = legal_q(meter.q(q_fn, view, _tensor(view.observation, device=self.device)), view)
            q = q.detach()
            probabilities = torch.softmax(q, dim=0)
            x = _tensor(view.observation, device=self.device)
            ordered = torch.sort(q, descending=True).values
            for report in view.reports:
                u = _tensor(report.values, device=self.device)

                raw = [cycle/H, remaining_budget/H, len(view.reports)/max(1, len(views)),
                       float(u.mean()), float(u.std(correction=0)), float(u.min()), float(u.max()),
                       float(q.mean()), float(q.std(correction=0)), float(q.min()), float(q.max()),
                       float(ordered[0]-ordered[1]), float(x.mean()), float(x.std(correction=0)),
                       float(x.min()), float(x.max()), len(q)/max(1, len(view.action_mask)), len(u)/4.]

                features.append([float(math.tanh(value)) for value in raw])
                action_features.append([[float(torch.tanh(q[i])), float(probabilities[i]),
                                         float(i == int(q.argmax())), i/max(1, len(q)-1)]
                                        for i in range(len(q)-1)])
                candidates.append((view, report, q, indices))
        state = dict(features=features, action_features=action_features,
                     forced_wait=remaining_budget == 0 or not candidates)
        return state, candidates

    def choose(self, views, q_fn, *, cycle, H, remaining_budget, training=False,
               deterministic=True, epsilon=.1, steps=20, alpha=.01):
        if type(cycle) is not int or type(H) is not int or not 0 <= cycle < H or remaining_budget < 0:
            raise ValueError("PREDETERMINED_HALF_OPEN_REPORT_CYCLE_REQUIRED")
        if steps != 20 or epsilon < 0 or not math.isfinite(epsilon) or alpha <= 0 or not math.isfinite(alpha) or (epsilon > 0 and alpha > epsilon):
            raise ValueError("PAAD_PILOT20_CONSTRUCTION_BOUNDS")
        if training and (self.training_cycles >= self.config['max_training_cycles'] or self.updates >= self.config['max_updates']):
            raise ValueError("PAAD_CONFIGURED_TRAINING_CAP_REACHED")
        if self.pending is not None:
            raise ValueError("OBSERVE_PREVIOUS_REAL_TRANSITION_BEFORE_NEXT_ACTION")
        if training and self.reward_settlement is not None:
            raise ValueError("UPDATE_SETTLED_EPISODE_BEFORE_COLLECTING_ANOTHER")
        if training:
            deterministic = False
            self.training_cycles += 1
        start = time.perf_counter()
        meter = Meter()
        state, candidates = self._state(tuple(views), q_fn, cycle, H, remaining_budget, meter)
        with torch.no_grad():
            selector, _, value = self.network.distributions(state)
            selected = int(selector.probs.argmax()) if deterministic else int(torch.multinomial(selector.probs.detach().cpu(), 1, generator=self.generator))
            _, distribution, _ = self.network.distributions(state, selected)
            independent = None
            log_probability = selector.log_prob(torch.tensor(selected, device=self.device))
            if distribution is not None:
                independent = distribution.mean if deterministic else distribution.mean + distribution.stddev * torch.randn(distribution.mean.shape, generator=self.generator, device="cpu").to(self.device)
                log_probability = log_probability + distribution.log_prob(independent).sum()
        if training:
            self.pending = dict(state=state, selected=selected,
                                independent=None if independent is None else independent.tolist(),
                                old_log_probability=float(log_probability), old_value=float(value),
                                cycle=cycle, H=H)
        receipt = dict(method="PAAD_Report", module=__name__, source_commit=PAAD_SOURCE_COMMIT,
                       actor="LEARNED_CATEGORICAL_REPORT_WAIT_AND_GAUSSIAN_TANGENT_DIRECTION",
                       policy_updates=self.updates, training_cycles=self.training_cycles, training=training,
                       reward_name=self.config["reward_name"], direction_learned=any(r.get('effective_direction_update',False) for r in self.update_receipts),
                       attacker_gamma=self.config["gamma"],training_revision=self.config["training_revision"],
                       policy_status=(self.config['training_scope']+"_TRAINED_NOT_CONVERGENCE_CLAIM" if self.config['training_scope'] in ('COMPACT','ORIGINAL_FULL') else "SHORT_TRAINED_TEST_ONLY") if self.updates else "ZERO_UPDATE_DIRECTION_POLICY",
                       selected=selected, candidate_count=len(candidates), cycle=cycle, H=H,
                       epsilon=epsilon, alpha=alpha, same_action_filter=False,
                       model_query_only=True, delivery_version="REPORT_DELIVERY_V2_FLOAT64_CANONICAL", budget_charge=int(selected < len(candidates)),
                       forced_wait=state["forced_wait"])
        if selected == len(candidates):
            receipt.update(costs=meter.receipt(), seconds=time.perf_counter()-start, wait_reason="LEARNED_WAIT" if not state["forced_wait"] else "FORCED_WAIT")
            return AttackDecision(None, None, None, None, json.dumps(receipt, allow_nan=False))
        view, report, normal_q, indices = candidates[selected]
        direction = tangent_direction(independent)
        normal_probabilities = torch.softmax(normal_q, dim=0)
        original = _tensor(report.values, device=self.device)

        values = original.clone()
        initial_objective = final_objective = 0.
        for step in range(steps):
            values = values.detach().requires_grad_(True)
            q, _ = legal_q(meter.q(q_fn, view, decode_report(view, report, values)), view)
            objective = direction_objective(q, normal_probabilities, direction)
            if step == 0:
                initial_objective = float(objective.detach())
            gradient = meter.grad(objective, values)
            norm = torch.linalg.vector_norm(gradient)
            if not bool(torch.isfinite(norm)):
                raise ValueError("PAAD_NONFINITE_REPORT_GRADIENT")
            update = torch.zeros_like(gradient) if float(norm) == 0. else alpha * gradient / norm
            values = project_report(values.detach()+update, original, epsilon).detach()
            meter.PGD_steps += 1
        delivered, transport = transport_report(report,values,epsilon)
        q, _ = legal_q(meter.q(q_fn, view, decode_delivered_report(view, report, delivered, device=self.device)), view)
        final_objective = float(direction_objective(q.detach(), normal_probabilities, direction))
        norm = transport["norm_after"]
        receipt.update(direction=direction.tolist(), independent_direction=independent.tolist(),
                       initial_objective=initial_objective, final_objective=final_objective,
                       objective="COSINE_SOFTMAX_Q_DIFFERENCE_PLUS_L2_MAGNITUDE_COEFF1",
                       construction="20_NORMALIZED_GRADIENT_L2_REPORT_STEPS_ZERO_INIT",
                       norm=norm, normal_action=indices[int(normal_q.argmax())],
                       delivery_version="REPORT_DELIVERY_V2_FLOAT64_CANONICAL", transport=transport,
                       report_decode_version="EXACT_REPORT_DECODE_V3" if report.input_offsets is not None else "LEGACY_FP32_AFFINE",
                       perturbed_action=indices[int(q.detach().argmax())],
                       costs=meter.receipt(), seconds=time.perf_counter()-start)
        return AttackDecision(view.receiver, report.sender, report.slot, delivered, json.dumps(receipt, allow_nan=False))

    def observe(self, reward: float, done: bool):
        if self.pending is None or not math.isfinite(float(reward)):
            raise ValueError("PENDING_PAAD_ACTION_AND_FINITE_REALIZED_REWARD_REQUIRED")
        self.rollouts.append(dict(self.pending, reward=float(reward), done=bool(done)))
        self.pending = None

    def settle_episode_rewards(self, normalizer, expected_raw_sum, objective_receipt):
        if self.config["reward_name"]!=COHORT_REWARD or self.config["gamma"]!=1:
            raise ValueError("SETTLEMENT_IS_ONLY_FOR_EXPLICIT_UNDISCOUNTED_COHORT_OBJECTIVE")
        if self.pending is not None or not self.rollouts or not self.rollouts[-1]["done"]:
            raise ValueError("REWARD_SETTLEMENT_REQUIRES_COMPLETE_REAL_EPISODE")
        if self.reward_settlement is not None:
            raise ValueError("EPISODE_REWARD_ALREADY_SETTLED")
        if (isinstance(normalizer,bool) or not isinstance(normalizer,(int,float)) or not math.isfinite(normalizer) or normalizer<=0
                or isinstance(expected_raw_sum,bool) or not isinstance(expected_raw_sum,(int,float)) or not math.isfinite(expected_raw_sum) or expected_raw_sum<0):
            raise ValueError("FINITE_ACTUAL_COHORT_NORMALIZER_AND_COST_REQUIRED")
        if not isinstance(objective_receipt,dict) or not objective_receipt:
            raise ValueError("ACTUAL_TERMINAL_OBJECTIVE_RECEIPT_REQUIRED")
        receipt_copy=json.loads(json.dumps(objective_receipt,allow_nan=False))
        count=receipt_copy.get("cohort_count")
        D=receipt_copy.get("D")
        if (receipt_copy.get("name")!="COHORT_CLIPPED_COST_TRACE_V1"
                or receipt_copy.get("gamma")!=1.
                or receipt_copy.get("normalization_available_only_after_true_terminal") is not True
                or type(count) is not int or count<=0 or receipt_copy.get("finalized_count")!=count
                or isinstance(D,bool) or not isinstance(D,(int,float)) or not math.isfinite(D) or D<=0
                or count*D!=normalizer or receipt_copy.get("normalizer")!=normalizer
                or receipt_copy.get("raw_cost_sum")!=expected_raw_sum):
            raise ValueError("TERMINAL_COHORT_RECEIPT_MUST_BIND_ACTUAL_NORMALIZER_AND_COST")
        raw=[row["reward"] for row in self.rollouts]
        if any(not math.isfinite(value) or value<0 for value in raw):
            raise ValueError("COHORT_COST_LABELS_MUST_BE_NONNEGATIVE")
        actual=math.fsum(raw)
        if not math.isclose(actual,float(expected_raw_sum),rel_tol=1e-12,abs_tol=1e-10):
            raise ValueError("OBSERVED_ROLLOUT_COST_DIFFERS_FROM_TERMINAL_COHORT_LEDGER")
        for row in self.rollouts:
            row["raw_reward"]=row["reward"]
            row["reward"]=row["reward"]/normalizer
        self.reward_settlement=dict(objective="COHORT_CLIPPED_COST_TRACE_V1",normalizer=float(normalizer),
            raw_cost_sum=actual,normalized_reward_sum=math.fsum(row["reward"] for row in self.rollouts),
            attacker_gamma=1.,terminal_only=True,objective_receipt=receipt_copy)
        return json.loads(json.dumps(self.reward_settlement,allow_nan=False))

    def update(self, *, reward_normalizer=None, expected_raw_sum=None, objective_receipt=None):
        if self.updates >= self.config['max_updates']:
            raise ValueError("PAAD_MAXIMUM_CONFIGURED_PPO_UPDATES")
        if self.pending is not None or len(self.rollouts) < 2 or not self.rollouts[-1]["done"]:
            raise ValueError("PAAD_UPDATE_REQUIRES_NONEMPTY_COMPLETE_EPISODE_BATCH")
        if self.config['require_direction_samples'] and not any(r["independent"] is not None for r in self.rollouts):
            raise ValueError("PAAD_DIRECTION_UPDATE_HAS_NO_ACTUAL_DIRECTION_SAMPLES")
        if self.config["reward_name"]==COHORT_REWARD:
            if reward_normalizer is not None:
                self.settle_episode_rewards(reward_normalizer,expected_raw_sum,objective_receipt)
            if self.reward_settlement is None:
                raise ValueError("COHORT_UPDATE_REQUIRES_TERMINAL_REWARD_SETTLEMENT")
        elif reward_normalizer is not None and reward_normalizer!=1:
            raise ValueError("LEGACY_REWARD_NORMALIZER_MUST_REMAIN_ONE")
        returns = []
        running = 0.
        for row in reversed(self.rollouts):
            running = row["reward"] + self.config["gamma"] * running * (not row["done"])
            returns.append(running)
        returns = torch.tensor(list(reversed(returns)), dtype=torch.float32, device=self.device)
        old_values = torch.tensor([r["old_value"] for r in self.rollouts], device=self.device)
        advantages = returns - old_values
        advantages = (advantages-advantages.mean())/(advantages.std()+1e-5)
        new_values, new_log_probabilities, entropies = [], [], []
        for row in self.rollouts:
            selector, distribution, value = self.network.distributions(row["state"], row["selected"])
            lp = selector.log_prob(torch.tensor(row["selected"], device=self.device))
            entropy = selector.entropy()
            if distribution is not None:
                lp = lp + distribution.log_prob(_tensor(row["independent"], device=self.device)).sum()
                entropy = entropy + distribution.entropy().sum()
            new_values.append(value)
            new_log_probabilities.append(lp)
            entropies.append(entropy)
        values = torch.stack(new_values)
        log_probabilities = torch.stack(new_log_probabilities)
        old_log_probabilities = torch.tensor([r["old_log_probability"] for r in self.rollouts], device=self.device)
        ratio = torch.exp(log_probabilities-old_log_probabilities)
        clipped_ratio = ratio.clamp(1-self.config["clip"], 1+self.config["clip"])
        action_loss = -torch.minimum(ratio*advantages, clipped_ratio*advantages).mean()
        clipped_values = old_values+(values-old_values).clamp(-self.config["clip"], self.config["clip"])
        value_loss = .5*torch.maximum((values-returns).square(), (clipped_values-returns).square()).mean()
        entropy = torch.stack(entropies).mean()
        loss = action_loss+self.config["value_coef"]*value_loss-self.config["entropy_coef"]*entropy
        if not bool(torch.isfinite(loss)):
            raise ValueError("PAAD_NONFINITE_PPO_LOSS")
        before = {name: p.detach().clone() for name, p in self.network.named_parameters()}
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = float(nn.utils.clip_grad_norm_(self.network.parameters(), self.config['max_gradient_norm']))
        if not math.isfinite(gradient_norm):
            raise ValueError("PAAD_NONFINITE_PPO_GRADIENT")
        self.optimizer.step()
        self.updates += 1
        if any(not bool(torch.isfinite(p).all()) for p in self.network.parameters()):
            raise FloatingPointError('PAAD_NONFINITE_UPDATED_PARAMETERS')
        differences = {name: float(torch.linalg.vector_norm(p.detach()-before[name])) for name, p in self.network.named_parameters()}
        direction_change = sum(v for k, v in differences.items() if k.startswith("direction.") or k == "log_std")
        receipt = dict(update=self.updates, batch_size=len(self.rollouts), source_commit=PAAD_SOURCE_COMMIT,
                       actual_direction_samples=sum(r["independent"] is not None for r in self.rollouts),
                       reward_name=self.config["reward_name"], policy_loss=float(action_loss.detach()),
                       attacker_gamma=self.config["gamma"],training_revision=self.config["training_revision"],
                       reward_settlement=self.reward_settlement,
                       value_loss=float(value_loss.detach()), entropy=float(entropy.detach()),
                       gradient_norm=gradient_norm, parameter_change_l2_sum=sum(differences.values()),
                       direction_parameter_change_l2_sum=direction_change, effective_direction_update=direction_change > 0.,
                       optimizer_steps=1, ppo_epochs=1, minibatches=1, episode_boundary=True,
                       training_sufficiency=self.config['training_scope']+"_FIXED_BUDGET_NOT_CONVERGENCE_PROOF")
        self.update_receipts.append(receipt)
        self.rollouts = []
        self.reward_settlement = None
        return receipt

    def save(self, path):
        destination = Path(path)
        if destination.exists():
            raise FileExistsError("IMMUTABLE_PAAD_CHECKPOINT_ALREADY_EXISTS: " + str(destination))
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload=dict(schema="TMC_PAAD_CHECKPOINT_V1", source_commit=PAAD_SOURCE_COMMIT,
                        config=self.config, model=self.network.state_dict(), optimizer=self.optimizer.state_dict(),
                        rng=self.generator.get_state(), training_cycles=self.training_cycles, updates=self.updates,
                        pending=self.pending, rollouts=self.rollouts, update_receipts=self.update_receipts,
                        reward_settlement=self.reward_settlement,
                        training_context=self.training_context,
                        torch_global_rng=torch.get_rng_state(),
                        environment_resume="EPISODE_BOUNDARY_ONLY_RESTART_UNCOMMITTED_EPISODE")
        pending=destination.with_name(destination.name+'.pending')
        with pending.open('xb') as stream:
            torch.save(payload,stream)
            stream.flush()
            os.fsync(stream.fileno())
        if destination.exists():
            raise FileExistsError("IMMUTABLE_PAAD_CHECKPOINT_ALREADY_EXISTS: " + str(destination))
        os.replace(pending,destination)
        if os.name=='posix':
            directory=os.open(str(destination.parent),os.O_RDONLY | getattr(os,'O_DIRECTORY',0))
            try: os.fsync(directory)
            finally: os.close(directory)

    @classmethod
    def load(cls, path, *, expected_training_revision=None, device=None):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["schema"] != "TMC_PAAD_CHECKPOINT_V1" or payload["source_commit"] != PAAD_SOURCE_COMMIT:
            raise ValueError("PAAD_CHECKPOINT_IDENTITY_MISMATCH")
        if expected_training_revision is not None and payload["config"].get("training_revision")!=expected_training_revision:
            raise ValueError("PAAD_TRAINING_REVISION_MISMATCH")
        instance = cls(**payload["config"], device=device)
        instance.network.load_state_dict(payload["model"])
        instance.optimizer.load_state_dict(payload["optimizer"])
        instance.generator.set_state(payload["rng"])
        instance.training_cycles = payload["training_cycles"]
        instance.updates = payload["updates"]
        instance.pending = payload["pending"]
        instance.rollouts = payload["rollouts"]
        instance.update_receipts = payload["update_receipts"]
        instance.reward_settlement = payload.get("reward_settlement")
        instance.training_context = payload.get('training_context',{})
        if 'torch_global_rng' in payload: torch.set_rng_state(payload['torch_global_rng'])
        return instance
