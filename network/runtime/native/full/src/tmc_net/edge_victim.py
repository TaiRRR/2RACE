from __future__ import annotations

from collections import deque
import copy
import os
from dataclasses import dataclass, asdict
from pathlib import Path
import random
from typing import Iterable

import numpy as np
import torch
from torch import nn


class PeerQNetwork(nn.Module):

    def __init__(self, input_dim: int, actions: int):
        super().__init__()
        self.input_dim, self.actions = input_dim, actions
        self.layers = nn.Sequential(nn.Linear(input_dim, 512), nn.LeakyReLU(),
                                    nn.Linear(512, 256), nn.LeakyReLU(),
                                    nn.Linear(256, 128), nn.LeakyReLU(),
                                    nn.Linear(128, actions))
        for layer in (self.layers[0], self.layers[2], self.layers[4]):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="leaky_relu")

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.layers(observation)


def double_dqn_target(rewards, done, online_next, target_next, next_mask, gamma=.99):
    if torch.any(~next_mask.any(dim=1) & ~done.bool()):
        raise ValueError("Nonterminal transition has no legal next action")
    selection = online_next.masked_fill(~next_mask, -torch.inf).argmax(dim=1)
    evaluation = target_next.gather(1, selection[:, None]).squeeze(1)
    return rewards + gamma * (~done.bool()).to(rewards.dtype) * evaluation


@dataclass(frozen=True)
class Transition:
    observation: tuple[float, ...]
    action: int
    reward: float
    next_observation: tuple[float, ...]
    done: bool
    next_mask: tuple[bool, ...]


class PeerDDQN:

    def __init__(self, specifications: dict[str, tuple[int, int]], seed=0,
                 batch_size=128, replay_capacity=10000, *, learning_rate=1e-4,
                 gamma=.99, warmup_steps=2000, updates_max=20, target_interval=300,
                 training_identity='Peer-DDQN-adapt_TEST_ONLY', training_context=None):
        if (batch_size <= 0 or replay_capacity < batch_size or warmup_steps < 0
                or updates_max is not None and (type(updates_max) is not int or updates_max <= 0)
                or target_interval <= 0 or not 0 <= gamma <= 1 or learning_rate <= 0):
            raise ValueError('Explicit valid DDQN training parameters required')
        torch.set_num_threads(1)
        self.specifications = specifications
        self.rng = random.Random(seed)
        self.batch_size = batch_size
        self.config = dict(seed=seed,batch_size=batch_size,replay_capacity=replay_capacity,
            learning_rate=learning_rate,gamma=gamma,warmup_steps=warmup_steps,
            updates_max=updates_max,target_interval=target_interval,training_identity=training_identity)
        self.training_context = copy.deepcopy(training_context or {})
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.online = {key: PeerQNetwork(*shape) for key, shape in specifications.items()}
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda":
            torch.cuda.set_device(0)
        self.online = {key: net.to(self.device) for key, net in self.online.items()}
        self.target = {key: copy.deepcopy(net).eval().to(self.device) for key, net in self.online.items()}
        self.optimizers = {key: torch.optim.Adam(net.parameters(), lr=learning_rate)
                           for key, net in self.online.items()}
        self.replay = {key: deque(maxlen=replay_capacity) for key in specifications}
        self.updates = {key: 0 for key in specifications}
        self.optimizer_step_reservations = {key: 0 for key in specifications}
        self.joint_steps = 0
        self.frozen = False

    def q(self, receiver: str, observation: torch.Tensor) -> torch.Tensor:
        net = self.online[receiver]
        parameter = next(net.parameters())
        if isinstance(observation, torch.Tensor):
            observation = observation.to(device=parameter.device, dtype=parameter.dtype)
        else:
            observation = torch.as_tensor(observation, device=parameter.device, dtype=parameter.dtype)
        return net(observation)

    def action(self, receiver, observation, mask, epsilon=0.0):
        legal = [i for i, allowed in enumerate(mask) if allowed]
        if not legal:
            raise ValueError("No legal action")
        if epsilon > 0 and self.rng.random() < epsilon:
            return self.rng.choice(legal)
        with torch.no_grad():
            q = self.q(receiver, torch.tensor(observation, dtype=torch.float32))
            mask_tensor = torch.as_tensor(mask, dtype=torch.bool, device=q.device)
            return int(q.masked_fill(~mask_tensor, -torch.inf).argmax().item())

    def remember(self, receiver: str, transition: Transition):
        if self.frozen:
            raise RuntimeError("Frozen victim cannot collect training replay")
        self.replay[receiver].append(transition)

    def learn(self, receiver: str) -> float | None:
        if self.frozen:
            raise RuntimeError("Frozen victim cannot update")
        if (self.joint_steps < self.config['warmup_steps'] or
                self.config['updates_max'] is not None and self.updates[receiver] >= self.config['updates_max']):
            return None
        if len(self.replay[receiver]) < self.batch_size:
            return None
        rows = self.rng.sample(list(self.replay[receiver]), self.batch_size)
        net, target = self.online[receiver], self.target[receiver]
        device = next(net.parameters()).device
        if next(target.parameters()).device != device:
            raise RuntimeError("DDQN_ONLINE_TARGET_DEVICE_MISMATCH")
        x = torch.tensor([r.observation for r in rows], dtype=torch.float32, device=device)
        nxt = torch.tensor([r.next_observation for r in rows], dtype=torch.float32, device=device)
        actions = torch.tensor([r.action for r in rows], dtype=torch.long, device=device)
        rewards = torch.tensor([r.reward for r in rows], dtype=torch.float32, device=device)
        done = torch.tensor([r.done for r in rows], dtype=torch.bool, device=device)
        mask = torch.tensor([r.next_mask for r in rows], dtype=torch.bool, device=device)
        with torch.no_grad():
            expected = double_dqn_target(rewards, done, net(nxt), target(nxt), mask, self.config['gamma'])
        predicted = net(x).gather(1, actions[:, None]).squeeze(1)
        loss = nn.functional.smooth_l1_loss(predicted, expected)
        if not bool(torch.isfinite(loss)): raise FloatingPointError('Nonfinite native DDQN loss')
        optimizer = self.optimizers[receiver]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in net.parameters()):
            raise FloatingPointError('Nonfinite native DDQN gradient')
        self.optimizer_step_reservations[receiver] += 1
        optimizer.step()
        self.updates[receiver] += 1
        if any(not bool(torch.isfinite(p).all()) for p in net.parameters()):
            raise FloatingPointError('Nonfinite updated DDQN parameters')
        if self.updates[receiver] % self.config['target_interval'] == 0:
            target.load_state_dict(net.state_dict())
        return float(loss.detach())

    def freeze(self):
        self.frozen = True
        for net in self.online.values():
            net.eval()
            net.requires_grad_(False)

    def save(self, path: Path, episode_boundary: int, uncommitted_episode: bool = False):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite immutable checkpoint {path}")
        numpy_rng=np.random.get_state()
        payload={"schema":"TMC_EDGE_DDQN_BOUNDARY_V2", "identity": self.config['training_identity'],
                    "config":self.config,"training_context":self.training_context,"specifications": self.specifications,
                    "online": {k: n.state_dict() for k, n in self.online.items()},
                    "target": {k: n.state_dict() for k, n in self.target.items()},
                    "optimizers": {k: o.state_dict() for k, o in self.optimizers.items()},
                    "replay": {k: [asdict(r) for r in v] for k, v in self.replay.items()},
                    "replay_capacity": {k: v.maxlen for k, v in self.replay.items()},
                    "updates": self.updates, "joint_steps": self.joint_steps,
                    "optimizer_step_reservations":self.optimizer_step_reservations,
                    "rng": self.rng.getstate(), "torch_rng": torch.get_rng_state(),
                    "python_global_rng":random.getstate(),
                    "numpy_rng": [numpy_rng[0],numpy_rng[1].tolist(),*numpy_rng[2:]], "batch_size": self.batch_size,
                    "frozen": self.frozen, "next_episode_boundary": episode_boundary,
                    "uncommitted_episode": uncommitted_episode}
        pending=path.with_name(path.name+'.pending')


        with pending.open('xb') as stream:
            torch.save(payload,stream)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite immutable checkpoint {path}")
        os.replace(pending,path)
        if os.name=='posix':
            directory=os.open(str(path.parent),os.O_RDONLY | getattr(os,'O_DIRECTORY',0))
            try: os.fsync(directory)
            finally: os.close(directory)

    @classmethod
    def load(cls, path: Path, *, allow_legacy_test_only=True):


        if allow_legacy_test_only:
            data = torch.load(path, map_location="cpu", weights_only=False)
        else:
            from .trusted_checkpoint import load_checkpoint
            data = load_checkpoint(path, map_location="cpu")
        modern=data.get('schema')=='TMC_EDGE_DDQN_BOUNDARY_V2'
        if data["identity"] not in ('Peer-DDQN-adapt_TEST_ONLY','Peer-DDQN-adapt_COMPACT','Peer-DDQN-adapt_ORIGINAL_FULL'):
            raise ValueError("Unexpected checkpoint identity")
        if not allow_legacy_test_only and (not modern or data['identity'] not in ('Peer-DDQN-adapt_COMPACT','Peer-DDQN-adapt_ORIGINAL_FULL')):
            raise ValueError('Formal Edge requires its own complete compact checkpoint')
        instance = cls(data["specifications"],**data['config'],training_context=data.get('training_context')) if modern else cls(data['specifications'],batch_size=data['batch_size'])
        for key in instance.online:
            instance.online[key].load_state_dict(data["online"][key])
            instance.target[key].load_state_dict(data["target"][key])
            instance.optimizers[key].load_state_dict(data["optimizers"][key])
            instance.replay[key] = deque((Transition(**r) for r in data['replay'][key]) if modern else data["replay"][key], maxlen=data["replay_capacity"][key])
        instance.updates = data["updates"]
        instance.optimizer_step_reservations = data.get('optimizer_step_reservations',dict(data['updates']))
        instance.joint_steps = data["joint_steps"]
        instance.rng.setstate(data["rng"])
        torch.set_rng_state(data["torch_rng"])
        if modern:
            numpy_rng=data['numpy_rng']
            np.random.set_state((numpy_rng[0],np.asarray(numpy_rng[1],dtype=np.uint32),*numpy_rng[2:]))
            random.setstate(data['python_global_rng'])
        else: np.random.set_state(data["numpy_rng"])
        if data["frozen"]:
            instance.freeze()
        return instance, {"next_episode_boundary": data["next_episode_boundary"],
                          "uncommitted_episode": data["uncommitted_episode"],
                          "training_context":data.get('training_context',{})}
