import random

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim.lr_scheduler import StepLR

from marl_algs.BaseAlg import BaseAlg


"""
Implementation of Double DQN for gym environments with discrete action space.
"""

"""
The Q-Network has as input a state s and outputs the state-action values q(s,a_1), ..., q(s,a_n) for all n actions.
"""


class QNetwork(nn.Module):
    def __init__(self, env_action_space, state_dim, msg_space, hidden_dim):
        super(QNetwork, self).__init__()
        self.num_msg_actions = pow(2, msg_space)

        self.action_dim = env_action_space * self.num_msg_actions

        self.fc_1 = nn.Linear(state_dim, hidden_dim)
        self.fc_2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_3 = nn.Linear(hidden_dim, self.action_dim)

    def forward(self, inp):
        x1 = F.leaky_relu(self.fc_1(inp))
        x2 = F.leaky_relu(self.fc_2(x1))
        x3 = self.fc_3(x2)

        return x3


"""
memory to save the state, action, reward sequence from the current episode.
"""


class Memory:
    def __init__(self, max_len, state_size, device):
        self.rewards = torch.zeros(max_len)
        self.state = torch.zeros((max_len, state_size))
        self.next_state = torch.zeros((max_len, state_size))
        self.action = torch.zeros(max_len, dtype=torch.long)
        self.is_done = torch.zeros(max_len)
        self.count = 0
        self.max_len = max_len
        self.device = device

    def __len__(self):
        return min(self.max_len, self.count)

    def update(self, state, action, next_state, reward, done):
        for agent in state.keys():
            idx = self.count % self.max_len
            self.state[idx] = torch.tensor(state[agent])
            self.action[idx] = action[agent]
            self.next_state[idx] = torch.tensor(next_state[agent])
            self.rewards[idx] = reward
            self.is_done[idx] = done
            self.count += 1

    def sample(self, batch_size):
        idx = random.sample(range(0, len(self) - 1), batch_size)
        return self.state[idx], self.action[idx], self.next_state[idx], self.rewards[idx], self.is_done[idx]


    def reset(self):
        self.rewards = torch.zeros_like(self.rewards)
        self.state = torch.zeros_like(self.state)
        self.action = torch.zeros_like(self.action)
        self.is_done = torch.zeros_like(self.is_done)
        self.count = 0


class RIAL(BaseAlg):
    comms_method = 'discrete'

    def __init__(self, agents, env_action_space, observation_space, msg_space, measure_repeats=100,
                 measure_step=250, min_episodes=20, device=None, save_folder=None, tau: int = 1, **h_params):

        super().__init__(agents=agents, env_action_space=env_action_space,
                         observation_space=observation_space, msg_space=msg_space, measure_repeats=measure_repeats,
                 measure_step=measure_step, min_episodes=min_episodes, device=device, save_folder=save_folder)
        self.env_action_space = env_action_space
        self.batch_size = int(h_params.get('batch_size', 256))
        self.update_step = int(h_params.get('update_step', 16))
        self.update_repeats = int(h_params.get('update_repeats', 64))
        self.max_memory_size = int(h_params.get('max_memory_size', 15000))
        assert self.max_memory_size >= self.batch_size

        self.tau = tau

        self.lr = h_params.get('lr', 1e-3)
        self.lr_step = h_params.get('lr_step', 100)
        self.lr_gamma = h_params.get('lr_gamma', 0.9)
        self.hidden_dim = h_params.get('hidden_dim', 64)
        self.eps = h_params.get('eps', 1)
        self.eps_decay = h_params.get('eps_decay', 0.995)
        self.eps_min = h_params.get('eps_min', 0.01)
        self.gamma = h_params.get('gamma', 0.99)

        self.Q_1 = self.create_network()
        self.Q_2 = self.create_network()
        self.model_file = h_params.get('model_file')
        if self.model_file is not None:
            self.Q_1.load_state_dict(torch.load(self.model_file, map_location=self.device))

        self.update_parameters()


        for param in self.Q_2.parameters():
            param.requires_grad = False

        self.optimizer = torch.optim.Adam(self.Q_1.parameters(), lr=self.lr)
        self.scheduler = StepLR(self.optimizer, step_size=self.lr_step, gamma=self.lr_gamma)

        self.memory = Memory(self.max_memory_size, self.observation_space, self.device)

    def get_action(self, state):
        with torch.no_grad():
            if self.device.type != 'cpu':
                state = torch.Tensor(state).to(self.device)
                values = self.Q_1(state)
                values = values.cpu()
            else:
                state = torch.Tensor(state)
                values = self.Q_1(state)
            action = np.argmax(values.numpy())

        env_action = np.remainder(action, self.env_action_space)
        msg_action = (action - env_action) // self.env_action_space
        return [env_action, msg_action]

    def get_action_logits(self, state):


        return self.Q_1(torch.as_tensor(state, dtype=torch.float32, device=self.device))

    def select_action(self, state, deterministic=False):

        if not deterministic and random.random() <= self.eps:
            action = np.random.randint(0, self.Q_1.action_dim)
        else:
            with torch.no_grad():
                if self.device.type != 'cpu':
                    state = torch.Tensor(state).to(self.device)
                    values = self.Q_1(state)
                    values = values.cpu()
                else:
                    state = torch.Tensor(state)
                    values = self.Q_1(state)
            action = np.argmax(values.numpy())
        return action

    def train(self, episode_num):
        if self.batch_size <= len(self.memory) and episode_num % self.update_step == 0:
            total_loss = 0
            for _ in range(self.update_repeats):
                states, actions, next_states, rewards, is_done = self.memory.sample(self.batch_size)
                states = states.to(self.device)
                next_states = next_states.to(self.device)
                rewards = rewards.to(self.device)
                is_done = is_done.to(self.device)

                q_values = self.Q_1(states)
                env_actions = actions.remainder(self.Q_1.action_dim).to(self.device)
                q_value = q_values.gather(1, env_actions.unsqueeze(1)).squeeze(1)
                next_q_state_values = self.Q_2(next_states)
                next_q_value = next_q_state_values.max(dim=-1)[0]
                expected_q_value = rewards + self.gamma * next_q_value * (1 - is_done)

                loss = nn.MSELoss()(q_value, expected_q_value.detach())

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                total_loss += loss.detach()

            if episode_num % (self.update_step*self.tau) == 0:
                self.update_parameters()

            self.scheduler.step()
            self.eps = max(self.eps * self.eps_decay, self.eps_min)
            return {'loss': total_loss}
        return {}

    def evaluate(self, env, repeats):
        self.Q_1.eval()
        results = super(RIAL, self).evaluate(env, repeats)
        self.Q_1.train()
        return results

    def evaluate_with_logging(self, env, repeats):
        self.Q_1.eval()
        results = super(RIAL, self).evaluate_with_logging(env, repeats)
        self.Q_1.train()
        return results

    def update_parameters(self):
        self.Q_2.load_state_dict(self.Q_1.state_dict())

    def create_network(self):
        return QNetwork(env_action_space=self.env_action_space, state_dim=self.observation_space, msg_space=self.msg_space,
                        hidden_dim=self.hidden_dim).to(self.device)

    def get_model(self):
        return [self.Q_1,]

    def end_of_step(self, state, action, next_state, reward, done, info, next_info):
        self.memory.update(state, action, next_state, reward, done)
