import random

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from marl_algs.RIAL import RIAL


class QNetworkContinuous(nn.Module):
    def __init__(self, env_action_space, state_dim, msg_space, hidden_dim):
        super(QNetworkContinuous, self).__init__()

        self.action_dim = env_action_space
        self.env_obs_len = msg_space

        self.fc_1 = nn.Linear(state_dim, hidden_dim)
        self.fc_2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_3 = nn.Linear(hidden_dim, self.action_dim)

    def forward(self, inp):
        x1 = F.leaky_relu(self.fc_1(inp))
        x2 = F.leaky_relu(self.fc_2(x1))
        x3 = self.fc_3(x2)

        return x3, inp[:self.env_obs_len]


class ObservationSharing(RIAL):
    comms_method = 'whole_obs'

    def get_action(self, state, deterministic=True):
        with torch.no_grad():
            if self.device.type != 'cpu':
                state = torch.as_tensor(state, dtype=torch.float32, device=self.device)
                values, messages = self.Q_1(state)
                values = values.cpu()
                messages = messages.cpu()
            else:
                state = torch.Tensor(state)
                values, messages = self.Q_1(state)
            if not deterministic and random.random() <= self.eps:
                env_action = np.random.randint(0, self.Q_1.action_dim)
            else:
                env_action = np.argmax(values.numpy())
        return [env_action, messages]

    def get_action_logits(self, state):
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        values, messages = self.Q_1(state)
        return values

    def select_action(self, state, deterministic=False):


        with torch.no_grad():
            if self.device.type != 'cpu':
                state = torch.as_tensor(state, dtype=torch.float32, device=self.device)
                values, messages = self.Q_1(state)
                values = values.cpu()
                messages = messages.cpu()
            else:
                state = torch.Tensor(state)
                values, messages = self.Q_1(state)

        if not deterministic and random.random() <= self.eps:
            action = np.random.randint(0, self.Q_1.action_dim)
        else:
            action = np.argmax(values.numpy())
        return action, messages

    def train(self, episode_num):
        if self.batch_size <= len(self.memory) and episode_num % self.update_step == 0:
            total_loss = 0
            for _ in range(self.update_repeats):
                states, actions, next_states, rewards, is_done = self.memory.sample(self.batch_size)
                states = states.to(self.device)
                next_states = next_states.to(self.device)
                rewards = rewards.to(self.device)
                is_done = is_done.to(self.device)

                q_values, messages = self.Q_1(states)
                env_actions = actions.remainder(self.Q_1.action_dim).to(self.device)

                q_value = q_values.gather(1, env_actions.unsqueeze(1)).squeeze(1)
                next_q_state_values, next_messages = self.Q_2(next_states)
                next_q_value = next_q_state_values.max(dim=-1)[0]
                expected_q_value = rewards + self.gamma * next_q_value * (1 - is_done)

                loss = nn.MSELoss()(q_value, expected_q_value.detach())
                if loss == torch.inf:
                    raise ValueError('Loss is inf!')
                elif loss == torch.nan:
                    raise ValueError('Loss is nan!')

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                total_loss += loss.detach()

            if episode_num % (self.update_step*self.tau) == 0:
                self.update_parameters()

            self.scheduler.step()
            self.eps = max(self.eps * self.eps_decay, self.eps_min)
            return {'loss': total_loss/self.update_repeats}
        return {}

    def create_network(self):
        return QNetworkContinuous(env_action_space=self.env_action_space, state_dim=self.observation_space, msg_space=self.msg_space,
                        hidden_dim=self.hidden_dim).to(self.device)

    def end_of_step(self, state, action, next_state, reward, done, info, next_info):
        self.memory.update(state, {agent: a[0] for agent, a in action.items()}, next_state, reward, done)
