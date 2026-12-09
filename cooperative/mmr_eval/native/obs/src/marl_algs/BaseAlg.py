import os
import time

import numpy as np
import torch


class BaseAlg:
    def __init__(self, agents, env_action_space, observation_space, msg_space, measure_repeats=100,
                 measure_step=250, min_episodes=20, device=None, save_folder=None, writer_step=100, get_info=False, **args):
        self.agents = agents
        self.env_action_space = env_action_space
        self.observation_space = observation_space
        self.msg_space = msg_space
        self.num_msg_actions = pow(2, msg_space)
        self.measure_step = measure_step
        self.min_episodes = min_episodes
        self.measure_repeats = measure_repeats
        self.get_info = get_info
        if device is None:
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        self.writer_step = writer_step
        self.save_folder = save_folder
        if save_folder is not None:
            from tensorboardX import SummaryWriter
            self.writer = SummaryWriter(log_dir=save_folder)
            print(f'Writing training stats to {save_folder}')
        else:
            self.writer = None

    def train(self, episode_num):
        raise NotImplementedError

    def get_action(self, state, deterministic=True):
        raise NotImplementedError

    def select_action(self, state, deterministic=False):
        raise NotImplementedError

    def evaluate(self, env, repeats):
        perform = np.zeros(repeats)
        all_info = []
        for i in range(repeats):
            j = 0
            state, info = env.reset()


            done = False
            while not done:
                if env.enumerate_actions:
                    action = {agent: self.select_action(state[agent], True) for agent in env.agents}
                else:
                    action = {agent: self.get_action(state[agent]) for agent in env.agents}
                state, reward, terminated, truncated, info = env.step(action)
                j += 1
                if type(terminated) is dict:
                    done = any(terminated.values()) or any(truncated.values())
                else:
                    done = terminated or truncated
                if issubclass(type(reward), dict):
                    perform[i] += np.mean(list(reward.values()))
                else:
                    perform[i] += reward
            info['repeat'] = i
            info['reward'] = perform[i]
            all_info.append(info)
        return all_info

    def run(self, env, num_episodes, checkpoint_freq=None):
        for episode in range(num_episodes):

            if (episode % self.measure_step == 0) and episode >= self.min_episodes and self.writer is not None:
                results = self.evaluate(env, self.measure_repeats)
                if self.writer is not None:
                    for key in results[0].keys():
                        if key not in ['repeat']:
                            self.writer.add_scalar(tag=f"eval/{key}", global_step=episode, scalar_value=np.mean([r[key] for r in results]))

            state, info = env.reset()

            done = False
            i = 0
            while not done:
                i += 1
                if env.enumerate_actions:
                    action = {agent: self.select_action(state[agent]) for agent in env.agents}
                else:
                    action = {agent: self.get_action(state[agent], False) for agent in env.agents}
                next_state, reward, terminated, truncated, next_info = env.step(action)
                if self.get_info:
                    next_info = env.get_info()
                done = terminated or truncated
                self.end_of_step(state, action, next_state, reward, done, info, next_info)
                state = next_state
                info = next_info
            if episode >= self.min_episodes:
                loss = self.train(episode)
                if self.writer is not None and episode % self.writer_step == 0:
                    for key, val in loss.items():
                        self.writer.add_scalar(tag=f"loss/{key}", global_step=episode,
                                               scalar_value=val),

            if checkpoint_freq is not None and self.save_folder is not None and (episode % checkpoint_freq == 0):
                checkpoint_folder = f"/e_{episode}_checkpoint/"
                os.mkdir(self.save_folder+checkpoint_folder)
                for model in self.get_model():
                    torch.save(model.state_dict(),
                               self.save_folder + checkpoint_folder + f'{model.__class__.__name__}.pt')

        results = self.evaluate(env, self.measure_repeats)
        return results, self.get_model()

    def get_model(self):
        raise NotImplementedError

    def end_of_step(self, state, action, next_state, reward, done, info, next_info):
        raise NotImplementedError

    def get_action_logits(self, observation):
        raise NotImplementedError
