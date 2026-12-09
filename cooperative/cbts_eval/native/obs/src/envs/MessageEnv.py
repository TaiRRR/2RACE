from collections import defaultdict

import numpy as np
import torch
from gymnasium.spaces import Discrete, MultiDiscrete, MultiBinary, Tuple, Box
from pettingzoo.utils.env import ActionDict, ParallelEnv


class MessageEnv(ParallelEnv):
    def __init__(self,
                 env: ParallelEnv,
                 message_space=1,
                 enumerate_actions=True,
                 msg_obs_enabled=True,
                 casting=False,
                 discrete_msgs=True):
        super(MessageEnv, self).__init__()
        self.env = env
        self.discrete_msgs = discrete_msgs
        self.possible_agents = self.env.possible_agents
        self.enumerate_actions = enumerate_actions
        self.msg_obs_enabled = msg_obs_enabled
        self.casting = casting
        self.message_space = message_space
        self.reward_shape = True
        if casting:
            self.num_casting_actions = pow(2, self.num_agents)
        else:
            self.num_casting_actions = 1
        agent = self.agents[0]

        self.num_actions = self.env.action_space(agent).n
        if self.enumerate_actions:
            if self.discrete_msgs:
                self.num_msg_actions = pow(2, self.message_space)
            else:
                raise ValueError('Enumerate actions requires discrete messages')
            action_space = Discrete(self.num_actions * self.num_msg_actions * self.num_casting_actions)
        else:
            if self.discrete_msgs:
                msg_action_spaces = MultiBinary(self.message_space)
            else:
                msg_action_spaces = Box(low=-1, high=1, shape=[self.message_space])
            action_space = Tuple((Discrete(self.num_actions), msg_action_spaces, Discrete(self.num_casting_actions)))
        self.action_spaces = {agent: action_space for agent in self.possible_agents}
        self.message = None
        self.network_graph = None


        msg_observation_space = self.num_agents * self.message_space
        env_obs = env.observation_spaces[agent]
        if type(env_obs) is Box:
            assert len(env_obs.shape) == 1
            env_observation_space = env_obs.shape[0]
            env_obs_low = min(env_obs.low)
            env_obs_high = max(env_obs.high)
        elif type(env_obs) is MultiDiscrete:
            env_observation_space = len(env_obs.nvec)
            env_obs_low = 0
            env_obs_high = 1
        else:
            raise NotImplementedError
        self.observation_spaces = {agent: Box(high=max(1., env_obs_high), low=min(0., env_obs_low), shape=[env_observation_space + msg_observation_space]) for agent in self.agents}

        self.cell_size = 125
        self.network_graph = None


        self.screen = None
        self.last_reward = None
        self.observation = None
        self.reset()

    @property
    def agents(self):
        return self.env.unwrapped.agents

    def get_optimal_episode_duration(self):
        return self.env.get_optimal_episode_duration()

    def get_optimal_action(self):
        return self.env.get_optimal_action()

    def step(self, actions: ActionDict):
        self.message = {}
        self.cast = {}
        env_actions = {}
        for agent, action in actions.items():


            if self.enumerate_actions:
                env_action = action % self.num_actions
                if self.casting:
                    msg_action = ((action - env_action) // self.num_actions) % self.num_msg_actions
                    cast_action = (((action - env_action) // self.num_actions) - msg_action) // self.num_msg_actions
                    msg_action = 2 * np.array([int(i) for i in bin(msg_action)[2:].zfill(self.message_space)]) - 1
                    assert len(msg_action) == self.message_space
                    cast_action = np.array([int(i) for i in bin(cast_action)[2:].zfill(self.num_agents)])
                    cast_action = np.flip(cast_action)
                else:
                    msg_action = (action - env_action) // self.num_actions
                    msg_action = 2 * np.array([int(i) for i in bin(msg_action)[2:].zfill(self.message_space)]) - 1
                    assert len(msg_action) == self.message_space
                    cast_action = torch.ones(len(self.agents))
            else:
                env_action = action[0]
                msg_action = action[1]
                if self.discrete_msgs:
                    msg_action = 2 * np.array([int(i) for i in bin(msg_action)[2:].zfill(self.message_space)]) - 1
                assert len(msg_action) == self.message_space
                if self.casting:
                    cast_action = action[2]
                    cast_action = np.array([int(i) for i in bin(cast_action)[2:].zfill(self.num_agents)])
                    cast_action = np.flip(cast_action)
                else:
                    cast_action = None
            env_actions[agent] = env_action
            self.message[agent] = msg_action
            self.cast[agent] = cast_action

        if self.casting:
            for idx, agent in enumerate(self.agents):

                self.network_graph[agent] = []
                for other_idx, (a, cast) in enumerate(self.cast.items()):
                    if cast[(idx - other_idx + self.num_agents) % self.num_agents] == 1:
                        self.network_graph[agent].append(a)

        obs, reward, terminated, truncated, info = self.env.step(env_actions)
        self.observation = self.add_msg_obs(obs)
        if type(reward) in [dict, defaultdict]:
            reward = np.mean(list(reward.values()))
        if type(terminated) is dict:
            terminated = all(terminated.values())
        if type(truncated) is dict:
            truncated = all(truncated.values())


        return self.observation,\
               reward,\
               terminated,\
               truncated,\
               info

    def get_info(self, get_general_info=True):
        return self.env.get_info(get_general_info)

    def add_msg_obs(self, obs):
        observations = {}
        for agent, observation in obs.items():
            own_idx = self.possible_agents.index(agent)
            if not self.casting:
                msg = [self.message.get(a, np.zeros(self.message_space)) for a in self.possible_agents[own_idx:]]\
                      + [self.message.get(a, np.zeros(self.message_space)) for a in self.possible_agents[:own_idx]]
            else:
                msg = [self.message.get(a, np.zeros(self.message_space)) if a in self.get_comm_graph()[agent] else np.zeros(
                    self.message_space) for a in self.possible_agents[own_idx:]]\
                      + [self.message.get(a, np.zeros(self.message_space)) if a in self.get_comm_graph()[
                    agent] else np.zeros(self.message_space) for a in self.possible_agents[:own_idx]]
            if len(msg) > 0 and self.msg_obs_enabled:
                msg = np.stack(msg)
            else:
                msg = np.zeros([self.num_agents, self.message_space], dtype=np.float32)
            observations[agent] = np.concatenate((observation, np.concatenate(msg)))
        return observations

    def reset(
            self,
            seed: int = None, options=None
    ):

        obs, info = self.env.reset(seed)
        self.message = {agent: torch.zeros(self.message_space) for agent in self.agents}
        self.network_graph = {agent: self.agents for agent in self.agents}
        self.observation = self.add_msg_obs(obs)
        return self.observation, info

    def get_comm_graph(self) -> dict:
        return self.network_graph

    def render(self, mode='human'):
        return self.env.render(mode=mode, network_graph=self.get_comm_graph())

    def __str__(self):

        s = f"{self.__class__.__name__}, n_agents = {self.num_agents}, max_pos = {self.max_pos}, msg_space = {self.message_space}"
        if self.oracle:
            s += ', oracle'
        return s

    def action_space(self, agent):
        return self.action_spaces[agent]
