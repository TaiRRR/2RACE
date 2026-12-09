import math
import random
import time
from copy import deepcopy
from math import dist
from time import sleep

import numpy as np
import pygame
import torch
from gymnasium.spaces import Discrete, MultiDiscrete, MultiBinary, Tuple, Box
from pettingzoo.utils.env import ObsDict, ActionDict, ParallelEnv

from envs.NavigationState import State, AdvancedState


class TrafficJunctionEnv(ParallelEnv):

    def __init__(self,
                 n_agents: int = 5,
                 grid_size: int = 7,
                 max_steps: int = 20,
                 obs_dist: int = 1,
                 n_roads=1,
                 one_way=True,
                 arrive_p=0.05,
                 oracle=False):
        super(TrafficJunctionEnv, self).__init__()
        self.n_agents = n_agents
        self.agents = [f'agent_{i}' for i in range(n_agents)]
        self.possible_agents = self.agents


        self.arrive_p = arrive_p
        self.grid_size = grid_size
        self.n_roads = n_roads
        self.one_way = one_way
        self.active_agents = None
        self.agent_route = None
        self.agent_progress = None
        self.agent_duration = None


        road_start = [int((n+1)*grid_size/(n_roads+1)) for n in range(n_roads)]
        self.roads = [(road_start[n], 0) for n in range(n_roads)] +\
                     [(road_start[n], 1) for n in range(n_roads)]

        self.routes = [self.make_route(r_idx, 0) for r_idx in range(n_roads*2)]
        if not one_way:
            self.routes += [self.make_route(r_idx, 1) for r_idx in range(n_roads)]

        self.agent_idx_map = {self.agents[i]: i for i in range(n_agents)}

        self.num_actions = 2
        self.action_spaces = {agent: Discrete(self.num_actions) for agent in self.agents}

        self.step_num = 0
        self.max_steps = max_steps
        self.done = False

        self.obs_dist = obs_dist
        self.oracle = oracle
        if oracle:
            env_observation_space = 2 * n_agents
            self.observation_spaces = {agent: Box(low=-1, high=1, shape=[env_observation_space]) for agent in
                                       self.agents}
        else:
            env_observation_space = (2*obs_dist + 1)*(2*obs_dist + 1)*(n_agents+len(self.routes)+grid_size)
            self.observation_spaces = {agent: Box(low=-1, high=1, shape=[env_observation_space]) for agent in
                                       self.agents}
        self.collisions = 0
        self.complete_routes = 0


        self.cell_size = 80

        self.screen = None

        self.background_colour = (32, 32, 32)
        self.road_colour = (128, 128, 128)
        self.agent_colour = (32, 32, 128)

        self.renderOn = False
        self.pixel_scale = 600/grid_size

        self.reset()

    def make_route(self, road_idx, direction):


        road_start, axis = self.roads[road_idx]
        if direction == 0:
            start = np.zeros(2)
            start[(axis+1)%2] = road_start
            increment = np.zeros(2)
            increment[axis] = 1
            route = [start]
            while route[-1][axis] < self.grid_size - 1:
                route.append(route[-1] + increment)
        else:
            start = np.full(2, self.grid_size-1)
            start[(axis + 1) % 2] = road_start + 1
            increment = np.zeros(2)
            increment[axis] = -1
            route = [start]
            while route[-1][axis] > 0:
                route.append(route[-1] + increment)

        return route

    def get_route(self):
        return self.routes[np.random.choice(range(len(self.routes)))]

    def step(self, actions: ActionDict):
        self.step_num += 1

        for agent, action in actions.items():
            assert self.action_space(agent).contains(action)
            if not self.active_agents[agent]:
                continue

            self.agent_duration[agent] += 1
            if agent in self.active_agents and action == 1:
                self.agent_progress[agent] += 1
                if self.agent_progress[agent] == len(self.agent_route[agent]):
                    self.complete_routes += 1
                    self.active_agents[agent] = False


        reward = 0
        for a_i, agent in enumerate(self.agents):
            if self.active_agents[agent]:
                reward += -0.01 * self.agent_duration[agent]

                for other_agent in self.agents[a_i+1:]:
                    if self.active_agents[other_agent] and all(self.agent_route[agent][self.agent_progress[agent]] == self.agent_route[other_agent][self.agent_progress[other_agent]]):
                        reward += -10
                        self.collisions += 1


        if np.random.random() < self.arrive_p:
            inactivate_agents = [agent for agent, active in self.active_agents.items() if not active]
            if len(inactivate_agents) > 0:
                new_agent = np.random.choice(inactivate_agents)
                self.active_agents[new_agent] = True
                self.agent_progress[new_agent] = 0
                self.agent_duration[new_agent] = 0
                self.agent_route[new_agent] = self.get_route()

        truncated = self.step_num == self.max_steps
        self.done = truncated
        return {a: self.get_observation(a) for a in self.agents},\
               reward,\
               False,\
               truncated, self.get_info(False)

    def get_info(self, get_general_info=True):
        assert not get_general_info
        info = {'step': self.step_num,
                'collisions': self.collisions,
                'complete_routes': self.complete_routes}
        return info

    def get_observation(self, agent, oracle=False):
        if self.oracle or oracle:
            raise NotImplementedError
        elif self.active_agents[agent]:

            own_position = self.agent_route[agent][self.agent_progress[agent]]
            obs_a = np.full((2 * self.obs_dist + 1, 2 * self.obs_dist + 1, self.n_agents), 0., dtype=np.float32)
            obs_r = np.full((2 * self.obs_dist + 1, 2 * self.obs_dist + 1, len(self.routes)), 0., dtype=np.float32)
            obs_p = np.full((2 * self.obs_dist + 1, 2 * self.obs_dist + 1, self.grid_size), 0., dtype=np.float32)
            for a_i, other_agent in enumerate(self.agents):
                if self.active_agents[other_agent]:
                    other_agent_position = self.agent_route[other_agent][self.agent_progress[other_agent]]
                    x = int(own_position[0] - other_agent_position[0])
                    y = int(own_position[1] - other_agent_position[1])
                    if max(abs(x), abs(y)) <= self.obs_dist:
                        x += self.obs_dist
                        y += self.obs_dist
                        obs_a[x, y, a_i] = 1.
                        r = [r_i for r_i, route in enumerate(self.routes) if all(route[0]==self.agent_route[other_agent][0])][0]
                        obs_r[x, y, r] = 1.
                        obs_p[x, y, self.agent_progress[other_agent]] = 1.
            obs = np.concatenate((obs_a.flatten(), obs_r.flatten(), obs_p.flatten()))
        else:
            obs = np.full((2 * self.obs_dist + 1, 2 * self.obs_dist + 1, self.n_agents+len(self.routes)+self.grid_size), 0., dtype=np.float32).flatten()
        return obs

    def reset(
            self,
            seed: int = None,
            options: dict = None,
    ):

        self.collisions = 0
        self.complete_routes = 0
        self.done = False
        self.step_num = 0
        first_agent = np.random.choice(self.agents)
        self.active_agents = {agent: agent == first_agent for agent in self.agents}
        self.agent_route = {agent: self.get_route() for agent in self.agents}
        self.agent_progress = {agent: 0 for agent in self.agents}
        self.agent_duration = {agent: 0 for agent in self.agents}

        return {a: self.get_observation(a) for a in self.agents}, self.get_info(False)

    def render(self, mode="human", network_graph=None):

        if not self.renderOn:
            if mode == "human":
                pygame.display.init()
                self.screen = pygame.display.set_mode(
                    (self.grid_size * self.pixel_scale, self.grid_size * self.pixel_scale))
            else:
                self.screen = pygame.Surface((self.grid_size * self.pixel_scale, self.grid_size * self.pixel_scale))
            self.renderOn = True
        self.draw_background()
        for road in self.roads:
            self.draw_road(road)
        for agent in self.agents:
            self.draw_agents(agent)
        observation = pygame.surfarray.pixels3d(self.screen)
        if mode == "human":
            pygame.display.flip()
            time.sleep(0.01)

        if mode == "rgb_array":
            return np.transpose(observation, axes=(1, 0, 2))

    def draw_background(self):

        rect = pygame.Rect(0, 0, self.grid_size * self.pixel_scale, self.grid_size * self.pixel_scale)
        pygame.draw.rect(self.screen, self.background_colour, rect)

    def draw_road(self, road):
        start, axis = road
        if axis == 0:
            x = start
            dx = 1
            y = 0
            dy = self.grid_size
        else:
            x = 0
            dx = self.grid_size
            y = start
            dy = 1
        rect = pygame.Rect(x * self.pixel_scale, y * self.pixel_scale, dx * self.pixel_scale, dy * self.pixel_scale)
        pygame.draw.rect(self.screen, self.road_colour, rect)
        if not self.one_way:
            if x == 0:
                rect = pygame.Rect(x * self.pixel_scale, (y+1) * self.pixel_scale+1, dx * self.pixel_scale, dy * self.pixel_scale-1)
            else:
                rect = pygame.Rect((x+1) * self.pixel_scale+1, y * self.pixel_scale, dx * self.pixel_scale-1, dy * self.pixel_scale)
            pygame.draw.rect(self.screen, self.road_colour, rect)

    def draw_agents(self, agent):
        if self.active_agents[agent]:
            y, x = self.agent_route[agent][self.agent_progress[agent]]
            rect = pygame.Rect((x+0.25) * self.pixel_scale, (y+0.25) * self.pixel_scale, 0.5 * self.pixel_scale, 0.5 * self.pixel_scale)
            pygame.draw.rect(self.screen, self.agent_colour, rect)

    def action_space(self, agent):
        return self.action_spaces[agent]

if __name__ == '__main__':
    config = 'tj2'
    if config == 'tj1':
        obs_dist = 1
        n_max = 5
        grid_size = 7
        env_config = {'n_agents': n_max,
                    'grid_size': grid_size,
                    'obs_dist': obs_dist,
                    'n_roads': 1,
                    'one_way': True,
                    'arrive_p': 0.3}
    else:
        obs_dist = 1
        n_max = 20
        grid_size = 18
        env_config = {'n_agents': n_max,
                    'grid_size': grid_size,
                    'obs_dist': obs_dist,
                    'n_roads': 2,
                    'one_way': False,
                    'arrive_p': 0.3,
                      'max_steps': 60}
    env = TrafficJunctionEnv(**env_config)


    for j in range(3):
        print(j, -1, [env.agent_progress[a] if env.active_agents[a] else 'N' for a in env.agents], env.collisions,
              env.complete_routes, sum(env.active_agents.values()))
        for i in range(env.max_steps):
            actions = {a: env.action_space(a).sample() for a in env.agents}
            env.step(actions)
            print(j, i, [env.agent_progress[a] if env.active_agents[a] else 'N' for a in env.agents], env.collisions, env.complete_routes, sum(env.active_agents.values()))


        env.reset()
