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


class PredatorPreyEnv(ParallelEnv):

    def __init__(self,
                 n_predators=2,
                 n_prey=1,
                 max_pos: int = 5,
                 max_steps: int = 20,
                 obs_dist: int = 2,
                 catching_distance=1,
                 dimension=2,
                 oracle=False,
                 stop_at_prey=True,
                 catch_prey=False,
                 prey_move=False,
                 advanced=False,
                 old_obs_method=True,
                 reward_shaping=False):
        super(PredatorPreyEnv, self).__init__()
        self.old_obs_method = old_obs_method
        self.reward_shaping = reward_shaping
        self.advanced = advanced
        self.dimension = dimension
        self.oracle = oracle
        self.n_predators = n_predators
        self.n_prey = n_prey
        self.agents = [f'predator_{i}' for i in range(n_predators)]
        self.uncaught_prey = [f'prey_{i}' for i in range(n_prey)]
        self.possible_agents = self.agents
        if advanced:
            self.state = AdvancedState(dimensions=dimension, size=max_pos, n_predators=n_predators, n_prey=n_prey, n_landmarks=0)
            self.n_move_actions = len(self.state.movements)
        else:
            self.state = State(dimensions=dimension, size=max_pos, n_agents=n_predators + n_prey, n_landmarks=0)
            self.n_move_actions = 2*dimension + 1
        self.agent_idx_map = {self.agents[i]: i for i in range(n_predators)}
        for i in range(n_prey):
            self.agent_idx_map[self.uncaught_prey[i]] = i + n_predators
        self.reward_shape = True

        self.catch_prey = catch_prey
        self.num_actions = self.n_move_actions
        if self.catch_prey:
            self.num_actions += 1
        self.action_spaces = {agent: Discrete(self.num_actions) for agent in self.agents}
        self.step_num = 0
        self.max_steps = max_steps
        self.done = False
        self.obs_dist = obs_dist
        self.catching_distance = catching_distance
        if oracle:
            env_observation_space = self.dimension * (n_predators + n_prey) + 1
            self.observation_spaces = {agent: Box(low=-1, high=1, shape=[env_observation_space]) for agent in
                                       self.agents}
        else:
            if old_obs_method:
                env_observation_space = 3 * (2 * self.obs_dist + 1) * (2 * self.obs_dist + 1)
            else:
                env_observation_space = (1+self.dimension) * (n_predators + n_prey)
            self.observation_spaces = {agent: Box(low=-1, high=1, shape=[env_observation_space]) for agent in
                                       self.agents}
        self.state_space = n_predators + n_prey

        self.cell_size = 80
        self.agent_cell_size = self.cell_size // self.n_predators

        self.screen = None
        self.last_reward = None
        self.fail_catch = 0
        self.stop_at_prey = stop_at_prey
        self.prey_move = prey_move
        self.total_fail_catch = 0

        self.predator_colour = (192, 64, 64)
        self.prey_colour = (64, 192, 192)
        self.caught_colour = (32, 64, 64)

        self.renderOn = False
        self.pixel_scale = 100

        self.reset()

    def step(self, actions: ActionDict):
        self.prev_pos = self.state.agent_positions.copy()
        self.step_num += 1
        env_actions = np.full(self.n_predators + self.n_prey, self.n_move_actions-1)

        catching_agents = []
        for agent, action in actions.items():
            assert self.action_space(agent).contains(action)
            a_i = self.agent_idx_map[agent]
            if not self.stop_at_prey or dist(self.state.agent_positions[a_i], self.state.agent_positions[-1]) >= self.catching_distance:
                if action == self.n_move_actions:
                    catching_agents.append(self.agent_idx_map[agent])
                else:
                    env_actions[a_i] = action

        if self.prey_move:
            for a_i in range(self.n_predators, self.n_predators + self.n_prey):
                if f'prey_{a_i-self.n_predators}' in self.uncaught_prey:
                    env_actions[a_i] = random.randint(0, self.n_move_actions-1)
        if self.catch_prey:
            caught_prey = []
            reward = 0
            success_catch = []
            if len(catching_agents) > 1:
                for prey in self.uncaught_prey:
                    close_to_prey = [dist(self.state.agent_positions[pred], self.state.agent_positions[
                        self.agent_idx_map[prey]]) <= self.catching_distance for pred in catching_agents]
                    if sum(close_to_prey) >= 2:
                        caught_prey.append(prey)
                        reward += 10
                        for pred in catching_agents:
                            if pred not in success_catch and\
                                    dist(self.state.agent_positions[pred],
                                         self.state.agent_positions[self.agent_idx_map[prey]])\
                                    <= self.catching_distance:
                                success_catch.append(pred)
            fail_catch = len(catching_agents) - len(success_catch)
            self.total_fail_catch += fail_catch
            reward -= 0.5 * fail_catch
            for prey in caught_prey:
                self.uncaught_prey.remove(prey)
            terminated = len(self.uncaught_prey) == 0

            self.state.update(env_actions)
        else:

            self.state.update(env_actions)

            self.dist_to_goal = [dist(pred_pos, self.state.agent_positions[-1]) for pred_pos in
                                 self.state.agent_positions[:self.n_predators]]

            self.at_goal = sum([int(i == 0) for i in self.dist_to_goal])

            terminated = False
            reward = (-0.05 * (self.n_predators - self.at_goal) + 0.05 * self.at_goal * self.at_goal) / self.n_predators


        truncated = self.step_num == self.max_steps
        self.done = terminated or truncated
        return {a: self.get_observation(a) for a in self.agents},\
               reward,\
               terminated,\
               truncated, self.get_info(False)

    def get_info(self, get_general_info=True):
        if get_general_info:
            info = {'goal_positions': list(self.state.agent_positions[self.n_predators:]),
                    'agent_positions': list(self.state.agent_positions[:self.n_predators]),
                    'state': np.concatenate([self.get_observation(a, oracle=True) for a in self.agents]),
                    'step': self.step_num}
        else:
            info = {'step': self.step_num}
        if self.catch_prey:
            info['n_uncaught_prey'] = len(self.uncaught_prey)
            info['failed_catches'] = self.total_fail_catch
        else:
            info['agents_at_goal'] = self.at_goal
            info['distance_to_goal'] = np.mean(self.dist_to_goal)
        return info

    def get_observation(self, agent, oracle=False):
        own_idx = self.agents.index(agent)
        own_pos = self.state.agent_positions[own_idx]
        if self.oracle or oracle:

            obs = np.concatenate([self.state.agent_positions[a] - own_pos for a in
                                  range(self.n_predators, self.n_predators + self.n_prey)] +\
                                 [self.state.agent_positions[a] - own_pos for a in range(own_idx, self.n_predators)]\
                                 + [self.state.agent_positions[a] - own_pos for a in range(own_idx)] + [np.array([0])],
                                 dtype=np.float32)
            obs = np.divide(obs, (self.state.size - 1), dtype=np.float32)
        elif self.old_obs_method:


            obs = np.full((2 * self.obs_dist + 1, 2 * self.obs_dist + 1, 3), -1., dtype=np.float32)
            for a_i in range(self.n_predators, self.n_prey + self.n_predators):
                if f'prey_{a_i-self.n_predators}' in self.uncaught_prey and\
                        all(abs(self.state.agent_positions[a_i] - own_pos) <= self.obs_dist):
                    s = self.state.agent_positions[a_i] - own_pos + self.obs_dist
                    obs[s[0], s[1], 1] = 1
            for a_i in range(self.n_predators):
                if all(abs(self.state.agent_positions[a_i] - own_pos) <= self.obs_dist):
                    s = self.state.agent_positions[a_i] - own_pos + self.obs_dist
                    obs[s[0], s[1], 2] = 1
            for idx in range(-self.obs_dist, self.obs_dist + 1):
                if idx + own_pos[0] < 0 or idx + own_pos[0] >= self.state.size:
                    obs[idx + self.obs_dist, :, 0] = 1
                if idx + own_pos[1] < 0 or idx + own_pos[1] >= self.state.size:
                    obs[:, idx + self.obs_dist, 0] = 1

            obs = obs.flatten()
        else:
            obs = np.zeros((1+self.dimension)*(self.n_predators+self.n_prey))

            obs[1:1+self.dimension] = own_pos / self.state.size
            idx = 1
            for a_i in range(self.n_predators, self.n_prey + self.n_predators):
                if f'prey_{a_i-self.n_predators}' in self.uncaught_prey and\
                        dist(self.state.agent_positions[a_i], own_pos) < self.obs_dist:
                    obs[(1 + self.dimension) * idx] = 1
                    obs[1 + (1 + self.dimension) * idx:(1 + self.dimension) * (idx + 1)] = (self.state.agent_positions[
                                                                                                a_i] - own_pos) / self.obs_dist
                idx += 1
            for a_i in range(own_idx+1,self.n_predators):
                if dist(self.state.agent_positions[a_i], own_pos) < self.obs_dist:
                    obs[(1+self.dimension)*idx] = 1
                    obs[1+(1+self.dimension)*idx:(1+self.dimension)*(idx+1)] = (self.state.agent_positions[a_i] - own_pos) / self.obs_dist
                idx += 1
            for a_i in range(self.n_predators,own_idx):
                if dist(self.state.agent_positions[a_i], own_pos) < self.obs_dist:
                    obs[(1 + self.dimension) * idx] = 1
                    obs[1 + (1 + self.dimension) * idx:(1 + self.dimension) * (idx + 1)] = (self.state.agent_positions[
                                                                                                a_i] - own_pos) / self.obs_dist
                idx += 1


        return obs

    def reset(
            self,
            seed: int = None,
    ):

        self.uncaught_prey = [f'prey_{i}' for i in range(self.n_prey)]
        self.total_fail_catch = 0
        self.done = True
        self.step_num = 0
        while self.done:

            self.state.reset()
            self.dist_to_goal = [dist(pred_pos, self.state.agent_positions[-1]) for pred_pos in
                                 self.state.agent_positions[:self.n_predators]]
            self.at_goal = sum([i == 0 for i in self.dist_to_goal])
            self.done = self.at_goal == self.n_predators
        self.prev_pos = self.state.agent_positions[:]
        return {a: self.get_observation(a) for a in self.agents},\
               self.get_info(False)


    def draw_background(self):

        color = (255, 255, 255)
        rect = pygame.Rect(0, 0, (self.state.size+1) * self.pixel_scale, (self.state.size+1) * self.pixel_scale)
        pygame.draw.rect(self.screen, color, rect)

    def draw_predators(self, start_pos, animation_prop=1):
        for predator in range(self.n_predators):
            x1, y1 = self.state.agent_positions[predator]
            x0, y0 = start_pos[predator]
            x = animation_prop*x1 + (1-animation_prop)*x0
            y = animation_prop*y1 + (1-animation_prop)*y0
            center = (int(self.pixel_scale * (x+0.5 + math.sin(math.pi*2*predator/self.n_predators)/2)),
                      int(self.pixel_scale * (y+0.5 + math.cos(math.pi*2*predator/self.n_predators)/2)))
            color = self.predator_colour
            pygame.draw.circle(self.screen, color, center, self.pixel_scale*0.25)

    def draw_evaders(self, start_pos, animation_prop=1):
        for prey in range(self.n_predators, self.n_predators+self.n_prey):
            x1, y1 = self.state.agent_positions[prey]
            x0, y0 = start_pos[prey]
            x = round(animation_prop*x1 + (1-animation_prop)*x0, 3)
            y = round(animation_prop*y1 + (1-animation_prop)*y0, 3)
            center = (int(self.pixel_scale * (x+0.5+ math.sin(math.pi*2*(prey-self.n_predators)/self.n_prey)/2)),
                      int(self.pixel_scale * (y+0.5+ math.cos(math.pi*2*(prey-self.n_predators)/self.n_prey)/2)))

            if f'prey_{prey-self.n_predators}' in self.uncaught_prey or (y!=y1 or x!=x1):
                color = self.prey_colour
            else:
                color = self.caught_colour

            pygame.draw.circle(self.screen, color, center, self.pixel_scale * 0.1)

    def render(self, mode="human", network_graph=None):
        trans_frames = 20
        if not self.renderOn:
            if mode == "human":
                pygame.display.init()
                self.screen = pygame.display.set_mode(
                    ((self.state.size+1) * self.pixel_scale, (self.state.size+1) * self.pixel_scale))
            else:
                self.screen = pygame.Surface(((self.state.size+1) * self.pixel_scale, (self.state.size+1) * self.pixel_scale))
            self.renderOn = True
        frames = []
        for i in range(trans_frames):
            self.draw_background()
            self.draw_predators(self.prev_pos, (i+1)/trans_frames)
            self.draw_evaders(self.prev_pos, (i+1)/trans_frames)
            observation = pygame.surfarray.pixels3d(self.screen)
            new_observation = np.copy(observation)
            del observation
            if mode == "human":
                pygame.display.flip()
                time.sleep(0.01)
            frames.append(np.transpose(new_observation, axes=(1, 0, 2)) if mode == "rgb_array" else None)
        return frames


    @staticmethod
    def draw_arrow(screen, start, end, colour=(0, 0, 0), offset=0):
        ARROW_SIZE = 6
        pygame.draw.line(screen, colour, start, end, 2)
        dx = end[0] - start[0]
        dy = start[1] - end[1]
        rotation = math.degrees(math.atan2(dy, dx)) + 90

        x1 = end[0] - math.sin(math.radians(rotation)) * offset
        y1 = end[1] - math.cos(math.radians(rotation)) * offset
        pygame.draw.polygon(
            screen,
            colour,
            (
                (
                    x1 + ARROW_SIZE * math.sin(math.radians(rotation)),
                    y1 + ARROW_SIZE * math.cos(math.radians(rotation))
                ),
                (
                    x1 + ARROW_SIZE * math.sin(math.radians(rotation - 120)),
                    y1 + ARROW_SIZE * math.cos(math.radians(rotation - 120))
                ),
                (
                    x1 + ARROW_SIZE * math.sin(math.radians(rotation + 120)),
                    y1 + ARROW_SIZE * math.cos(math.radians(rotation + 120))
                )
            )
        )

    @staticmethod
    def draw_text(surface, text, x, y, font_face='freesansbold.ttf', colour=(0, 0, 0)):
        size = 12
        font = pygame.font.Font(font_face, size)
        text = font.render(text, 1, colour)
        surface.blit(text, (x, y))

    def __str__(self):

        s = f"{self.__class__.__name__}, n_agents = {self.num_agents}, max_pos = {self.max_pos}, msg_space = {self.message_space}"
        if self.oracle:
            s += ', oracle'
        return s

    def action_space(self, agent):
        return self.action_spaces[agent]

if __name__ == '__main__':
    env = PredatorPreyEnv()
    env.render()
    sleep(1)
    for i in range(10):
        actions = {a: env.action_space.sample() for a in env.agents}
        env.step(actions)
        env.render()
        sleep(1)
