import math
import random

import numpy as np


class State:
    def __init__(self, dimensions: int = 2, size: int = 10, n_agents: int = 2, n_landmarks: int = 2):
        self.dimensions = dimensions
        self.size = size
        self.n_agents = n_agents
        self.n_landmarks = n_landmarks
        self.landmark_positions = None
        self.agent_positions = None
        self.bounded = True
        self.reset()

    def reset(self):
        self.landmark_positions = np.array([[random.randrange(0, self.size) for d in range(self.dimensions)] for l in range(self.n_landmarks)])
        self.agent_positions = np.array([[random.randrange(0, self.size) for d in range(self.dimensions)] for l in range(self.n_agents)])

    def update(self, actions: np.ndarray):
        assert len(actions) == self.n_agents
        for agent in range(self.n_agents):
            dim = int(actions[agent] // 2)
            if dim < self.dimensions:
                dir = int(2*(actions[agent] % 2)-1)
                self.agent_positions[agent][dim] += dir
        if self.bounded:
            self.agent_positions[self.agent_positions <= 0] = 0.
            self.agent_positions[self.agent_positions >= self.size] = self.size


class AdvancedState(State):
    def __init__(self, dimensions: int = 2, size: int = 10, n_predators: int = 2, n_prey: int = 0, n_landmarks: int = 2):
        super().__init__(dimensions, size, n_predators+n_prey, n_landmarks)
        self.n_predators = n_predators
        self.n_prey = n_prey
        if self.dimensions == 1:
            self.movements = [-1, 1, 0]
        elif self.dimensions == 2:
            sqrt_2 = 1/math.sqrt(2)
            self.movements = [[-1, 0],
                              [-sqrt_2, sqrt_2],
                              [0, 1],
                              [sqrt_2, sqrt_2],
                              [1, 0],
                              [sqrt_2, -sqrt_2],
                              [0, -1],
                              [-sqrt_2, -sqrt_2],
                              [0, 0]]
        elif self.dimensions == 3:
            sqrt_2 = 1/math.sqrt(2)
            sqrt_3 = 1/math.sqrt(3)
            self.movements = [

                [1, 0, 0],
                [-1, 0, 0],
                [0, 1, 0],
                [0, -1, 0],
                [0, 0, 1],
                [0, 0, -1],

                [0, sqrt_2, sqrt_2],
                [0, sqrt_2, -sqrt_2],
                [0, -sqrt_2, sqrt_2],
                [0, -sqrt_2, -sqrt_2],

                [sqrt_2, 0, sqrt_2],
                [sqrt_2, 0, -sqrt_2],
                [-sqrt_2, 0, sqrt_2],
                [-sqrt_2, 0, -sqrt_2],

                [sqrt_2, sqrt_2, 0],
                [-sqrt_2, sqrt_2, 0],
                [sqrt_2, -sqrt_2, 0],
                [-sqrt_2, -sqrt_2, 0],


                [sqrt_3, sqrt_3, sqrt_3],
                [sqrt_3, sqrt_3, -sqrt_3],
                [sqrt_3, -sqrt_3, sqrt_3],
                [sqrt_3, -sqrt_3, -sqrt_3],
                [-sqrt_3, sqrt_3, sqrt_3],
                [-sqrt_3, sqrt_3, -sqrt_3],
                [-sqrt_3, -sqrt_3, sqrt_3],
                [-sqrt_3, -sqrt_3, -sqrt_3],

                [0,0,0]
                              ]
        else:
            raise ValueError(f'unsupported number of dimensions: {self.dimensions}')


    def reset(self):
        self.landmark_positions = np.array([[float(random.randrange(0, self.size)) for d in range(self.dimensions)] for l in range(self.n_landmarks)])
        self.agent_positions = np.array([[float(random.randrange(0, self.size)) for d in range(self.dimensions)] for l in range(self.n_agents)])


    def update(self, actions: np.ndarray):
        assert len(actions) == self.n_agents
        for agent in range(self.n_agents):
            action = self.movements[actions[agent]]


            self.agent_positions[agent] += action
        if self.bounded:
            self.agent_positions[self.agent_positions <= 0] = 0.
            self.agent_positions[self.agent_positions >= self.size] = self.size
