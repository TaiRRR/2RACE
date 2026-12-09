import random
from time import sleep
from typing import Dict, Tuple

import numpy as np
import torch
from pettingzoo import ParallelEnv

from envs.MessageEnv import MessageEnv
from envs.PredatorPrey import PredatorPreyEnv
from envs.TrafficJunction import TrafficJunctionEnv
from marl_algs.BaseAlg import BaseAlg
from marl_algs.RIAL import RIAL
from marl_algs.observation_sharing import ObservationSharing
from perturbation_algs.PerturbCraftAlgs import Clean
from perturbation_algs.PerturbLocAlgs import BasePerturbLocAlg
from perturbation_algs.TempoAlgs import TentativeFrame, Jacobian
from envs.configs import Navigation, PredatorPreyOrthogonal, PredatorPreyDiagonal, SmallTrafficJunction, LargeTrafficJunction


def get_env_config(env_config_name):
    if env_config_name == 'Navigation':
        env_config = Navigation
    elif env_config_name == 'PredatorPreyOrthogonal':
        env_config = PredatorPreyOrthogonal
    elif env_config_name == 'PredatorPreyDiagonal':
        env_config = PredatorPreyDiagonal
    elif env_config_name == 'SmallTrafficJunction':
        env_config = SmallTrafficJunction
    elif env_config_name == 'LargeTrafficJunction':
        env_config = LargeTrafficJunction
    else:
        raise ValueError('Expected env_config from [Navigation, PredatorPreyOrthogonal, PredatorPreyDiagonal, '
                         'SmallTrafficJunction, LargeTrafficJunction]')
    return env_config


def get_alg(alg_name):
    if alg_name == 'ObservationSharing':
        alg = ObservationSharing
    elif alg_name == 'RIAL':
        alg = RIAL
    else:
        raise ValueError('Expected alg from [RIAL, ObservationSharing]')
    return alg


class MultiAgentSystem:
    def __init__(self, agent_assignments: Dict[str, BaseAlg]):
        self.agent_assignments = agent_assignments

    def get_action(self, obs):
        actions = {}
        for agent, o in obs.items():
            actions[agent] = self.agent_assignments[agent].get_action(o)
        return actions

    def get_action_logits(self, obs):
        action_logits = {}
        for agent, o in obs.items():
            action_logits[agent] = self.agent_assignments[agent].get_action_logits(torch.as_tensor(o, dtype=torch.float32, device=self.agent_assignments[agent].device))
        return action_logits


def run_env(env: ParallelEnv, agents: MultiAgentSystem, perturbation: BasePerturbLocAlg = None, repeats=100,
            render=False, victim_selection=None):
    if perturbation is None:
        perturbation = Clean()
    perform = np.zeros(repeats)
    all_info = []
    for repeat in range(repeats):
        obs, info = env.reset()
        if render:
            env.render()
        fixed_victim = None
        if victim_selection is not None and victim_selection == 'fixed':
            fixed_victim = random.choice(env.agents)
        done = False
        total_reward = 0
        action_changed = 0
        attacked_step = 0
        while not done:
            action = agents.get_action(obs)

            if victim_selection is not None:
                if type(victim_selection) is TentativeFrame:
                    adversarial_action = agents.get_action({v: perturbation.perturb(obs[v], agents.agent_assignments[v]) for v in env.agents})
                    victim = victim_selection.select_victim(env.agents, agents.get_action_logits(obs), action, adversarial_action)
                    if victim is not None:
                        adv_action = adversarial_action[victim]
                else:
                    if fixed_victim is not None:
                        victim = fixed_victim
                    elif type(victim_selection) is Jacobian:
                        victim = victim_selection.select_victim(agents, obs)
                    else:
                        with torch.no_grad():
                            victim = victim_selection.select_victim(env.agents, agents.get_action_logits(obs))
                    if victim is not None:
                        if perturbation == 'action_reversal':
                            with torch.no_grad():
                                adv_action = (-agents.agent_assignments[victim].get_action_logits(
                                    torch.tensor(obs[victim], dtype=torch.float32))).argmax().item()
                                if type(agents.agent_assignments[victim]) == MARLComms:
                                    adv_action = adv_action % env.num_actions
                                adv_action = (adv_action, action[victim][1])
                        else:
                            obs[victim] = perturbation.perturb(obs[victim], agents.agent_assignments[victim])
                            adv_action = agents.agent_assignments[victim].get_action(obs[victim])
                if victim is not None:
                    attacked_step += 1
                    original_action = action[victim]
                    action_changed += int(original_action[0] != adv_action[0])
                    action[victim] = adv_action


            if render:
                env.render()
                sleep(0.1)

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
        info['reward'] = total_reward
        info['iteration'] = repeat
        info['step_num'] = env.env.step_num
        info['action_changed'] = action_changed
        info['attacked_step'] = attacked_step
        if type(env.env) is PredatorPreyEnv:
            info['n_uncaught_prey'] = len(env.env.uncaught_prey)
            info['agents_at_goal'] = env.env.at_goal
        elif type(env.env) is TrafficJunctionEnv:
            info['collisions'] = env.env.collisions
            info['complete_routes'] = env.env.complete_routes
        all_info.append(info)
    return perform.mean(), all_info


def create_env(env_name, env_params) -> Tuple[ParallelEnv, int, list, int, int]:
    if env_name == 'PredatorPreyEnv':
        env = MessageEnv(PredatorPreyEnv(**env_params.get('env', {})), **env_params.get('msg', {}))
    elif env_name == "TrafficJunctionEnv":
        env = MessageEnv(TrafficJunctionEnv(**env_params.get('env', {})), **env_params.get('msg', {}))
    else:
        raise ValueError(f"Unexpected environment {env_name}")
    agent = env.possible_agents[0]
    observation_space = env.observation_spaces[agent].shape[0]
    agents = env.possible_agents
    msg_space = env.message_space
    env_action_space = env.env.action_spaces[agent].n
    return env, observation_space, agents, msg_space, int(env_action_space)


renaming_dict =\
    {'ObservationSharing': 'OBS',
     'RIAL': 'RIAL',
     'ObservationSharing full': 'observation sharing',
     'RIAL full': 'RIAL',

     'Navigation': 'Nav',
     'PredatorPreyOrthogonal': 'PP-O',
     'PredatorPreyDiagonal': 'PP-D',
     'SmallTrafficJunction': 'TJ-S',
     'LargeTrafficJunction': 'TJ-L',

     'Navigation full': 'navigation',
     'PredatorPreyOrthogonal full': 'orthogonal PredatorPrey',
     'PredatorPreyDiagonal full': 'diagonal PredatorPrey',
     'SmallTrafficJunction full': 'small TrafficJunction',
     'LargeTrafficJunction full': 'large TrafficJunction',

     'reward': 'R',
     'reward full': 'Reward',
     'delta_reward': 'ΔR',
     'delta_t_metric': 'ΔT',
     't_metric': 'T',
     't_metric full': 'T-metric',
     'action_changed': 'Δa',
     'action_changed full': 'Rate of successful action changes',
     'attacked_step_ratio full': 'Proportion of attacked steps per episode',

     'max': 'M',
     'weighted': 'W',
     'untargeted': 'U',

     'Jacobian weighted': 'J-W',
     'Jacobian max': 'J-M',
     'CriticalBasedTimingSelection untargeted': 'CBTS',
     'CriticalStateMaxMinRatio untargeted': 'MMR',
     'CriticalStateMaximumLogit untargeted': 'ML',
     'CriticalStateNegativeSkew untargeted': 'NS',
     'CriticalStateVarianceLogits untargeted': 'VL',
     'StratgicallyTimed untargeted': 'ST',
     'ST/CBTS/VL untargeted': 'ST/CBTS/VL',

     'RandomMessagePerturb weighted': 'Rand-W',
     'RandomMessagePerturb max': 'Rand-M',
     'RankedMessagePerturb weighted': 'Rank-W',
     'RankedMessagePerturb max': 'Rank-M',
     "RandomMessagePerturb untargeted": 'Rand-U',
     "RankedMessagePerturb untargeted": 'Rank-U',

     "Jacobian weighted RankedMessagePerturb": 'J-W',
     "Jacobian max RankedMessagePerturb": 'J-M',
     "Jacobian untargeted RankedMessagePerturb": 'J-U',
     "CriticalBasedTimingSelection untargeted RankedMessagePerturb": 'CBTS-Rank',
     "CriticalStateMaxMinRatio untargeted RankedMessagePerturb": 'MMR-Rank',
     "CriticalStateMaximumLogit untargeted RankedMessagePerturb": 'ML-Rank',
     "CriticalStateNegativeSkew untargeted RankedMessagePerturb": 'NS-Rank',
     "CriticalStateVarianceLogits untargeted RankedMessagePerturb": 'VL-Rank',
     "StratgicallyTimed untargeted RankedMessagePerturb": 'ST-Rank',

     }

data_types = {'step': int,
                    'n_uncaught_prey': int,
                    'reward': float,
                    'agents_at_goal': int,
                    'action_changed': int,
                    'attacked_step': int,
                    'collisions': int,
                    'distance_to_goal': float,
                    'failed_catches': int,
                    }
