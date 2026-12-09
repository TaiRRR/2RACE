def Navigation(comms_method: str = 'whole_obs'):
    obs_dist = 1
    if comms_method == 'whole_obs':
        msg_space = 3 * (2 * obs_dist + 1) * (2 * obs_dist + 1)
        discrete_msgs = False
    elif comms_method == 'discrete':
        msg_space = 2
        discrete_msgs = True
    else:
        raise ValueError(f'Unexpected comms method {comms_method}')
    env_config = {
        'env': {
            'n_predators': 3,
            'n_prey': 1,
            'prey_move': False,
            'stop_at_prey': True,
            'max_pos': 5,
            'obs_dist': obs_dist
        },
        'msg': {'enumerate_actions': discrete_msgs,
                'discrete_msgs': discrete_msgs,
                'message_space': msg_space}
    }
    return 'PredatorPreyEnv', env_config


def PredatorPreyOrthogonal(comms_method: str = 'discrete'):
    obs_dist = 1
    if comms_method == 'whole_obs':
        msg_space = 3 * (2 * obs_dist + 1) * (2 * obs_dist + 1)
        discrete_msgs = False
    elif comms_method == 'discrete':
        msg_space = 2
        discrete_msgs = True
    else:
        raise ValueError(f'Unexpected comms method {comms_method}')
    env_config = {
        'env': {
            'n_predators': 3,
            'n_prey': 6,
            'prey_move': True,
            'stop_at_prey': False,
            'catch_prey': True,
            'max_pos': 7,
            'obs_dist': obs_dist,
            'max_steps': 60
        },
        'msg': {'enumerate_actions': discrete_msgs,
                'discrete_msgs': discrete_msgs,
                'message_space': msg_space}
    }
    return 'PredatorPreyEnv', env_config


def PredatorPreyDiagonal(comms_method: str = 'discrete'):
    env_name, env_config = PredatorPreyOrthogonal(comms_method)
    env_config['env']['advanced'] = True
    env_config['env']['old_obs_method'] = False
    env_config['env']['prey_move'] = True
    return 'PredatorPreyEnv', env_config


def SmallTrafficJunction(comms_method: str = 'whole_obs'):
    obs_dist = 1
    n_max = 5
    grid_size = 7
    if comms_method == 'whole_obs':

        msg_space = 9 * (n_max + grid_size + 2)
        discrete_msgs = False
    elif comms_method == 'discrete':
        msg_space = 2
        discrete_msgs = True
    else:
        raise ValueError(f'Unexpected comms method {comms_method}')
    env_config = {
        'env': {'n_agents': n_max,
                'grid_size': grid_size,
                'obs_dist': obs_dist,
                'n_roads': 1,
                'one_way': True,
                'arrive_p': 0.3},
        'msg': {'enumerate_actions': discrete_msgs,
                'discrete_msgs': discrete_msgs,
                'message_space': msg_space}
    }
    return 'TrafficJunctionEnv', env_config


def LargeTrafficJunction(comms_method: str = 'whole_obs'):
    obs_dist = 1
    n_max = 20
    grid_size = 18
    if comms_method == 'whole_obs':

        msg_space = 9 * (n_max + grid_size + 8)
        discrete_msgs = False
    elif comms_method == 'discrete':
        msg_space = 2
        discrete_msgs = True
    else:
        raise ValueError(f'Unexpected comms method {comms_method}')
    env_config = {
        'env': {'n_agents': n_max,
                'grid_size': grid_size,
                'obs_dist': obs_dist,
                'n_roads': 2,
                'one_way': False,
                'arrive_p': 0.3,
                'max_steps': 60},
        'msg': {'enumerate_actions': discrete_msgs,
                'discrete_msgs': discrete_msgs,
                'message_space': msg_space}
    }
    return 'TrafficJunctionEnv', env_config
