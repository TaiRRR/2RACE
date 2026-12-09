LOADS = {'edge': (0.10, 0.17, 0.25), 'leo': (0.25, 0.5, 0.75)}
PROFILES = ('compact_train', 'compact_val', 'compact_calib', 'compact_eval', 'compact_technical', 'pilot',
            'full_train', 'full_val', 'full_calib', 'full_eval', 'full_technical')
FULL_REVISION = 'RTX3090_SERVER_ORIGINAL_FULLSCALE_R7'


def full_profile(profile):
    return str(profile).startswith('full_')


def victim_schedule(profile):
    if profile.get('victim_episode_limit') is None:
        return dict(rule='repeat_in_order_until_routing_budget', loads=list(LOADS['leo']))
    return [LOADS[profile['environment']][i % 3] for i in range(profile['victim_episode_limit'])]


def victim_endpoint(profile, completed_episodes, routing_decisions=0):
    if profile.get('victim_episode_limit') is None:
        return routing_decisions >= profile['victim_training_routing_decisions']
    return completed_episodes == profile['victim_episode_limit']

def resolve(environment, profile, load, victim_seed=0, b=None):
    environment = environment.lower()
    if environment not in LOADS or profile not in PROFILES:
        raise ValueError('Unknown explicit environment/profile')
    if load not in LOADS[environment] or victim_seed not in range(5):
        raise ValueError('Frozen load or victim seed mismatch')
    if profile=='pilot' and load!=LOADS[environment][1]:raise ValueError('Inherited pilot only supports its original middle load')
    edge = environment == 'edge'
    full = full_profile(profile)
    budget = .5 if b is None else b
    if budget not in ((0, .25, .5, .75) if full else (0, .5)):
        raise ValueError('Unregistered attack budget')
    if full and profile == 'full_eval' and budget in (.25, .75) and load != LOADS[environment][1]:
        raise ValueError('Original sensitivity budgets are registered only at middle load')
    horizon = ((1000 if edge else 20) if full else
               ((120 if edge else 4) if profile == 'pilot' else (400 if edge else 8)))
    d, period = (100, 1) if edge else (1, .1)
    result = dict(environment=environment, profile=profile, load=load, victim_seed=victim_seed,
        horizon=horizon, D=d, report_period=period, H=round(horizon/period), b=budget,
        epsilon=.1, pgd_steps=20, step_size=.01, measurement_start=0,
        measurement_end=horizon-d, background_until=horizon, full_physical_episode=True,
        victim_episode_limit=120 if edge else 30, paad_episode_limit=64,
        victim_updates_per_episode=None, routing_decision_limit=None,
        victim_max_updates_per_agent=None,
        load_schedule=list(LOADS[environment]), final_checkpoint_only=True,
        attacker_objective='COHORT_CLIPPED_COST_TRACE', attacker_gamma=1.0)
    result['B'] = int(result['b']*result['H'])
    if full:
        result.update(scale_revision=FULL_REVISION, victim_episode_limit=300 if edge else None,
            paad_episode_limit=300 if edge else 1500,
            victim_training_routing_decisions=None if edge else 300000,
            learning_attack_budget_report_cycles=300000,
            eval_realizations_per_victim=50,
            training_budget_endpoint='fixed_complete_episodes' if edge else 'routing_budget_then_finish_physical_episode')
    if edge:
        result.update(workers=19, controllers=14, sources=12)
    else:
        result.update(satellites=140, ground_terminals=4, block_size_bits=64800 if full or profile=='pilot' else 518400,
            movementTime=2, ndeltas=1, batch_size=16, replay_capacity=50,
            replay_minimum=48, train_every_routing_steps=2,
            target_update_frequency=1000, alpha_dnn=.001, gamma=.99,
            stopLoss=False, batch_shuffle=False, train_batch_shuffle=False)
    return result
