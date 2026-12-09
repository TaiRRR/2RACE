LOADS = {'edge': (0.10, 0.17, 0.25), 'leo': (0.25, 0.5, 0.75)}
PROFILES = ('compact_train', 'compact_val', 'compact_calib', 'compact_eval', 'compact_technical', 'pilot')

def resolve(environment, profile, load, victim_seed=0):
    environment = environment.lower()
    if environment == 'leo' and type(victim_seed) is int and victim_seed in (0, 1, 2, 3, 4):
        from supplement.leo_profiles import resolve as supplemental_resolve
        return supplemental_resolve(profile, load, victim_seed)
    if environment not in LOADS or profile not in PROFILES:
        raise ValueError('Unknown explicit environment/profile')
    if load not in LOADS[environment] or victim_seed not in range(5):
        raise ValueError('Frozen load or victim seed mismatch')
    if profile=='pilot' and load!=LOADS[environment][1]:raise ValueError('Inherited pilot only supports its original middle load')
    edge = environment == 'edge'
    horizon = (120 if edge else 4) if profile == 'pilot' else (400 if edge else 8)
    d, period = (100, 1) if edge else (1, .1)
    result = dict(environment=environment, profile=profile, load=load, victim_seed=victim_seed,
        horizon=horizon, D=d, report_period=period, H=round(horizon/period), b=.5,
        epsilon=.1, pgd_steps=20, step_size=.01, measurement_start=0,
        measurement_end=horizon-d, background_until=horizon, full_physical_episode=True,
        victim_episode_limit=120 if edge else 30, paad_episode_limit=64,
        victim_updates_per_episode=None, routing_decision_limit=None,
        victim_max_updates_per_agent=None,
        load_schedule=list(LOADS[environment]), final_checkpoint_only=True,
        attacker_objective='COHORT_CLIPPED_COST_TRACE', attacker_gamma=1.0)
    result['B'] = int(result['b']*result['H'])
    if edge:
        result.update(workers=19, controllers=14, sources=12)
    else:
        result.update(satellites=140, ground_terminals=4, block_size_bits=64800 if profile=='pilot' else 518400,
            movementTime=2, ndeltas=1, batch_size=16, replay_capacity=50,
            replay_minimum=48, train_every_routing_steps=2,
            target_update_frequency=1000, alpha_dnn=.001, gamma=.99,
            stopLoss=False, batch_shuffle=False, train_batch_shuffle=False)
    return result
