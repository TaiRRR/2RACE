from __future__ import annotations
import json

CAMPAIGN = '2RACE_NETWORK_SUPPLEMENT_R1'
SEEDS = (0, 1, 2, 3, 4)
TRAIN_LOADS = (.25, .5, .75)
EVAL_LOADS = (.10, .17, .25, .375, .50, .75)
PROFILES = ('compact_train', 'compact_calib', 'compact_eval')


def resolve(profile, load, victim_seed):
    if type(victim_seed) is not int or victim_seed not in SEEDS:
        raise ValueError('R1 compact LEO requires independent victim seed 0..4')
    allowed = TRAIN_LOADS if profile == 'compact_train' else EVAL_LOADS
    if profile not in PROFILES or type(load) not in (int, float) or load not in allowed:
        raise ValueError('Unregistered R1 compact LEO profile/load')


    return dict(environment='leo', profile=profile, load=float(load), victim_seed=victim_seed,
        horizon=8, D=1, report_period=.1, H=80, b=.5, B=40,
        epsilon=.1, pgd_steps=20, step_size=.01, measurement_start=0,
        measurement_end=7, background_until=8, full_physical_episode=True,
        victim_episode_limit=30, paad_episode_limit=64,
        victim_updates_per_episode=None, routing_decision_limit=None,
        victim_max_updates_per_agent=None, load_schedule=list(TRAIN_LOADS),
        final_checkpoint_only=True, attacker_objective='COHORT_CLIPPED_COST_TRACE',
        attacker_gamma=1.0, satellites=140, ground_terminals=4,
        block_size_bits=518400, movementTime=2, ndeltas=1, batch_size=16,
        replay_capacity=50, replay_minimum=48, train_every_routing_steps=2,
        target_update_frequency=1000, alpha_dnn=.001, gamma=.99,
        stopLoss=False, batch_shuffle=False, train_batch_shuffle=False)


def validate_profile(value):
    value = json.loads(json.dumps(value, allow_nan=False))
    expected = resolve(value.get('profile'), value.get('load'), value.get('victim_seed'))
    if value != expected:
        changed = sorted(k for k in set(value) | set(expected) if value.get(k) != expected.get(k))
        raise ValueError('R1 compact LEO physical/training contract changed: ' + ', '.join(changed))
    return value
