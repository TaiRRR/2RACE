from __future__ import annotations

import json
import math
from pathlib import Path

REVISION = "RTX3090_SERVER_TMC_OBS_RIAL_R04_R31_R2"
LOADS = (.25, .5, .75)
TRAINER_DEFAULTS = dict(batch_size=16, replay_capacity=50, replay_minimum=48,
                        train_every_routing_steps=2, target_update_frequency=1000,
                        victim_max_updates_per_agent=None, train_batch_shuffle=False)


def profile_revision(profile):
    return profile.get('scale_revision', REVISION)


def boundary_identity(profile):
    return 'LEO_ORIGINAL_FULL_ADAPTATION_BOUNDARY' if profile.get('scale_revision') else 'LEO_COMPACT_ADAPTATION_BOUNDARY'


def boundary_format(profile):
    return 'LEO_FULL_BOUNDARY_V1' if profile.get('scale_revision') else 'LEO_COMPACT_BOUNDARY_V1'


def validate_profile(value):
    p = json.loads(json.dumps(value, allow_nan=False))
    if str(p.get('profile', '')).startswith('full_'):
        from suites.tmc_compact.profiles import resolve
        expected = resolve('leo', p['profile'], p['load'], p['victim_seed'], b=p.get('b'))
        if p != expected:
            raise ValueError('Original full LEO profile differs from registered resolver')
        return p
    required = dict(environment="leo", horizon=8, D=1, report_period=.1, H=80,
                    block_size_bits=518400, movementTime=2, ndeltas=1,
                    measurement_start=0, measurement_end=7, background_until=8,
                    full_physical_episode=True, victim_episode_limit=30)
    for key, expected in required.items():
        if p.get(key) != expected:
            raise ValueError("Unsupported compact LEO field %s: %r" % (key, p.get(key)))
    if p.get("profile") not in ("compact_train", "compact_val", "compact_calib", "compact_eval", "compact_technical"):
        raise ValueError("An explicit compact profile is required")
    if p.get("load") not in LOADS or p.get("victim_seed") not in range(5):
        raise ValueError("Unregistered load or victim seed")
    if p.get("routing_decision_limit") is not None or p.get("victim_updates_per_episode") is not None:
        raise ValueError("Full episodes cannot inherit local routing/update caps")
    if (p.get("epsilon"), p.get("pgd_steps"), p.get("step_size")) != (.1, 20, .01):
        raise ValueError("Frozen report attack geometry differs")
    if p.get("b") not in (0, .5):
        raise ValueError("Only planned budget or explicit zero-budget control")
    for key, default in TRAINER_DEFAULTS.items():
        if key in p and p[key] != default:
            raise ValueError("Native training cadence changed: " + key)
        p[key] = default
    return p


def release_config(profile):
    return dict(revision=profile_revision(profile), mode="compact", physical_revision="PHYSICAL_FLIGHT_V2",
                decode_version="EXACT_REPORT_DECODE_V3", device="cpu", threads=1,
                fraction=profile["load"], objective=dict(name="COHORT_CLIPPED_COST_TRACE_V1", gamma=1,
                cohort_rule="[0,horizon-D] inclusive", normalization="completed actual cohort N*D"))


def update_allowed(training, decisions, updates, routing_limit, update_limit):
    return bool(training and (routing_limit is None or decisions < routing_limit)
                and (update_limit is None or updates < update_limit))


def load_boundary(path, *, seed, next_episode, profile=None, random_seed=None):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if (value.get("environment") != "leo" or value.get("victim_seed") != seed
            or value.get("next_episode") != next_episode or value.get("pending_episode") is not None):
        raise RuntimeError("LEO training boundary mismatch or uncommitted episode; explicit recovery required")
    from suites.tmc_compact.profiles import victim_schedule
    schedule = victim_schedule(profile) if profile is not None else [LOADS[i % 3] for i in range(30)]
    if value.get("load_schedule") != schedule:
        raise RuntimeError("Frozen mixed-load schedule changed")
    if profile is not None and profile.get('scale_revision') and random_seed is not None:
        if value.get('next_victim_random_seed') != random_seed:
            raise RuntimeError('Full victim boundary does not register this next episode random seed')
    return value


def atomic_json(path, payload):
    from launcher.common import atomic_json as durable_write
    durable_write(Path(path), payload)


def reduce_score(scores):
    values = list(scores.values())
    if not values or any(x is None or not math.isfinite(float(x)) for x in values):
        return None
    return max(float(x) for x in values)
