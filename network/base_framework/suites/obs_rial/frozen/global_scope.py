import importlib
R04 = 'R04_GLOBAL_GEOMETRY_SCOPE'

def global_geometry(original, public, obs, q, scores, phi, **kwargs):
    maximum = max(scores)
    if not maximum > phi:
        raise ValueError('ORIGINAL_GLOBAL_GATE_REQUIRED')
    excluded = [i for (i, s) in enumerate(scores) if not s > phi]
    result = original(public, obs, q, [maximum] * len(scores), phi, **kwargs)
    (requests, rows, directions) = result
    for row in rows:
        i = row['receiver_index']
        row['original_receiver_score'] = float(scores[i])
        row['original_receiver_qualified'] = scores[i] > phi
    public.meter.add('global_geometry_scans')
    public.meter.add('global_geometry_added_receiver_views', len(excluded))
    return (result, dict(expanded=bool(excluded), all_triggered_steps=True, original_global_phi=float(phi), original_scores=list(map(float, scores)), additional_receivers=excluded, extra_locally_eligible=sum((r['locally_eligible'] and (not r['original_receiver_qualified']) for r in rows)), extra_requests=sum((not r['original_receiver_qualified'] for r in requests)), eligibility='positive gap and distance<1 unchanged; only per-receiver score restriction removed after original global trigger'))

def install(system):
    from suites.obs_rial.frozen.v05server.adapter import modules
    ms = modules(system)
    prefix = 'suites.obs_rial.frozen.frozen_v12' if system == 'OBS' else 'suites.obs_rial.frozen.frozen_rial_v12'
    pair = importlib.import_module(prefix + '.request_coverage')
    attack = importlib.import_module(prefix + '.attack')
    if not hasattr(pair, '_global_original_geometry'):
        original = pair.select_geometry
        pair._global_original_geometry = original

        def select(public, *args, **kwargs):
            if getattr(public, 'active_algorithm', None) != R04:
                return original(public, *args, **kwargs)
            (result, note) = global_geometry(original, public, *args, **kwargs)
            public._global_scope_note = note
            return result
        pair.select_geometry = select
        old = pair.pair_step

        def execute(public, *args, **kwargs):
            (actions, d) = old(public, *args, **kwargs)
            if getattr(public, 'active_algorithm', None) == R04:
                d['request_coverage']['suites.obs_rial.frozen.global_scope'] = public._global_scope_note
            return (actions, d)
        pair.pair_step = execute
    if not hasattr(attack, '_global_pure_constructor'):
        pure = attack.constructor
        attack._global_pure_constructor = pure

        def constructor(public, *args, **kwargs):
            if getattr(public, 'active_algorithm', None) == R04 and kwargs.get('target_override') is not None:
                kwargs['objective'] = 'TARGET_MARGIN'
            return pure(public, *args, **kwargs)
        attack.constructor = constructor
    return ms
