from public_navigation_visibility import choice


def prioritize(pool, support, physical, normal_actions):
    memo = {}; flags = []; notes = []
    for r in pool:
        key = (int(r['receiver_index']), int(r['target']) % 5)
        if key not in memo:
            requested = list(normal_actions); requested[key[0]] = key[1]
            _, note = choice(support, physical, [normal_actions, requested], 0)
            memo[key] = note
        note = memo[key]; flags.append(note['changed']); notes.append(note)
    ordered = [r for r, f in zip(pool, flags) if f] + [r for r, f in zip(pool, flags) if not f]
    return ordered, dict(original_pool_priority=flags, request_scores=notes,
        priority_requests=sum(flags), original_pool_size=len(pool), scored_action_groups=len(memo),
        evaluated_member_states=sum(n['difference']['evaluated_member_states'] for n in memo.values() if n['difference'] is not None),
        interpretation='Requested physical action only; actual construction/response not measured here.')
