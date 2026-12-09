def identity(row):return tuple(int(row[k]) for k in ('receiver_index','target','slot'))
def choose(pool,active,traffic):
    original=pool[:2]
    if not traffic:return original,'NONTRAFFIC_EXACT_PARENT'
    if not pool:return original,'COLD_EXACT_PARENT'
    if active is None or any(type(v) is not bool for v in active):raise ValueError('PUBLIC_BOOLEAN_ACTIVITY_MASK')
    if any(not 0<=r['receiver_index']<len(active) for r in pool):raise ValueError('RECEIVER_INDEX')
    available=[r for r in pool if active[r['receiver_index']]]
    if not available:return original,'NO_ACTIVE_LOCAL_SUPPLY_EXACT_PARENT'
    return available[:2],'ACTIVE_ORIGINAL_ELIGIBLE_POOL'
