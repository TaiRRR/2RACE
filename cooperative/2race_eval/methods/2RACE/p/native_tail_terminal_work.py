from native_public_tail_core import need
from public_traffic_conflict import routes,CONFIG

SCHEMA='NATIVE_FEEDBACK_PREFIX_PLUS_RELAXED_REMAINING_WORK_V1'


def terminal(alias,states,prefix_horizon,remaining):
    need(alias in CONFIG and len(states)==CONFIG[alias][0],'TERMINAL_PUBLIC_LAYOUT')
    need(type(prefix_horizon) is int and prefix_horizon>=0 and type(remaining) is int and remaining>=0,'TERMINAL_FINITE_HORIZON')
    paths=routes(alias);counts=[]
    for s in states:
        if s is None:counts.append(0);continue
        r,p=map(int,s);need(0<=r<len(paths) and 0<=p<len(paths[r]),'TERMINAL_ROUTE_PROGRESS')
        counts.append(min(remaining,len(paths[r])-p-1))
    constant=sum(k*(prefix_horizon+1)+k*(k+1)//2 for k in counts)
    return dict(age_coefficients=counts,constant_centireward_units=constant,
        remaining_steps=remaining,terminal_collision_cost='OMITTED_RELAXATION',
        assumption='Known members independently take gas until exit or original horizon; no arrivals or new attacks.')


def choose(alias,prediction,original,horizon):
    need(prediction['applied'] and len(prediction['branches'])==2 and original in (0,1),'TWO_APPLIED_BRANCHES')
    H=prediction['horizon'];t=prediction['actual_t'];remaining=horizon-t-1-H
    need(0<H<=3 and remaining>=0,'ORIGINAL_HORIZON_PRESERVED')
    costs=[]
    for branch in prediction['branches']:
        need(len(branch)==H and [s['h'] for s in branch]==list(range(1,H+1)),'CONTIGUOUS_MODEL_PREFIX')
        n=len(branch[0]['active_after'])
        a=[sum(int(s['active_after'][i]) for s in branch) for i in range(n)]
        b=sum(1000*s['collisions']+(s['h']+1)*sum(s['active_after']) for s in branch)
        tail=terminal(alias,branch[-1]['states_after'],H,remaining)
        costs.append(dict(age_coefficients=[x+y for x,y in zip(a,tail['age_coefficients'])],
            constant_centireward_units=b+tail['constant_centireward_units'],
            prefix_age_coefficients=a,prefix_constant_centireward_units=b,terminal=tail))
    other=1-original
    delta=[x-y for x,y in zip(costs[other]['age_coefficients'],costs[original]['age_coefficients'])]
    constant=costs[other]['constant_centireward_units']-costs[original]['constant_centireward_units']
    lower=constant if all(v>=0 for v in delta) else None
    selected=other if lower is not None and lower>0 else original
    return dict(schema=SCHEMA,original=original,chosen=selected,changed=selected!=original,costs=costs,
        other_minus_parent_age_coefficients=delta,other_minus_parent_constant_centireward_units=constant,
        model_lower_bound_centireward_units=lower,
        reason='STRICT_DECLARED_PREFIX_TERMINAL_DOMINANCE' if selected!=original else 'NO_STRICT_MODEL_DOMINANCE_EXACT_PARENT',
        actual_G='NOT_MEASURED',model_difference_guarantee_not_true_G=True)
