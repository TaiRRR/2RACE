from native_tail_terminal_work import terminal,need
SCHEMA='JOINT_IMMEDIATE_PREFIX_TERMINAL_PUBLIC_COST_V1'

def cost(alias,effect,branch,t,horizon):
    H=len(branch);remaining=horizon-t-1-H
    need(0<=H<=3 and remaining>=0,'FINITE_ORIGINAL_HORIZON')
    need([s['h'] for s in branch]==list(range(1,H+1)),'CONTIGUOUS_PREFIX')
    a=[int(s is not None) for s in effect['states']]
    b=1000*effect['collisions']+sum(a)
    for s in branch:
        a=[x+int(y) for x,y in zip(a,s['active_after'])]
        b+=1000*s['collisions']+(s['h']+1)*sum(s['active_after'])
    last=branch[-1]['states_after'] if branch else effect['states']
    tail=terminal(alias,last,H,remaining)
    return dict(age_coefficients=[x+y for x,y in zip(a,tail['age_coefficients'])],
                constant_centireward_units=b+tail['constant_centireward_units'],terminal=tail,
                immediate=dict(age_coefficients=[int(s is not None) for s in effect['states']],
                               constant_centireward_units=1000*effect['collisions']+sum(s is not None for s in effect['states'])))

def choose(alias,programs,branches,t,horizon):
    need(1<=len(programs)==len(branches)<=4,'FINITE_PROGRAM_SET')
    costs=[cost(alias,p['effect'],b,t,horizon) for p,b in zip(programs,branches)];decisions=[]
    for i,c in enumerate(costs[1:],1):
        delta=[x-y for x,y in zip(c['age_coefficients'],costs[0]['age_coefficients'])]
        constant=c['constant_centireward_units']-costs[0]['constant_centireward_units']
        lower=constant if all(x>=0 for x in delta) else None
        decisions.append(dict(branch_index=i,other_minus_first_age_coefficients=delta,
                              other_minus_first_constant_centireward_units=constant,model_lower_bound=lower,
                              strict_model_dominance=lower is not None and lower>0))
    eligible=[d for d in decisions if d['strict_model_dominance']]
    selected=max(eligible,key=lambda d:(d['model_lower_bound'],-d['branch_index']))['branch_index'] if eligible else 0
    return dict(schema=SCHEMA,costs=costs,decisions=decisions,selected_index=selected,
                complete_G='NOT_MEASURED',declared_model_bound_not_true_return_bound=True)
