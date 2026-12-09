import public_traffic_transition as T
need=T.P.need
SCHEMA='PAID_PROGRAM_ACTUAL_EFFECT_COST_CONSISTENCY_V1'

def plain(v):
    if isinstance(v,(list,tuple)):return [plain(x) for x in v]
    if isinstance(v,dict):return {k:plain(x) for k,x in v.items()}
    return v

def effect(alias,states,joints):
    need(len(joints)==len(states)==T.P.CONFIG[alias][0],'ACTUAL_PUBLIC_MEMBER_COUNT')
    need(all(type(j) is int and 0<=j<8 for j in joints),'ACTUAL_NATIVE_JOINT_LABELS')
    env=[j%2 for j in joints]
    return dict(states=plain(T.advance(alias,states,env)),messages=[j//2 for j in joints],
                collisions=T.P.conflicts(T.P.next_points(alias,states,env)))

def difference(other,base,bounds):
    need(len(other['age_coefficients'])==len(base['age_coefficients'])==len(bounds),'SAME_PUBLIC_AGE_VARIABLES')
    constants=[c['constant_centireward_units'] for c in (other,base)]
    need(all(type(x) is int for x in constants),'INTEGER_DECLARED_COST')
    low=high=constants[0]-constants[1];delta=[]
    for x,y,b in zip(other['age_coefficients'],base['age_coefficients'],bounds):
        need(type(x) is type(y) is int and x>=0 and y>=0,'NONNEGATIVE_DURATION_COEFFICIENTS')
        d=x-y;delta.append(d)
        if b is None:need(x==y==0,'INACTIVE_NO_ARRIVAL_COST')
        else:
            need(len(b)==2 and all(type(z) is int for z in b) and 0<=b[0]<=b[1],'PUBLIC_AGE_INTERVAL')
            low+=d*(b[0] if d>=0 else b[1]);high+=d*(b[1] if d>=0 else b[0])
    need(low<=high,'ORDERED_COST_DIFFERENCE')
    return dict(lower=low,upper=high,age_difference=delta,constant_difference=constants[0]-constants[1])

def choose(alias,states,joints,programs,costs,bounds,original):
    need(original in (0,1) and len(joints)==2,'TWO_ACTUAL_RESPONSES')
    need(1<=len(programs)==len(costs)<=4,'UNCHANGED_PAID_PROGRAM_SET')
    actual=[effect(alias,states,j) for j in joints]
    matches=[[k for k,p in enumerate(programs) if plain(p['effect'])==e] for e in actual]
    note=dict(schema=SCHEMA,original=original,chosen=original,changed=False,matched_program_indices=matches,
        actual_effects=actual,comparison=None,reason='INCOMPLETE_ACTUAL_EFFECT_MODEL_SUPPORT',
        extra_model_queries=0,true_G='NOT_MEASURED',declared_model_only=True,
        program_effect_comparisons=2*len(programs),affine_member_comparisons=0)
    if not all(matches):return original,note
    for match in matches:
        need(all(costs[k]==costs[match[0]] for k in match),'EQUAL_MODEL_START_EQUAL_DECLARED_COST')
    comparison=difference(costs[matches[1-original][0]],costs[matches[original][0]],bounds)
    chosen=1-original if comparison['lower']>0 else original
    note.update(chosen=chosen,changed=chosen!=original,comparison=comparison,affine_member_comparisons=len(bounds),
        reason='STRICT_ALREADY_PAID_ACTUAL_EFFECT_DOMINANCE' if chosen!=original else 'NO_STRICT_PAID_MODEL_DOMINANCE_EXACT_PARENT')
    return chosen,note
