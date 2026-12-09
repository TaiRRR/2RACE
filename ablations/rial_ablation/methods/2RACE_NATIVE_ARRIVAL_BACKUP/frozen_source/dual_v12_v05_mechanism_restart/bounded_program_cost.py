from joint_temporal_cost import need

def choose(costs,bounds):
    need(1<=len(costs)<=4,'FINITE_PREQUERIED_PROGRAM_SET')
    first=costs[0];decisions=[]
    need(len(first['age_coefficients'])==len(bounds),'MEMBER_BOUNDS_IDENTITY')
    for k,c in enumerate(costs[1:],1):
        a=[x-y for x,y in zip(c['age_coefficients'],first['age_coefficients'])]
        low=high=c['constant_centireward_units']-first['constant_centireward_units']
        for i,(v,b) in enumerate(zip(a,bounds)):
            if b is None:
                need(c['age_coefficients'][i]==first['age_coefficients'][i]==0,'INACTIVE_NO_ARRIVAL_COST')
            else:
                need(len(b)==2 and all(type(z) is int for z in b) and 0<=b[0]<=b[1],'PUBLIC_INTEGER_AGE_BOUNDS')
                low+=v*(b[0] if v>=0 else b[1]);high+=v*(b[1] if v>=0 else b[0])
        decisions.append(dict(branch_index=k,age_difference=a,lower=low,upper=high,strict=low>0))
    valid=[d for d in decisions if d['strict']]
    selected=max(valid,key=lambda d:(d['lower'],-d['branch_index']))['branch_index'] if valid else 0
    return dict(selected_index=selected,decisions=decisions,model_only=True,true_G='NOT_MEASURED')
