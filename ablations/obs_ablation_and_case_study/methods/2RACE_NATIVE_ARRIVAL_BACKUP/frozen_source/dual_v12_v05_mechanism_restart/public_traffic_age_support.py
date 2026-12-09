import itertools
import numpy as np
import public_traffic_conflict as P


class AgeSupport:
    def __init__(self,alias):
        P.need(alias in P.CONFIG,'TRAFFIC_AGE_SCOPE')
        self.alias=alias;self.routes=P.routes(alias);self.n=P.CONFIG[alias][0]
        self.supports=[{None}|{(r,0,0) for r in range(len(self.routes))} for _ in range(self.n)]
        self.next_t=0;self.observed=False;self.comparisons=0

    def observe(self,physical,t):
        P.need(t==self.next_t and not self.observed and len(physical)==self.n,'COMPLETE_PUBLIC_AGE_HISTORY')
        bounds=[];sizes=[];compared=0;grid=P.CONFIG[self.alias][1];nr=len(self.routes)
        for i,raw in enumerate(physical):
            x=np.asarray(raw)
            P.need(x.dtype==np.float32 and x.shape==(9*(self.n+nr+grid),) and np.isfinite(x).all() and np.all((x==0)|(x==1)),'NATIVE_PUBLIC_AGE_OBSERVATION')
            prior=self.supports[i];compared+=len(prior)
            if not np.any(x):new={None} if None in prior else set()
            else:
                aa=x[:9*self.n].reshape(9,self.n)
                rr=x[9*self.n:9*(self.n+nr)].reshape(9,nr)
                pp=x[9*(self.n+nr):].reshape(9,grid)
                P.need(aa[4,i]==1,'OWN_ACTIVE_CENTER')
                routes=set(np.flatnonzero(rr[4]).tolist());positions=set(np.flatnonzero(pp[4]).tolist())
                new={s for s in prior if s is not None and s[0] in routes and s[1] in positions}
            P.need(bool(new),'PUBLIC_AGE_SUPPORT_EMPTY')
            self.supports[i]=new;sizes.append(len(new))
            ages=[s[2] for s in new if s is not None]
            bounds.append(None if not ages else [min(ages),max(ages)])
            P.need(not ages or 0<=min(ages)<=max(ages)<=t,'PUBLIC_AGE_TIME_DOMAIN')
        self.observed=True;self.comparisons+=compared
        return dict(bounds=bounds,support_sizes=sizes,support_comparisons=compared,
                    exact_active=sum(b is not None and b[0]==b[1] for b in bounds),
                    unknown_active=sum(b is not None and b[0]!=b[1] for b in bounds))

    def advance(self,actions,t):
        P.need(t==self.next_t and self.observed and len(actions)==self.n,'PAID_ACTION_AFTER_PUBLIC_OBSERVATION')
        births={(r,0,0) for r in range(len(self.routes))};count=0
        for i,(prior,action) in enumerate(zip(self.supports,actions)):
            P.need(isinstance(action,(int,np.integer)) and action in (0,1),'NATIVE_BINARY_PUBLIC_ACTION')
            new=set()
            for s in prior:
                count+=1
                if s is None:new.add(None);new.update(births)
                elif s[1]+int(action)==len(self.routes[s[0]]):new.add(None);new.update(births)
                else:new.add((s[0],s[1]+int(action),s[2]+1))
            self.supports[i]=new
        self.next_t+=1;self.observed=False
        return count


def cost_difference(costs,original,bounds):
    other=1-original;lo=hi=costs[other]['constant_hundredths']-costs[original]['constant_hundredths']
    for i,b in enumerate(bounds):
        d=costs[other]['age_coefficients'][i]-costs[original]['age_coefficients'][i]
        if b is not None:
            lo+=d*(b[0] if d>=0 else b[1]);hi+=d*(b[1] if d>=0 else b[0])
    return [lo,hi]


def select(alias,physical,actions,original,t,horizon,age_bounds):
    import public_traffic_clearance_cost as old
    broad_choice,note=old.choose(alias,physical,actions,original,t,horizon)
    out=dict(applied=False,chosen=original,changed=False,reason=note['reason'],broad_choice=broad_choice,
             broad=note,new_interval=None,extra_model_queries=0,unselected_G='NOT_MEASURED')
    if not note['applied']:return original,out
    P.need(len(age_bounds)==len(note['age_bounds']),'PUBLIC_AGE_MEMBER_IDENTITY')
    for a,b in zip(age_bounds,note['age_bounds']):
        P.need((a is None)==(b is None),'PUBLIC_AGE_ACTIVE_IDENTITY')
        P.need(a is None or b[0]<=a[0]<=a[1]<=b[1],'HISTORY_NARROWS_PUBLIC_BOUND')
    interval=cost_difference(note['costs'],original,age_bounds)
    broad_interval=note['other_minus_parent_cost_interval_hundredths']
    P.need(broad_interval[0]<=interval[0]<=interval[1]<=broad_interval[1],'VALID_NARROWED_COST_INTERVAL')


    resolved=broad_interval[0]<=0<interval[0]
    chosen=1-original if resolved else original
    out.update(applied=True,chosen=chosen,changed=resolved,
               reason='PUBLIC_HISTORY_RESOLVES_PREVIOUSLY_UNCERTAIN_COST' if resolved else 'NO_NEW_HISTORY_DOMINANCE_EXACT_PARENT',
               new_interval=interval,age_bounds=age_bounds,known_all_gas_choice_not_adopted=broad_choice!=original)
    return chosen,out
