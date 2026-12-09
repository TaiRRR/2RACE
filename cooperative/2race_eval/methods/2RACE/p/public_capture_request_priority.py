from collections import Counter
import public_capture_consistency as core

identity=lambda r:tuple(int(r[k]) for k in ('receiver_index','target','slot'))

def prioritize(pool,physical,normal):
    core.need(len(physical)==len(normal)==3,'THREE_PP_O_MEMBERS')
    core.need(all(r['locally_eligible'] for r in pool),'ORIGINAL_ELIGIBLE_POOL_ONLY')
    computations={};scored=[];costs=Counter()
    for r in pool:
        ri=int(r['receiver_index']);target=int(r['target'])%6
        core.need(0<=ri<3,'ORIGINAL_RECEIVER_INDEX')
        kind=(ri,target==core.CATCH)
        if (normal[ri]==core.CATCH)==kind[1]:
            interval=[0,0];reason='SAME_CATCH_SET'
        else:
            if kind not in computations:
                other=list(normal);other[ri]=target
                calc=core.compare(physical,normal,other)
                computations[kind]=calc
                for k in ('pair_checks','triple_checks','compatible_worlds'):costs[k]+=calc[k]
            calc=computations[kind];interval=calc['other_minus_parent_twice_reward'];reason=calc['reason']
        core.need(interval is not None,'EXPLICIT_CURRENT_REWARD_RANGE')
        scored.append(dict(identity=list(identity(r)),target_env=target,
            desired_minus_normal_twice_reward=list(interval),
            strict_current_reward_priority=interval[1]<0,reason=reason,
            actual_target_hit='NOT_MEASURED',actual_full_G='NOT_MEASURED'))

    order=sorted(range(len(pool)),key=lambda i:(scored[i]['desired_minus_normal_twice_reward'][1]
                 if scored[i]['strict_current_reward_priority'] else 0))
    ranked=[pool[i] for i in order]
    note=dict(schema='PUBLIC_COMPATIBLE_CAPTURE_REQUEST_PRIORITY_V1',
        normal_env=list(normal),request_scores=scored,
        priority_requests=sum(r['strict_current_reward_priority'] for r in scored),
        unique_catch_flip_comparisons=len(computations),
        comparisons=[dict(receiver_index=k[0],desired_catch=k[1],calculation=v) for k,v in computations.items()],
        pair_checks=costs['pair_checks'],triple_checks=costs['triple_checks'],compatible_worlds=costs['compatible_worlds'],
        order=order,original_request_count=min(2,len(pool)),new_request_count=min(2,len(ranked)),
        changed=[identity(r) for r in ranked[:2]]!=[identity(r) for r in pool[:2]],
        future_value='NOT_MEASURED',new_model_F=0,new_model_B=0,new_environment_queries=0)
    return ranked,note
