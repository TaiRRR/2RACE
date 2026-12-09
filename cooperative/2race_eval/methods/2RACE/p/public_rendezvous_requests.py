from functools import lru_cache
import public_traffic_conflict as P

need=P.need


@lru_cache(maxsize=2)
def common_cells(alias):
    routes=P.routes(alias)
    return tuple(tuple(tuple((pi,pj,point) for pi,point in enumerate(a) for pj,other in enumerate(b) if point==other)
                       for b in routes) for a in routes)


def meeting_pair(alias,decoded,remaining):
    need(isinstance(remaining,int) and remaining>=0,'PUBLIC_REMAINING_HORIZON')
    common=common_cells(alias);best=None;checks=0
    for i,first in enumerate(decoded):
        if first is None:continue
        for j,second in enumerate(decoded[i+1:],i+1):
            if second is None:continue
            for pi,pj,point in common[first[0]][second[0]]:
                checks+=1;di=pi-first[1];dj=pj-second[1]
                if min(di,dj)<0 or max(di,dj)==0 or max(di,dj)>remaining:continue
                key=(max(di,dj),di+dj,i,j,pi,pj)
                if best is None or key<best[0]:
                    best=(key,dict(members=[i,j],route_ids=[first[0],second[0]],route_indices=[pi,pj],
                                   common_point=list(point),remaining_distances=[di,dj],
                                   earliest_unit_speed_meeting=max(di,dj)))
    return (None if best is None else best[1]),checks


def score(pair,actions):
    i,j=pair['members'];di,dj=pair['remaining_distances']
    a,b=di-int(actions[i]),dj-int(actions[j])
    if min(a,b)<0:return (0,0),dict(valid_common_point=False,post_action_distances=[a,b],arrival_gap=None)
    return (1,-abs(a-b)),dict(valid_common_point=True,post_action_distances=[a,b],arrival_gap=abs(a-b))


def prioritize(pool,alias,physical,normal_actions,remaining):
    note=dict(reason='NONTRAFFIC_OR_EMPTY_POOL_PARENT',pair=None,public_decode_status=None,
        route_cell_comparisons=0,baseline=None,request_scores=[],priority_requests=0,
        hypothetical_unit_speed_continuation=True,future_queries=0)
    if alias not in P.CONFIG or not pool:return list(pool),note
    decoded,why=P.decode(alias,physical);note['public_decode_status']=why
    if decoded is None:return list(pool),dict(note,reason='AMBIGUOUS_PUBLIC_PARENT')
    need(len(normal_actions)==len(decoded) and all(int(a) in (0,1) for a in normal_actions),'NATIVE_TRAFFIC_NORMAL_ACTIONS')
    pair,comparisons=meeting_pair(alias,decoded,remaining)
    note.update(pair=pair,route_cell_comparisons=comparisons)
    if pair is None:return list(pool),dict(note,reason='NO_PUBLIC_FUTURE_COMMON_POINT_PARENT')
    base,base_note=score(pair,normal_actions);scores=[];flags=[]
    for request in pool:
        actions=list(normal_actions);actions[int(request['receiver_index'])]=int(request['target'])%2
        value,detail=score(pair,actions);better=value>base
        scores.append(value);flags.append(better)
        note['request_scores'].append(dict(**detail,strictly_better_than_normal=better))
    count=sum(flags);note.update(baseline=base_note,priority_requests=count)
    if not count:return list(pool),dict(note,reason='NO_ELIGIBLE_TIMING_PROGRESS_PARENT')
    order=sorted(range(len(pool)),key=lambda k:(0 if flags[k] else 1,
        -scores[k][0] if flags[k] else 0,-scores[k][1] if flags[k] else 0,k))
    return [pool[k] for k in order],dict(note,reason='PUBLIC_MEETING_ARRIVAL_GAP_PRIORITY')
