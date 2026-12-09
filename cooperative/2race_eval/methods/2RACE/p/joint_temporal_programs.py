import copy,math
import public_traffic_transition as T
need=T.P.need
SCHEMA='PAID_JOINT_RESPONSE_PROGRAM_FRONTIER_V1'

def effect(alias,states,joints,A=2):
    env=[j%A for j in joints]
    return dict(states=T.advance(alias,states,env),messages=[j//A for j in joints],
                collisions=T.P.conflicts(T.P.next_points(alias,states,env)))

def choose(alias,states,normal_joints,first_joints,rows,q_outputs=8,env_actions=2):
    n=len(states);A=env_actions
    need(alias in T.P.CONFIG and A==2 and q_outputs==8 and len(normal_joints)==len(first_joints)==n,'PUBLIC_NATIVE_LAYOUT')
    need(all(type(j) is int and 0<=j<q_outputs for j in normal_joints+first_joints),'JOINT_LABELS')
    first=effect(alias,states,first_joints,A);normal=effect(alias,states,normal_joints,A);groups=[];admissible=0
    for r in sorted(rows,key=lambda r:(float('inf') if r['distance'] is None else r['distance'],r['receiver_index'],r['target'],r['slot'])):
        if not r['locally_eligible']:continue
        ri,j,d=r['receiver_index'],r['target'],r['distance']
        need(0<=ri<n and 0<=j<q_outputs,'ORIGINAL_ROW_IDENTITY')
        if d is None or not math.isfinite(d) or d<0 or j==normal_joints[ri]:continue
        joints=list(normal_joints);joints[ri]=j;e=effect(alias,states,joints,A)
        if e==first or e==normal:continue
        admissible+=1
        existing=next((p for p in groups if p['receiver_index']==ri and p['effect']==e),None)
        if existing is not None:existing['eligible_source_rows'].append(copy.deepcopy(r));continue
        allowed=[]
        for k in range(q_outputs):
            alternative=list(normal_joints);alternative[ri]=k
            if effect(alias,states,alternative,A)==e:allowed.append(k)
        need(j in allowed and normal_joints[ri] not in allowed,'NONNORMAL_RESPONSE_CLASS')
        groups.append(dict(receiver_index=ri,representative=j,allowed_joints=allowed,effect=e,
                           distance=d,slot=r['slot'],eligible_source_rows=[copy.deepcopy(r)]))

    chosen=[];seen=set()
    for p in groups:
        if p['receiver_index'] not in seen:chosen.append(p);seen.add(p['receiver_index'])
        if len(chosen)==3:break
    if len(chosen)<3:
        chosen.extend(p for p in groups if p not in chosen)
        chosen=chosen[:3]
    return dict(schema=SCHEMA,paid_rows=len(rows),admissible_rows=admissible,distinct_response_programs=len(groups),
                programs=chosen,first_effect=first,branch_budget=3,new_F=0,new_B=0,new_PGD=0,
                local_geometry_is_not_reachability_certificate=True)
