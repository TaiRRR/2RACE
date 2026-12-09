import copy,time
import numpy as np
import torch
import joint_temporal_programs as old
from honest_relay import helpers
T=old.T
need=old.need
effect=old.effect
SCHEMA='LOCAL_FULL_RESPONSE_DIVERSITY_FRONTIER_V1'

def model_inputs(alias,states,payload):
    physical=T.observations(alias,states)
    return np.stack([np.concatenate([physical[i],*payload[i:],*payload[:i]]).astype(np.float32) for i in range(len(states))])

def query(public,xs):
    qs=[];jac=[];anchors=[]
    for values in xs:
        with torch.enable_grad():
            x=torch.tensor(values,dtype=torch.float32,device=public.native.device,requires_grad=True)
            q=public.native.get_action_logits(x);public.meter.add('response_diverse_frontier_F')
            need(q.dtype==torch.float32 and q.shape==(8,) and bool(torch.isfinite(q).all()),'FINITE_FULL_JOINT_Q')
            anchor=int(q.argmax());labels=[j for j in range(8) if j!=anchor];grads=[None]*8;grads[anchor]=np.zeros_like(values)
            for k,j in enumerate(labels):
                g=torch.autograd.grad(q[j]-q[anchor],x,retain_graph=k<len(labels)-1)[0]
                public.meter.add('response_diverse_frontier_B');need(bool(torch.isfinite(g).all()),'FINITE_FULL_JOINT_JACOBIAN')
                grads[j]=g.detach().cpu().numpy().copy()
        qs.append(q.detach().cpu().numpy().copy());jac.append(np.stack(grads));anchors.append(anchor)
    return dict(inputs=xs,Q=np.stack(qs),jacobian=np.stack(jac),anchors=anchors)

def predict(alias,program,payload,reference):
    xs=model_inputs(alias,program['effect']['states'],payload)
    q=reference['Q'];anchors=np.asarray(reference['anchors']);base=q-q[np.arange(len(q)),anchors,None]
    scores=base.astype(np.float64)+np.einsum('ijk,ik->ij',reference['jacobian'].astype(np.float64),xs.astype(np.float64)-reference['inputs'].astype(np.float64))
    joints=scores.argmax(1).astype(int).tolist()
    after=T.advance(alias,program['effect']['states'],[j%2 for j in joints])

    signature=[(None if s is None else tuple(s),j//2) for s,j in zip(after,joints)]
    return dict(scores=scores,joints=joints,states_after=after,signature=signature)

def distance(a,b):return sum(x!=y for x,y in zip(a,b))

def diversify(programs,predictions,reference_signature):
    available=list(range(len(programs)));chosen=[];covered=[reference_signature]
    while available and len(chosen)<3:
        k=max(available,key=lambda i:(min(distance(predictions[i]['signature'],s) for s in covered),-float(programs[i]['distance']),-i))
        novelty=min(distance(predictions[k]['signature'],s) for s in covered)
        if novelty==0:break
        chosen.append(k);covered.append(predictions[k]['signature']);available.remove(k)
    return chosen

def choose(public,obs,states,nj,fj,rows,first_actions):
    began=time.perf_counter();groups=[];admissible=0;first=old.effect(public.alias,states,fj);normal=old.effect(public.alias,states,nj)
    for r in sorted(rows,key=lambda r:(float('inf') if r['distance'] is None else r['distance'],r['receiver_index'],r['target'],r['slot'])):
        if not r['locally_eligible']:continue
        ri,j,d=r['receiver_index'],int(r['target']),r['distance']
        need(d is not None and np.isfinite(d) and d>=0,'ORIGINAL_ELIGIBLE_GEOMETRY')
        joints=list(nj);joints[ri]=j;e=old.effect(public.alias,states,joints)
        if e==first or e==normal:continue
        admissible+=1;existing=next((p for p in groups if p['receiver_index']==ri and p['effect']==e),None)
        if existing is not None:existing['eligible_source_rows'].append(copy.deepcopy(r));continue
        allowed=[]
        for k in range(8):
            js=list(nj);js[ri]=k
            if old.effect(public.alias,states,js)==e:allowed.append(k)
        groups.append(dict(receiver_index=ri,representative=j,allowed_joints=allowed,effect=e,distance=d,slot=r['slot'],eligible_source_rows=[copy.deepcopy(r)]))
    note=dict(schema=SCHEMA,paid_rows=len(rows),admissible_rows=admissible,distinct_response_programs=len(groups),first_effect=first,
              programs=[],all_programs=groups,branch_budget=3,new_F=0,new_B=0,new_PGD=0,local_geometry_is_not_reachability_certificate=True,
              predicted_response_is_not_native_confirmation=True)
    if not groups:return note
    H=helpers();payload=H.outbound(public,first_actions);reference=query(public,model_inputs(public.alias,first['states'],payload))
    first_pred=predict(public.alias,dict(effect=first),payload,reference)
    predictions=[]
    for program in groups:
        response={a:(j%2,j//2) for a,j in zip(public.agents,nj)};j=program['representative'];response[public.agents[program['receiver_index']]]=(j%2,j//2)
        predictions.append(predict(public.alias,program,H.outbound(public,response),reference))
    selected=diversify(groups,predictions,first_pred['signature'])
    public.meter.add('response_diverse_frontier_linear_programs',len(groups))
    public.meter.add('response_diverse_frontier_inclusive_seconds',time.perf_counter()-began)
    return dict(note,programs=[groups[k] for k in selected],selected_indices=selected,reference=reference,reference_prediction=first_pred,
                predictions=predictions,new_F=public.layout.members,new_B=7*public.layout.members)
