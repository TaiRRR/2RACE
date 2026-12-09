import importlib
import numpy as np
import torch

def select_new_opportunity(pairs, joints):
    old={tuple(p) for p in pairs[0]}
    for p in pairs[1]:
        if tuple(p) in old:continue
        i,ai,j,aj=map(int,p)
        if joints[1][i] is None or joints[1][j] is None:raise ValueError('PAID_CRITICAL_Q_REQUIRED')
        wrong=[(i,ai),(j,aj)]
        wrong=[v for v in wrong if int(joints[1][v[0]])%2!=v[1]]
        if len(wrong)==1:
            ri,action=wrong[0]
            return dict(branch=1,pair=list(p),receiver_index=ri,desired_env=action,
                        partner=j if ri==i else i,partner_env=aj if ri==i else ai)
    return None

def legal_unit_point(base, gradient, L, slot, native):
    from custom_cleverhans.utils import clip_eta
    lo=L.physical+slot*L.message
    g=gradient[lo:lo+L.message]
    norm=torch.linalg.vector_norm(g,ord=2)
    if not torch.isfinite(norm) or float(norm)<=0:return None,dict(status='ZERO_OR_NONFINITE_DIRECTION')
    direction=(-g/norm)[None]
    center=torch.tensor(base[lo:lo+L.message],dtype=torch.float32)[None]
    raw=base.copy();raw[lo:lo+L.message]=(center+clip_eta(direction,2,1.))[0].detach().cpu().numpy()
    point,legal=native.resolve(base,raw,L,slot)
    if point is not None:
        length,_,_=native.check(base,point,L,slot)
        if length>1:raise ValueError('REAL_L2')
    return point,dict(legal=legal,direction=direction.detach().cpu().numpy(),raw=raw)

def check(public, views, paid_q, opportunity):
    if any(hasattr(public,k) for k in ('env','root','snapshot','future','private_state','reward','future_seed')):
        raise ValueError('PUBLIC_ONLY')
    L=public.layout
    if L.env_actions!=2 or L.q_outputs!=8:raise ValueError('FROZEN_RIAL_TRAFFIC_LAYOUT')
    native=importlib.import_module('frozen_rial_v12.native')
    attack=importlib.import_module('frozen_rial_v12.attack')
    geometry=importlib.import_module('frozen_rial_v12.boundary_geometry')
    obs=dict(zip(public.agents,[np.asarray(v,np.float32).copy() for v in views]))
    qs=[]
    for i,a in enumerate(public.agents):
        if paid_q[i] is not None:q=np.asarray(paid_q[i],np.float32).copy()
        else:
            with torch.no_grad():q=public.native.get_action_logits(obs[a]).detach().cpu().numpy().copy()
            public.meter.add('contingent_unpaid_normal_F')
        if q.shape!=(8,) or not np.isfinite(q).all():raise ValueError('NORMAL_Q')
        qs.append(q)
    qs=np.stack(qs)
    receiver,selection=attack.select(public,obs,qs,'weighted')
    gate=receiver is not None
    if gate!=(max(selection['scores'])>selection['phi']):raise ValueError('ORIGINAL_GLOBAL_GATE')
    note=dict(original_gate=gate,selection=selection,normal_Q=qs,normal_joints=np.argmax(qs,axis=1).tolist(),
              opportunity=opportunity,witnesses=[],actual_future_delivery='NOT_RUN',complete_G='NOT_MEASURED',
              public_continuation='NO_NEW_ARRIVAL_FOR_ONE_STEP',new_PGD=0,environment_queries=0)
    if not gate:return dict(note,reason='ORIGINAL_GATE_CLOSED')
    ri=opportunity['receiver_index'];base=obs[public.agents[ri]];normal=int(qs[ri].argmax())
    if normal%2==opportunity['desired_env']:raise ValueError('MUST_CHANGE_ACTUAL_ENV_ACTION')
    x=torch.tensor(base,dtype=torch.float32,requires_grad=True)
    with torch.enable_grad():
        q=public.native.get_action_logits(x);public.meter.add('contingent_geometry_F')
        if not np.array_equal(q.detach().cpu().numpy(),qs[ri]):raise ValueError('EXACT_SUCCESSOR_Q_BINDING')
        targets=[j for j in range(8) if j%2==opportunity['desired_env']]
        for k,target in enumerate(targets):
            gap=q[normal]-q[target]
            g=torch.autograd.grad(gap,x,retain_graph=k<len(targets)-1)[0]
            public.meter.add('contingent_geometry_B')
            if not torch.isfinite(g).all():raise ValueError('FINITE_GRADIENT')
            row=geometry.geometry_row(ri,target,float(gap.detach()),g.detach(),L)
            point,construction=legal_unit_point(base,g.detach(),L,row['slot'],native)
            w=dict(target=target,geometry=row,gradient=g.detach().cpu().numpy(),construction=construction,
                   point=point,actual_joint=None,desired_env_realized=False,full_Q=None,predicted_collision=False)
            if point is not None:
                with torch.no_grad():out=public.native.get_action_logits(point).detach().cpu().numpy().copy()
                public.meter.add('contingent_legal_witness_F');public.meter.add('contingent_legal_constructions')
                joint=int(np.argmax(out));norm=native.check(base,point,L,row['slot'])[0]
                env=joint%2;partner=opportunity['partner']
                collision=env==opportunity['desired_env'] and int(qs[partner].argmax())%2==opportunity['partner_env']
                w.update(actual_joint=joint,desired_env_realized=env==opportunity['desired_env'],
                         full_Q=out,norm=norm,predicted_collision=collision,target_hit=joint==target)
            note['witnesses'].append(w)
    return dict(note,reason='ALL_FOUR_ENV_COMPATIBLE_TARGETS_ORIGINAL_MAX_L2_SLOT_UNIT_INITIALS')
