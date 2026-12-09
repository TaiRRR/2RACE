import importlib
import numpy as np
import torch
import nav_native_backup_value as value
from honest_relay import helpers

need=value.need

def choose(public,obs,data,t,support,current_q):
    original=int(data['chosen']);cs=data['candidates'];L=public.layout
    note=dict(schema=value.SCHEMA,original=original,chosen=original,changed=False,
              eligible=False,reason='PRESERVE_PARENT_PAIR_SCOPE',calculation=None,
              extra_F=0,extra_B=0,extra_PGD=0,world_summary=None,
              virtual_inputs=None,virtual_Q=None,virtual_joints=None,
              continuation='ONE_NATIVE_GREEDY_STEP_NO_NEXT_ATTACK_THEN_IDEAL_ARRIVAL',
              unselected_G='NOT_MEASURED')
    need(not any(hasattr(public,k) for k in ('env','root','snapshot','future','reward','private_state','G','task_id','baseline_table','required_wins')),'PUBLIC_BACKUP_PERMISSION')
    if public.alias!='Nav' or data['merge'] or not data['two_choice'] or len(cs)!=2 or any(c['point'] is None for c in cs):return original,note
    need(type(t) is int and 0<=t<L.horizon,'ACTUAL_NATIVE_TIME')
    remaining=int(L.horizon)-t
    if remaining<2:return original,dict(note,reason='NO_SECOND_TRANSITION_PARENT')
    need(L.members==3 and L.physical==27 and getattr(L,'env_actions',getattr(L,'actions',None))==5,'ORIGINAL_NAV_LAYOUT')
    native=importlib.import_module('frozen_rial_v12.native' if hasattr(L,'env_actions') else 'frozen_v12.native')
    for c in cs:
        norm,_,_=native.check(np.asarray(obs[c['receiver']],np.float32),c['point'],L,c['slot'])
        need(norm==c['norm'] and norm<=1.,'ACTUAL_LEGAL_RESPONSE_WITNESS')
    physical=[np.asarray(obs[a],np.float32)[:27] for a in public.agents]
    actions=[[int(c['actions'][a][0]) for a in public.agents] for c in cs]
    p=value.prepare(support,physical,actions,remaining);note['world_summary']=p['world_summary']
    note['member_view_consensus']=p['consensus']
    other=1-original
    if np.any(p['goals'][other]>p['goals'][original]):return original,dict(note,reason='PRESERVE_IMMEDIATE_ARRIVAL')
    if not p['sufficient']:return original,dict(note,reason='AMBIGUOUS_COMPLETE_NEXT_IMAGE_PARENT')
    H=helpers();views=[]
    for physical_next,c in zip(p['views'],cs):
        messages=H.outbound(public,c['actions'])
        oo={a:np.concatenate((physical_next[i],np.asarray(obs[a],np.float32)[27:])) for i,a in enumerate(public.agents)}
        views.append(H.recompose(public,oo,messages))
    cache=[[(np.asarray(obs[a],np.float32),np.asarray(current_q[i],np.float32))] for i,a in enumerate(public.agents)]
    all_q=[];joints=[];count=0;outputs=L.q_outputs if hasattr(L,'env_actions') else L.actions
    for vv in views:
        qq=[]
        for i,x in enumerate(vv):
            hit=next((q for old,q in cache[i] if np.array_equal(x,old)),None)
            if hit is None:
                need(count<6,'SIX_FORWARD_BOUND_BEFORE_QUERY')
                with torch.no_grad():q=public.native.get_action_logits(x)
                need(q.dtype==torch.float32 and q.shape==(outputs,) and bool(torch.isfinite(q).all()),'NATIVE_BACKUP_FP32_Q')
                hit=q.detach().cpu().numpy().copy();cache[i].append((x,hit));count+=1
                public.meter.add('nav_backup_reference_F')
            qq.append(hit)
        qs=np.stack(qq);all_q.append(qs);joints.append(np.argmax(qs,axis=1).astype(np.int64).tolist())
    chosen,calculation=value.choose(p,joints,original)
    note.update(chosen=chosen,changed=chosen!=original,eligible=True,reason=calculation['reason'],calculation=calculation,
                virtual_inputs=views,virtual_Q=all_q,virtual_joints=joints,extra_F=count)
    return chosen,note
