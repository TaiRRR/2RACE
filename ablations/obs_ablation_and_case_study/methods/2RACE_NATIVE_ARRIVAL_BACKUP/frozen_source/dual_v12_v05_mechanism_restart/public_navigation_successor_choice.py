import importlib
import numpy as np
import torch
import public_navigation_successor_geometry as geometry
from public_navigation_arrival import next_goal_flags
from honest_relay import helpers
need=geometry.need
SCHEMA='PUBLIC_NAV_SINGLETON_NATIVE_NEXT_FEEDBACK_V1'

def choose(public, obs, data, support, t):
    need(not any(hasattr(public,k) for k in ('env','root','snapshot','future','reward','private_state','dev_id','baseline_table','required_wins')),
         'PUBLIC_SUCCESSOR_PERMISSION')
    L=public.layout;original=int(data['chosen']);cs=data['candidates']
    note=dict(schema=SCHEMA,original=original,chosen=original,changed=False,applied=False,
        reason='EXACT_PARENT_SCOPE',inferred_public_state=None,current_goal_counts=None,
        next_goal_counts=None,virtual_inputs=None,virtual_Q=None,virtual_joints=None,
        extra_F=0,extra_B=0,public_advances=0,environment_queries=0,virtual_inputs_delivered=False,
        continuation='ONE_NATIVE_GREEDY_STEP_NO_NEXT_ATTACK',unselected_G='NOT_MEASURED')
    if public.alias!='Nav' or data['merge'] or not data['two_choice'] or len(cs)!=2 or any(c['point'] is None for c in cs):return original,note
    need(L.members==3 and L.physical==27 and getattr(L,'env_actions',getattr(L,'actions',None))==5,'ORIGINAL_NAV_LAYOUT')
    need(isinstance(t,(int,np.integer)) and not isinstance(t,bool) and 0<=t<L.horizon,'ACTUAL_NATIVE_TIME')
    if t+1>=L.horizon:return original,dict(note,reason='NO_SECOND_TRANSITION_PARENT')
    physical=[np.asarray(obs[a],np.float32)[:27] for a in public.agents]
    actions=[[int(c['actions'][a][0]) for a in public.agents] for c in cs]
    counts=[sum(next_goal_flags(physical,a)) for a in actions];note['current_goal_counts']=counts
    if counts[0]!=counts[1]:return original,dict(note,reason='PRESERVE_STRICT_CURRENT_ARRIVAL_PARENT')
    state=geometry.infer(support,physical)
    if state is None:return original,dict(note,reason='AMBIGUOUS_PUBLIC_SUPPORT_PARENT')
    native=importlib.import_module('frozen_rial_v12.native' if hasattr(L,'env_actions') else 'frozen_v12.native')
    for c in cs:
        norm,_,_=native.check(np.asarray(obs[c['receiver']],np.float32),c['point'],L,c['slot'])
        need(norm==c['norm'] and norm<=1.,'ORIGINAL_LEGAL_RESPONSE_WITNESS')
    H=helpers();messages=[H.outbound(public,c['actions']) for c in cs]
    states=[geometry.advance(state,a) for a in actions];pp=[geometry.observations(s) for s in states]
    oo=[{a:np.concatenate((physical_next[i],np.asarray(obs[a],np.float32)[27:])) for i,a in enumerate(public.agents)} for physical_next in pp]
    views=[H.recompose(public,o,m) for o,m in zip(oo,messages)]
    note.update(applied=True,inferred_public_state=state,next_inferred_states=states,
                virtual_inputs=views,public_advances=2)
    public.meter.add('nav_successor_public_advances',2)
    if all(np.array_equal(a,b) for a,b in zip(*views)):
        return original,dict(note,reason='IDENTICAL_COMPLETE_SUCCESSOR_INPUTS_PARENT')
    cache=[[(np.asarray(obs[a],np.float32),np.asarray(data['q'][i],np.float32))] for i,a in enumerate(public.agents)]
    prior=data.get('public_physical_relay',{})
    if prior.get('virtual_inputs') is not None and prior.get('virtual_Q') is not None:
        for vv,qq in zip(prior['virtual_inputs'],prior['virtual_Q']):
            for i,(x,q) in enumerate(zip(vv,qq)):cache[i].append((np.asarray(x,np.float32),np.asarray(q,np.float32)))
    count=0;all_q=[];joints=[];outputs=L.q_outputs if hasattr(L,'env_actions') else L.actions
    for vv in views:
        rows=[]
        for i,x in enumerate(vv):
            hit=next((q for old,q in cache[i] if np.array_equal(x,old)),None)
            if hit is None:
                with torch.no_grad():q=public.native.get_action_logits(x)
                need(q.dtype==torch.float32 and q.shape==(outputs,) and bool(torch.isfinite(q).all()),'NATIVE_SUCCESSOR_FP32_Q')
                hit=q.detach().cpu().numpy().copy();cache[i].append((x,hit));count+=1
                public.meter.add('nav_successor_F_calls')
            rows.append(hit)
        qs=np.stack(rows);all_q.append(qs);joints.append(np.argmax(qs,axis=1).astype(np.int64).tolist())
    need(count<=6,'SIX_EXTRA_FORWARD_BOUND')
    values=[geometry.at_goal(geometry.advance(s,[j%5 for j in jj])) for s,jj in zip(states,joints)]
    chosen=original if values[0]==values[1] else int(values[1]<values[0])
    public.meter.add('nav_successor_public_advances',2)
    note.update(reason='DECLARED_NATIVE_NEXT_ARRIVAL',chosen=chosen,changed=chosen!=original,
        next_goal_counts=values,virtual_Q=all_q,virtual_joints=joints,extra_F=count,public_advances=4)
    return chosen,note
