import importlib,time
import numpy as np
import torch
import cold_live_logit_spread_margin as parent
import public_traffic_conflict as P
from honest_relay import helpers

PROPOSAL='UNREGISTERED_PUBLIC_PHYSICAL_RELAY'
PARENT=parent.PROPOSAL
FIELD='public_physical_relay'
SCHEMA='PUBLIC_CURRENT_AND_FIXED_PHYSICAL_RELAY_COLLISION_LEXICOGRAPHIC_V1'
SCOPE='_public_physical_relay_scope'
need=P.need
INHERITED=('cold_nearest_target_margin','cold_global_nearest_margin','cold_live_logit_spread_margin')

def choose(public,obs,normal,data):
    need(not any(hasattr(public,k) for k in ('env','root','snapshot','future','reward','private_state','dev_id','baseline_table','required_wins')),'PUBLIC_RELAY_PERMISSION')
    original=int(data['chosen']);cs=data['candidates'];L=public.layout
    note=dict(schema=SCHEMA,parent=PARENT,original_chosen=original,chosen=original,changed=False,applied=False,
        reason='EXACT_PARENT_SCOPE',current_collisions=None,relay_collisions=None,virtual_joints=None,
        virtual_inputs=None,virtual_Q=None,extra_F=0,extra_B=0,kinematic_predictions=0,
        physical_held_fixed=True,queried_environment_transitions=0,virtual_inputs_delivered=False,
        unselected_G='NOT_MEASURED')
    if public.alias not in P.CONFIG or data['merge'] or not data['two_choice'] or len(cs)!=2 or any(c['point'] is None for c in cs):return original,note
    physical=[np.asarray(obs[a],np.float32)[:L.physical] for a in public.agents]
    decoded,reason=P.decode(public.alias,physical);note['decode_status']=reason
    if decoded is None:return original,dict(note,reason='AMBIGUOUS_PUBLIC_EXACT_PARENT')
    native=importlib.import_module('frozen_rial_v12.native' if hasattr(L,'env_actions') else 'frozen_v12.native')
    for c in cs:
        norm,_,_=native.check(np.asarray(obs[c['receiver']],np.float32),c['point'],L,c['slot'])
        need(norm==c['norm'] and norm<=1.,'ORIGINAL_LEGAL_RESPONSE_WITNESS')
    current=[P.conflicts(P.next_points(public.alias,decoded,[int(c['actions'][a][0]) for a in public.agents])) for c in cs]
    note.update(applied=True,current_collisions=current,kinematic_predictions=2)
    if current[0]!=current[1]:
        chosen=int(current[1]>current[0]);note.update(reason='STRICT_CURRENT_PHYSICAL_COLLISIONS',chosen=chosen,changed=chosen!=original)
        return chosen,note
    H=helpers();messages=[H.outbound(public,c['actions']) for c in cs]
    if np.array_equal(*messages):return original,dict(note,reason='EQUAL_CURRENT_COLLISIONS_AND_PAYLOAD_EXACT_PARENT')
    cache=[[(np.asarray(obs[a],np.float32),np.asarray(data['q'][i],np.float32))] for i,a in enumerate(public.agents)]
    views=[H.recompose(public,obs,m) for m in messages];outputs=L.q_outputs if hasattr(L,'env_actions') else L.actions
    all_q=[];joints=[];count=0
    for vv in views:
        qs=[]
        for i,x in enumerate(vv):
            hit=next((q for old,q in cache[i] if np.array_equal(x,old)),None)
            if hit is None:
                with torch.no_grad():q=public.native.get_action_logits(x)
                need(q.dtype==torch.float32 and q.shape==(outputs,) and bool(torch.isfinite(q).all()),'NATIVE_RELAY_FP32_Q')
                hit=q.detach().cpu().numpy().copy();cache[i].append((x,hit));count+=1
                public.meter.add('public_physical_relay_F_calls')
            qs.append(hit)
        qs=np.stack(qs);all_q.append(qs);joints.append(np.argmax(qs,axis=1).astype(np.int64).tolist())
    need(count<=2*L.members,'FINITE_RELAY_FORWARD_BOUND')
    actions=[[j%(L.env_actions if hasattr(L,'env_actions') else L.actions) for j in jj] for jj in joints]
    values=[P.conflicts(P.next_points(public.alias,decoded,a)) for a in actions]
    chosen=0 if values[0]>values[1] else 1 if values[1]>values[0] else original
    note.update(reason='FIXED_PUBLIC_PHYSICAL_RELAY_COLLISIONS',chosen=chosen,changed=chosen!=original,
        relay_collisions=values,virtual_joints=joints,virtual_inputs=views,virtual_Q=all_q,extra_F=count,kinematic_predictions=4)
    return chosen,note

def install(system):
    ms=parent.install(system);prefix='frozen_v12' if system=='OBS' else 'frozen_rial_v12'
    pair=importlib.import_module(prefix+'.request_coverage')
    if not hasattr(pair,'_public_physical_relay_previous_pair'):
        previous=pair.pair_step;pair._public_physical_relay_previous_pair=previous
        def pair_call(public,obs,normal,*args,**kwargs):
            actions,data=previous(public,obs,normal,*args,**kwargs)
            state=getattr(public,SCOPE,None)
            if state is None:return actions,data
            began=time.perf_counter();state['calls']+=1
            selected,note=choose(public,obs,normal,data);note['actual_t']=state['t'];state['note']=note
            from frozen_rial_v12.runtime import equal
            c=data['candidates'][selected];receiver=c['receiver']
            data.update(chosen=selected,receiver=receiver,normal_receiver_input=obs[receiver],
                sent=int(c['point'] is not None and c['norm']>0),
                env_changed=int(normal[receiver][0]!=c['actions'][receiver][0]),
                full_changed=int(not equal(data['normal_signature'],c['signature']['response'])))
            data[FIELD]=note
            public.meter.add('public_physical_relay_decisions');public.meter.add('public_physical_relay_changes',int(note['changed']))
            public.meter.add('public_physical_relay_kinematic_predictions',note['kinematic_predictions'])
            public.meter.add('public_physical_relay_pair_comparisons',note['kinematic_predictions']*public.layout.members*(public.layout.members-1)//2)
            public.meter.add('public_physical_relay_inclusive_seconds',time.perf_counter()-began)
            return c['actions'],data
        pair.pair_step=pair_call
    methods=ms['methods']
    if not hasattr(methods,'_public_physical_relay_previous_execute'):
        previous_execute=methods.execute;methods._public_physical_relay_previous_execute=previous_execute
        def execute(public,obs,seeds,method,reference=False,t=0):
            if getattr(public,'active_algorithm',None)!=PROPOSAL:return previous_execute(public,obs,seeds,method,reference=reference,t=t)
            need(method=='V12' and not reference and isinstance(t,(int,np.integer)) and not isinstance(t,bool)
                 and 0<=t<public.layout.horizon and not hasattr(public,SCOPE),'NATIVE_PUBLIC_RELAY_TIME_SCOPE')
            state=dict(calls=0,note=None,t=int(t));setattr(public,SCOPE,state);public.active_algorithm=PARENT
            try:
                actions,data=previous_execute(public,obs,seeds,method,reference=reference,t=t)
                need(state['calls']==int(data['trigger']),'ONE_ACTUAL_SELECTOR_PER_TRIGGER')
                if state['note'] is None:data[FIELD]=dict(schema=SCHEMA,parent=PARENT,actual_t=int(t),changed=False,reason='CLOSED',extra_F=0,extra_B=0,kinematic_predictions=0)
                need(sum(c['iterations'] for c in data['candidates'])==(20 if data['trigger'] else 0),'ORIGINAL_PRIMARY20')
                return actions,data
            finally:public.active_algorithm=PROPOSAL;delattr(public,SCOPE)
        methods.execute=execute
    episode=ms['episode'];episode.execute=methods.execute
    need(episode.run_episode.__globals__['execute'] is methods.execute,'REAL_RELAY_DISPATCH')
    if not hasattr(episode,'_public_physical_relay_previous_compact'):
        previous_compact=episode.compact_step;episode._public_physical_relay_previous_compact=previous_compact
        def compact(public,obs,cache,actions,data,*args,**kwargs):
            row=previous_compact(public,obs,cache,actions,data,*args,**kwargs)
            if getattr(public,'active_algorithm',None)==PROPOSAL:
                for field in (*INHERITED,FIELD):
                    if field in data:row[field]=data[field]
                    for c,d in zip(row['candidates'],data['candidates']):
                        if field in d:c[field]=d[field]
            return row
        episode.compact_step=compact
    return ms
