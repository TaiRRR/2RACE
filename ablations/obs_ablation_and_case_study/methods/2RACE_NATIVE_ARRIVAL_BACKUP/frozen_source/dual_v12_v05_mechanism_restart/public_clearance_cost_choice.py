import importlib,time
import numpy as np
import public_physical_relay_candidate as parent
import public_traffic_clearance_cost as core
PROPOSAL='UNREGISTERED_PUBLIC_CLEARANCE_COST_CHOICE'
PARENT=parent.PROPOSAL
FIELD='public_clearance_cost_choice'
SCHEMA='FINITE_ALL_GAS_NO_ARRIVAL_PUBLIC_AGE_INTERVAL_DOMINANCE_V1'
need=core.P.need

def note_base(original,reason='EXACT_PARENT_SCOPE'):
    return dict(schema=SCHEMA,parent=PARENT,original_chosen=original,chosen=original,changed=False,applied=False,reason=reason,
        calculation=None,public_member_updates=0,public_point_lookups=0,public_steps=0,
        extra_F=0,extra_B=0,extra_random_draws=0,queried_environment_transitions=0,unselected_G='NOT_MEASURED')

def choose(public,obs,normal,data,t):
    need(not any(hasattr(public,k) for k in ('env','root','snapshot','future','reward','private_state','dev_id','baseline_table','required_wins')),'PUBLIC_COST_PERMISSION')
    original=int(data['chosen']);note=note_base(original);cs=data['candidates'];L=public.layout
    need(isinstance(t,(int,np.integer)) and not isinstance(t,bool) and 0<=t<L.horizon,'ACTUAL_NATIVE_TIME')
    if public.alias not in core.P.CONFIG or data['merge'] or not data['two_choice'] or len(cs)!=2 or any(c['point'] is None for c in cs):return original,note
    native=importlib.import_module('frozen_rial_v12.native' if hasattr(L,'env_actions') else 'frozen_v12.native')
    for c in cs:
        norm,_,_=native.check(np.asarray(obs[c['receiver']],np.float32),c['point'],L,c['slot'])
        need(norm==c['norm'] and norm<=1.,'ACTUAL_LEGAL_RESPONSE')
    physical=[np.asarray(obs[a],np.float32)[:L.physical] for a in public.agents]
    actions=[[int(c['actions'][a][0]) for a in public.agents] for c in cs]
    chosen,calculation=core.choose(public.alias,physical,actions,original,int(t),L.horizon)
    note.update(chosen=chosen,changed=chosen!=original,applied=calculation['applied'],reason=calculation['reason'],calculation=calculation)
    for key in ('public_member_updates','public_point_lookups','public_steps'):note[key]=sum(c[key] for c in calculation['costs'] or [])
    return chosen,note

def install(system):
    ms=parent.install(system);methods=ms['methods']
    if not hasattr(methods,'_clearance_choice_previous_execute'):
        previous=methods.execute;methods._clearance_choice_previous_execute=previous
        def execute(public,obs,seeds,method,reference=False,t=0):
            if getattr(public,'active_algorithm',None)!=PROPOSAL:return previous(public,obs,seeds,method,reference=reference,t=t)
            need(method=='V12' and not reference,'NATIVE_CLEARANCE_METHOD');public.active_algorithm=PARENT
            try:
                actions,data=previous(public,obs,seeds,method,reference=reference,t=t);began=time.perf_counter()
                if data['trigger']:
                    chosen,note=choose(public,obs,data['normal_actions'],data,t)
                    if note['changed']:
                        from frozen_rial_v12.runtime import equal
                        c=data['candidates'][chosen];r=c['receiver'];normal=data['normal_actions']
                        data.update(chosen=chosen,receiver=r,normal_receiver_input=obs[r],sent=int(c['point'] is not None and c['norm']>0),
                            env_changed=int(normal[r][0]!=c['actions'][r][0]),full_changed=int(not equal(data['normal_signature'],c['signature']['response'])))
                        actions=c['actions']
                    public.meter.add('clearance_choice_decisions');public.meter.add('clearance_choice_changes',int(note['changed']))
                    for key in ('public_member_updates','public_point_lookups','public_steps'):public.meter.add('clearance_choice_'+key,note[key])
                else:note=note_base(data.get('chosen'),'CLOSED_EXACT_PARENT')
                note['actual_t']=int(t);data[FIELD]=note;public.meter.add('clearance_choice_inclusive_seconds',time.perf_counter()-began)
                need(sum(c['iterations'] for c in data['candidates'])==(20 if data['trigger'] else 0),'UNCHANGED_PRIMARY20')
                return actions,data
            finally:public.active_algorithm=PROPOSAL
        methods.execute=execute
    episode=ms['episode'];episode.execute=methods.execute
    need(episode.run_episode.__globals__['execute'] is methods.execute,'ACTUAL_CLEARANCE_NATIVE_DISPATCH')
    if not hasattr(episode,'_clearance_choice_previous_compact'):
        previous_compact=episode.compact_step;episode._clearance_choice_previous_compact=previous_compact
        def compact(public,obs,cache,actions,data,*args,**kwargs):
            active=getattr(public,'active_algorithm',None)
            if active!=PROPOSAL:return previous_compact(public,obs,cache,actions,data,*args,**kwargs)
            public.active_algorithm=PARENT
            try:row=previous_compact(public,obs,cache,actions,data,*args,**kwargs)
            finally:public.active_algorithm=active
            row[FIELD]=data[FIELD];return row
        episode.compact_step=compact
    return ms
