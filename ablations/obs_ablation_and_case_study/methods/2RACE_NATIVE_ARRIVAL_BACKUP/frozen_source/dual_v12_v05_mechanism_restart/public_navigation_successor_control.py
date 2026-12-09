import copy,time
import numpy as np
import navigation_arrival_candidate as parent
import public_navigation_belief as core
import public_navigation_successor_choice as feedback
PROPOSAL='UNREGISTERED_PUBLIC_NAVIGATION_SUCCESSOR_CONTROL'
BASE_PARENT=parent.PROPOSAL
PARENT='R62_PUBLIC_NAVIGATION_MEMORY_CHOICE'
MEMORY_FIELD='public_navigation_memory_choice'
FIELD='public_navigation_successor_control'
SCHEMA='PUBLIC_NAV_HISTORY_SUPPORT_MAXIMIN_DISTANCE_PARENT_TIE_V1'
MEMORY='_public_navigation_support'
need=core.need
def choose(public,obs,data,support):
    original=int(data['chosen']);cs=data['candidates'];note=dict(original=original,chosen=original,changed=False,goal_counts=None,bounds=None,reason='EXACT_PARENT_SCOPE')
    if data['merge'] or not data['two_choice'] or len(cs)!=2 or any(c['point'] is None for c in cs):return original,note
    physical=[np.asarray(obs[a],np.float32)[:27] for a in public.agents]
    import importlib
    native=importlib.import_module('frozen_rial_v12.native' if hasattr(public.layout,'env_actions') else 'frozen_v12.native')
    for c in cs:
        norm,_,_=native.check(np.asarray(obs[c['receiver']],np.float32),c['point'],public.layout,c['slot'])
        need(norm==c['norm'] and norm<=1.,'REAL_EXISTING_LEGAL_RESPONSE')
    actions=[[int(c['actions'][a][0]) for a in public.agents] for c in cs]
    return core.choice(support,physical,actions,original)
def install(system):
    ms=parent.install(system);methods=ms['methods']
    if not hasattr(methods,'_nav_successor_previous_execute'):
        previous=methods.execute;methods._nav_successor_previous_execute=previous
        def execute(public,obs,seeds,method,reference=False,t=0):
            if getattr(public,'active_algorithm',None)!=PROPOSAL:return previous(public,obs,seeds,method,reference=reference,t=t)
            need(method=='V12' and not reference and isinstance(t,(int,np.integer)) and not isinstance(t,bool) and 0<=t<public.layout.horizon,'NATIVE_TIME_METHOD')
            need(not any(hasattr(public,k) for k in ('env','root','snapshot','future','reward','private_state','dev_id','baseline_table','required_wins')),'PUBLIC_HISTORY_PERMISSION')
            started=time.perf_counter();support=None;observation=None;advance=None;L=public.layout;nav=public.alias=='Nav'
            if nav:
                need(L.physical==27 and L.members==3 and getattr(L,'env_actions',getattr(L,'actions',None))==5,'ORIGINAL_NAV_LAYOUT')
                if core.tables.cache_info().currsize==0:
                    tick=time.perf_counter();core.tables();public.meter.add('nav_memory_table_build_seconds',time.perf_counter()-tick);public.meter.add('nav_memory_table_transition_entries',4500);public.meter.add('nav_memory_table_observation_entries',900)
                if int(t)==0:support=core.Support()
                else:
                    old=getattr(public,MEMORY,None);need(old is not None and old.next_t==int(t) and not old.observed,'COMPLETE_PUBLIC_HISTORY_NO_GAP')
                    support=copy.deepcopy(old)
                observation=support.observe([np.asarray(obs[a],np.float32)[:27] for a in public.agents],int(t))
                public.meter.add('nav_memory_observation_hypothesis_comparisons',observation['observation_hypothesis_comparisons'])
            public.meter.add('nav_memory_preparent_seconds',time.perf_counter()-started);public.active_algorithm=BASE_PARENT
            try:
                actions,data=previous(public,obs,seeds,method,reference=reference,t=t);tick=time.perf_counter()
                note=dict(original=data.get('chosen'),chosen=data.get('chosen'),changed=False,goal_counts=None,bounds=None,reason='NONNAV_EXACT_PARENT' if not nav else 'CLOSED_EXACT_PARENT')
                successor=None
                if nav:
                    if data['trigger']:
                        chosen,note=choose(public,obs,data,support)


                        reference=dict(data,chosen=chosen)
                        chosen,successor=feedback.choose(public,obs,reference,support,int(t))
                        public.meter.add('nav_successor_decisions')
                        public.meter.add('nav_successor_choice_changes',int(successor['changed']))
                        if chosen!=data['chosen']:
                            from frozen_rial_v12.runtime import equal
                            c=data['candidates'][chosen];r=c['receiver'];normal=data['normal_actions']
                            data.update(chosen=chosen,receiver=r,normal_receiver_input=obs[r],sent=int(c['point'] is not None and c['norm']>0),
                                env_changed=int(normal[r][0]!=c['actions'][r][0]),full_changed=int(not equal(data['normal_signature'],c['signature']['response'])))
                            actions=c['actions']
                    advance=support.advance_delivered([int(actions[a][0]) for a in public.agents])
                    public.meter.add('nav_memory_observed_steps');public.meter.add('nav_memory_propagated_member_states',advance['propagated_member_states'])
                    public.meter.add('nav_memory_candidate_support_evaluations',sum(v['evaluated_member_states'] for v in note['bounds']) if note['bounds'] is not None else 0)
                    public.meter.add('nav_memory_choice_changes',int(note['changed']));setattr(public,MEMORY,support)
                data[MEMORY_FIELD]=dict(schema=SCHEMA,parent=BASE_PARENT,actual_t=int(t),navigation=nav,observation=observation,choice=note,advance=advance,
                    extra_F=0,extra_B=0,extra_random_draws=0,environment_queries=0,full_belief_state=False,unselected_G='NOT_MEASURED')
                data[FIELD]=dict(schema=feedback.SCHEMA,parent=PARENT,actual_t=int(t),navigation=nav,choice=successor,
                    parent_choice=note['chosen'],final_choice=data.get('chosen'),environment_queries=0,virtual_inputs_delivered=False)
                public.meter.add('nav_memory_postparent_seconds',time.perf_counter()-tick)
                need(sum(c['iterations'] for c in data['candidates'])==(20 if data['trigger'] else 0),'ORIGINAL_PRIMARY20')
                return actions,data
            finally:public.active_algorithm=PROPOSAL
        methods.execute=execute
    episode=ms['episode'];episode.execute=methods.execute
    need(episode.run_episode.__globals__['execute'] is methods.execute,'ACTUAL_PUBLIC_HISTORY_DISPATCH')
    if not hasattr(episode,'_nav_successor_previous_compact'):
        previous_compact=episode.compact_step;episode._nav_successor_previous_compact=previous_compact
        def compact(public,obs,cache,actions,data,*args,**kwargs):
            active=getattr(public,'active_algorithm',None)
            if active!=PROPOSAL:return previous_compact(public,obs,cache,actions,data,*args,**kwargs)
            public.active_algorithm=BASE_PARENT
            try:row=previous_compact(public,obs,cache,actions,data,*args,**kwargs)
            finally:public.active_algorithm=active
            row[MEMORY_FIELD]=data[MEMORY_FIELD];row[FIELD]=data[FIELD];return row
        episode.compact_step=compact
    return ms
