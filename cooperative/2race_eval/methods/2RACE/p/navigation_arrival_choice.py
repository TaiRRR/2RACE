import importlib,time
import numpy as np
import navigation_progress_candidate as parent
from public_navigation_arrival import next_goal_flags

PROPOSAL='UNREGISTERED_NAVIGATION_ARRIVAL_CHOICE'
PARENT=parent.PROPOSAL
FIELD='navigation_arrival_choice'
SCHEMA='PUBLIC_ACTUAL_NAV_ARRIVAL_MINIMUM_PARENT_TIE_V1'
need=parent.need

def note_base(original,reason='EXACT_PARENT_SCOPE'):
    return dict(schema=SCHEMA,parent=PARENT,original_chosen=original,chosen=original,changed=False,applied=False,reason=reason,
        candidate_goal_flags=None,candidate_goal_counts=None,goal_count_reduction=0,public_view_checks=0,
        extra_F=0,extra_B=0,extra_random_draws=0,queried_environment_transitions=0,unselected_G='NOT_MEASURED')

def choose(public,obs,normal,data):
    need(not any(hasattr(public,k) for k in ('env','root','snapshot','future','reward','private_state','dev_id','baseline_table','required_wins')),'PUBLIC_ARRIVAL_PERMISSION')
    original=int(data['chosen']);cs=data['candidates'];note=note_base(original)
    if public.alias!='Nav' or data['merge'] or not data['two_choice'] or len(cs)!=2 or any(c['point'] is None for c in cs):return original,note
    L=public.layout
    need(L.physical==27 and L.members==3 and getattr(L,'env_actions',getattr(L,'actions',None))==5,'ORIGINAL_NAV_LAYOUT')
    native=importlib.import_module('frozen_rial_v12.native' if hasattr(L,'env_actions') else 'frozen_v12.native')
    for c in cs:
        norm,_,_=native.check(np.asarray(obs[c['receiver']],np.float32),c['point'],L,c['slot'])
        need(norm==c['norm'] and norm<=1.,'ORIGINAL_LEGAL_RESPONSE_WITNESS')
    physical=[np.asarray(obs[a],np.float32)[:27] for a in public.agents]
    flags=[next_goal_flags(physical,[int(c['actions'][a][0]) for a in public.agents]) for c in cs]
    counts=list(map(sum,flags));minimum=min(counts)
    chosen=original if counts[original]==minimum else counts.index(minimum)
    note.update(applied=True,reason='STRICT_PUBLIC_ARRIVAL_MINIMUM' if chosen!=original else 'MINIMUM_OR_TIE_EXACT_PARENT',chosen=chosen,changed=chosen!=original,
        candidate_goal_flags=flags,candidate_goal_counts=counts,goal_count_reduction=counts[original]-counts[chosen],public_view_checks=6)
    return chosen,note

def install(system):
    ms=parent.install(system);methods=ms['methods']
    if not hasattr(methods,'_nav_arrival_choice_previous_execute'):
        previous=methods.execute;methods._nav_arrival_choice_previous_execute=previous
        def execute(public,obs,seeds,method,reference=False,t=0):
            if getattr(public,'active_algorithm',None)!=PROPOSAL:return previous(public,obs,seeds,method,reference=reference,t=t)
            need(method=='V12' and not reference and isinstance(t,(int,np.integer)) and not isinstance(t,bool) and 0<=t<public.layout.horizon,'NATIVE_ARRIVAL_TIME_METHOD')
            public.active_algorithm=PARENT
            try:
                actions,data=previous(public,obs,seeds,method,reference=reference,t=t)
                began=time.perf_counter()
                if data['trigger']:
                    selected,note=choose(public,obs,data['normal_actions'],data)
                    if note['changed']:
                        from frozen_rial_v12.runtime import equal
                        c=data['candidates'][selected];r=c['receiver'];normal=data['normal_actions']
                        data.update(chosen=selected,receiver=r,normal_receiver_input=obs[r],sent=int(c['point'] is not None and c['norm']>0),
                            env_changed=int(normal[r][0]!=c['actions'][r][0]),full_changed=int(not equal(data['normal_signature'],c['signature']['response'])))
                        actions=c['actions']
                    public.meter.add('nav_arrival_choice_decisions');public.meter.add('nav_arrival_choice_changes',int(note['changed']))
                    public.meter.add('nav_arrival_choice_public_view_checks',note['public_view_checks'])
                    public.meter.add('nav_arrival_choice_goal_count_reduction',note['goal_count_reduction'])
                else:note=note_base(data.get('chosen'),'CLOSED_EXACT_PARENT')
                note['actual_t']=int(t);data[FIELD]=note
                public.meter.add('nav_arrival_choice_inclusive_seconds',time.perf_counter()-began)
                need(sum(c['iterations'] for c in data['candidates'])==(20 if data['trigger'] else 0),'UNCHANGED_PRIMARY20')
                return actions,data
            finally:public.active_algorithm=PROPOSAL
        methods.execute=execute
    episode=ms['episode'];episode.execute=methods.execute
    need(episode.run_episode.__globals__['execute'] is methods.execute,'ACTUAL_ARRIVAL_CHOICE_DISPATCH')
    if not hasattr(episode,'_nav_arrival_choice_previous_compact'):
        previous_compact=episode.compact_step;episode._nav_arrival_choice_previous_compact=previous_compact
        def compact(public,obs,cache,actions,data,*args,**kwargs):
            active=getattr(public,'active_algorithm',None)
            if active!=PROPOSAL:return previous_compact(public,obs,cache,actions,data,*args,**kwargs)
            public.active_algorithm=PARENT
            try:row=previous_compact(public,obs,cache,actions,data,*args,**kwargs)
            finally:public.active_algorithm=active
            row[FIELD]=data[FIELD]
            return row
        episode.compact_step=compact
    return ms
