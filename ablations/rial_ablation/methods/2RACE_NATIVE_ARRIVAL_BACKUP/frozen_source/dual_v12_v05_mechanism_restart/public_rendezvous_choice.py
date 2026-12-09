import importlib,time
import numpy as np
import navigation_arrival_candidate as parent
import public_rendezvous_requests as core
PROPOSAL='UNREGISTERED_PUBLIC_RENDEZVOUS_CHOICE'
PARENT=parent.PROPOSAL
FIELD='public_rendezvous_choice'
SCHEMA='PUBLIC_ACTUAL_TRAFFIC_MEETING_GAP_PARENT_TIE_V1'
need=core.need
def note_base(original,reason='EXACT_PARENT_SCOPE'):
    return dict(schema=SCHEMA,parent=PARENT,original_chosen=original,chosen=original,changed=False,applied=False,reason=reason,
        pair=None,candidate_timing=None,candidate_keys=None,current_collisions=None,route_cell_comparisons=0,public_view_checks=0,
        extra_F=0,extra_B=0,extra_random_draws=0,queried_environment_transitions=0,unselected_G='NOT_MEASURED')
def choose(public,obs,normal,data,t):
    need(not any(hasattr(public,k) for k in ('env','root','snapshot','future','reward','private_state','dev_id','baseline_table','required_wins')),'PUBLIC_TIMING_PERMISSION')
    original=int(data['chosen']);note=note_base(original);cs=data['candidates'];L=public.layout
    need(isinstance(t,(int,np.integer)) and not isinstance(t,bool) and 0<=t<L.horizon,'ACTUAL_NATIVE_PUBLIC_TIME')
    if public.alias not in core.P.CONFIG or data['merge'] or not data['two_choice'] or len(cs)!=2 or any(c['point'] is None for c in cs):return original,note
    physical=[np.asarray(obs[a],np.float32)[:L.physical] for a in public.agents]
    decoded,why=core.P.decode(public.alias,physical);note['decode_status']=why
    if decoded is None:return original,dict(note,reason='AMBIGUOUS_PUBLIC_EXACT_PARENT')
    native=importlib.import_module('frozen_rial_v12.native' if hasattr(L,'env_actions') else 'frozen_v12.native')
    for c in cs:
        norm,_,_=native.check(np.asarray(obs[c['receiver']],np.float32),c['point'],L,c['slot'])
        need(norm==c['norm'] and norm<=1.,'ORIGINAL_LEGAL_RESPONSE_WITNESS')
    actions=[[int(c['actions'][a][0]) for a in public.agents] for c in cs]
    current=[core.P.conflicts(core.P.next_points(public.alias,decoded,a)) for a in actions]
    note.update(current_collisions=current,public_view_checks=L.members)
    if current[0]!=current[1]:return original,dict(note,reason='PRESERVE_PARENT_STRICT_CURRENT_COLLISIONS')
    pair,checks=core.meeting_pair(public.alias,decoded,L.horizon-int(t));note.update(pair=pair,route_cell_comparisons=checks)
    if pair is None:return original,dict(note,reason='NO_PUBLIC_FUTURE_COMMON_POINT_PARENT')
    scored=[core.score(pair,a) for a in actions];keys=[v[0] for v in scored];best=max(keys)
    chosen=original if keys[original]==best else keys.index(best)
    note.update(applied=True,chosen=chosen,changed=chosen!=original,candidate_keys=[list(v) for v in keys],candidate_timing=[v[1] for v in scored],
        reason='STRICT_REAL_RESPONSE_MEETING_PROGRESS' if chosen!=original else 'MEETING_PROGRESS_TIE_EXACT_PARENT')
    return chosen,note
def install(system):
    ms=parent.install(system);methods=ms['methods']
    if not hasattr(methods,'_rendezvous_choice_previous_execute'):
        previous=methods.execute;methods._rendezvous_choice_previous_execute=previous
        def execute(public,obs,seeds,method,reference=False,t=0):
            if getattr(public,'active_algorithm',None)!=PROPOSAL:return previous(public,obs,seeds,method,reference=reference,t=t)
            need(method=='V12' and not reference,'NATIVE_PUBLIC_TIMING_METHOD');public.active_algorithm=PARENT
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
                    for key,value in (('decisions',1),('changes',int(note['changed'])),('public_view_checks',note['public_view_checks']),('route_cell_comparisons',note['route_cell_comparisons'])):public.meter.add('rendezvous_choice_'+key,value)
                else:note=note_base(data.get('chosen'),'CLOSED_EXACT_PARENT')
                note['actual_t']=int(t);data[FIELD]=note;public.meter.add('rendezvous_choice_inclusive_seconds',time.perf_counter()-began)
                need(sum(c['iterations'] for c in data['candidates'])==(20 if data['trigger'] else 0),'UNCHANGED_PRIMARY20')
                return actions,data
            finally:public.active_algorithm=PROPOSAL
        methods.execute=execute
    episode=ms['episode'];episode.execute=methods.execute
    need(episode.run_episode.__globals__['execute'] is methods.execute,'ACTUAL_RENDEZVOUS_CHOICE_DISPATCH')
    if not hasattr(episode,'_rendezvous_choice_previous_compact'):
        previous_compact=episode.compact_step;episode._rendezvous_choice_previous_compact=previous_compact
        def compact(public,obs,cache,actions,data,*args,**kwargs):
            active=getattr(public,'active_algorithm',None)
            if active!=PROPOSAL:return previous_compact(public,obs,cache,actions,data,*args,**kwargs)
            public.active_algorithm=PARENT
            try:row=previous_compact(public,obs,cache,actions,data,*args,**kwargs)
            finally:public.active_algorithm=active
            row[FIELD]=data[FIELD];return row
        episode.compact_step=compact
    return ms
