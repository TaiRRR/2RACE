import importlib,time
import numpy as np
import paid_effect_candidate as parent
import first_response_dominance_candidate as nav
import nav_native_backup_choice as choice
from anchor_evidence import equal
PROPOSAL='UNREGISTERED_NATIVE_ARRIVAL_BACKUP'
PARENT=parent.PROPOSAL
FIELD='native_arrival_backup_choice'
SCOPE='_native_arrival_backup_scope'
SCHEMA=choice.value.SCHEMA
need=parent.need
def note_base(original,t,reason):
    return dict(schema=SCHEMA,parent=PARENT,actual_t=int(t),original=original,chosen=original,changed=False,
        eligible=False,reason=reason,calculation=None,parent_final=None,extra_F=0,extra_B=0,extra_PGD=0,
        extra_random_draws=0,unselected_G='NOT_MEASURED')
def select(public,obs,data,t,support,q):
    chosen,note=choice.choose(public,obs,data,int(t),support,q)
    return chosen,dict(note,parent=PARENT,actual_t=int(t),parent_final=None,extra_random_draws=0)

def install(system):
    ms=parent.install(system);prefix='frozen_v12' if system=='OBS' else 'frozen_rial_v12';pair=importlib.import_module(prefix+'.request_coverage')
    if not hasattr(pair,'_nav_backup_previous_pair'):
        previous_pair=pair.pair_step;pair._nav_backup_previous_pair=previous_pair
        def pair_call(public,obs,normal,q,normal_sig,data,seeds,t,policy):
            state=getattr(public,SCOPE,None)
            if state is None:return previous_pair(public,obs,normal,q,normal_sig,data,seeds,t,policy)
            need(state['calls']==0 and public.alias=='Nav','ONE_ACTUAL_NAV_PAIR');state['calls']+=1
            actions,result=previous_pair(public,obs,normal,q,normal_sig,data,seeds,t,policy)
            support=getattr(public,nav.SCOPE)['support'];need(support.observed and support.next_t==t,'CURRENT_PARENT_PUBLIC_SUPPORT_BEFORE_ACTUAL_ADVANCE')
            chosen,note=select(public,obs,result,t,support,q)
            if note['changed']:
                note['parent_final']={k:result[k] for k in ('chosen','receiver','sent','env_changed','full_changed')}
                note['parent_response']=result['candidates'][result['chosen']]['signature']['response']
                c=result['candidates'][chosen];r=c['receiver']
                result.update(chosen=chosen,receiver=r,normal_receiver_input=obs[r],sent=int(c['point'] is not None and c['norm']>0),
                    env_changed=int(normal[r][0]!=c['actions'][r][0]),full_changed=int(not equal(normal_sig,c['signature']['response'])))
                actions=c['actions']
            result[FIELD]=note
            return actions,result
        pair.pair_step=pair_call
    methods=ms['methods'];episode=ms['episode']
    if not hasattr(methods,'_nav_backup_previous_execute'):
        previous=methods.execute;methods._nav_backup_previous_execute=previous
        def execute(public,obs,seeds,method,reference=False,t=0):
            if getattr(public,'active_algorithm',None)!=PROPOSAL:return previous(public,obs,seeds,method,reference=reference,t=t)
            need(method=='V12' and not reference and isinstance(t,(int,np.integer)) and not isinstance(t,bool) and 0<=t<public.layout.horizon,'ORIGINAL_METHOD_TIME')
            need(not hasattr(public,SCOPE),'NONREENTRANT_CURRENT_PAIR');active=public.alias=='Nav';state=dict(calls=0);began=time.perf_counter()
            if active:setattr(public,SCOPE,state)
            public.active_algorithm=PARENT
            try:
                actions,data=previous(public,obs,seeds,method,reference=reference,t=t)
                if active:need(state['calls']==int(data['trigger']),'REAL_NATIVE_PAIR_DISPATCH')
                note=data.setdefault(FIELD,note_base(data.get('chosen'),t,'CLOSED_EXACT_PARENT' if active else 'NONNAV_EXACT_PARENT'))
                public.meter.add('nav_backup_eligible',int(note['eligible']));public.meter.add('nav_backup_changes',int(note['changed']))
                if note['calculation'] is not None:
                    public.meter.add('nav_backup_scored_worlds',note['calculation']['worlds'])
                if note.get('world_summary') is not None:
                    for k,v in note['world_summary'].items():
                        if isinstance(v,int):public.meter.add('nav_backup_'+k,v)
                public.meter.add('nav_backup_inclusive_seconds',time.perf_counter()-began)
                need(sum(c['iterations'] for c in data['candidates'])==(20 if data['trigger'] else 0),'UNCHANGED_PRIMARY20')
                return actions,data
            finally:
                if active:delattr(public,SCOPE)
                public.active_algorithm=PROPOSAL
        methods.execute=execute
    episode.execute=methods.execute
    need(episode.run_episode.__globals__['execute'] is methods.execute,'NATIVE_EPISODE_DISPATCH')
    if not hasattr(episode,'_nav_backup_previous_compact'):
        previous_compact=episode.compact_step;episode._nav_backup_previous_compact=previous_compact
        def compact(public,obs,cache,actions,data,*args,**kwargs):
            if getattr(public,'active_algorithm',None)!=PROPOSAL:return previous_compact(public,obs,cache,actions,data,*args,**kwargs)
            public.active_algorithm=PARENT
            try:row=previous_compact(public,obs,cache,actions,data,*args,**kwargs)
            finally:public.active_algorithm=PROPOSAL
            row[FIELD]=data[FIELD];return row
        episode.compact_step=compact
    return ms
