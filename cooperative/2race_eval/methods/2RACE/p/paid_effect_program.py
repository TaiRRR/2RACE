import importlib,time
import numpy as np
import bounded_age_candidate as parent
import paid_effect_choice as choice
from anchor_evidence import equal
PROPOSAL='UNREGISTERED_PAID_EFFECT_COST_CONSISTENCY'
PARENT=parent.PROPOSAL
FIELD='paid_effect_cost_consistency'
SCOPE='_paid_effect_cost_scope'
SCHEMA=choice.SCHEMA
need=parent.need

def note_base(original,t,reason):
    return dict(schema=SCHEMA,parent=PARENT,actual_t=int(t),original=original,chosen=original,changed=False,
        eligible=False,reason=reason,calculation=None,parent_final=None,extra_F=0,extra_B=0,extra_PGD=0,
        extra_random_draws=0,unselected_G='NOT_MEASURED')

def select(public,obs,data,t):
    original=int(data['chosen']);cs=data['candidates'];note=note_base(original,t,'PRESERVE_PARENT_PAIR_SCOPE')
    if data['merge'] or not data['two_choice'] or len(cs)!=2 or any(c['point'] is None for c in cs):return original,note
    model=data[parent.parent.FIELD].get('supply',{}).get('model',{})
    if not model.get('applied') or not model.get('choice'):
        note['reason']='NO_PAID_MODEL_EXACT_PARENT';return original,note
    need(model['actual_t']==t and model['horizon']==min(3,public.layout.horizon-t-1),'SAME_CURRENT_FINITE_PAID_MODEL')
    support=getattr(public,parent.MEMORY)
    need(support.observed and support.next_t==t,'OBSERVED_CURRENT_HISTORY_BEFORE_FINAL_ACTION')
    bounds=[]
    for values in support.supports:
        ages=[s[2] for s in values if s is not None]
        bounds.append(None if not ages else [min(ages),max(ages)])
    need(equal(bounds,model['choice']['public_age_bounds']),'EXACT_EXISTING_PUBLIC_AGE_VARIABLES')
    native=importlib.import_module('frozen_rial_v12.native')
    for c in cs:
        norm,_,_=native.check(np.asarray(obs[c['receiver']],np.float32),c['point'],public.layout,c['slot'])
        need(norm==c['norm'] and norm<=1,'EXISTING_ACTUAL_LEGAL_RESPONSE')
    states,reason=choice.T.P.decode(public.alias,[np.asarray(obs[a],np.float32)[:public.layout.physical] for a in public.agents])
    need(states is not None,'PAID_APPLIED_MODEL_REQUIRES_UNAMBIGUOUS_PUBLIC_STATE')
    joints=[[native.joint_index(c['actions'][a],public.layout) for a in public.agents] for c in cs]
    chosen,calculation=choice.choose(public.alias,states,joints,model['programs'],model['choice']['costs'],bounds,original)
    note.update(chosen=chosen,changed=chosen!=original,eligible=True,calculation=calculation,reason=calculation['reason'])
    return chosen,note

def install(system):
    ms=parent.install(system);prefix='frozen_v12' if system=='OBS' else 'frozen_rial_v12';pair=importlib.import_module(prefix+'.request_coverage')
    if not hasattr(pair,'_paid_effect_previous_pair'):
        previous_pair=pair.pair_step;pair._paid_effect_previous_pair=previous_pair
        def pair_call(public,obs,normal,q,normal_sig,data,seeds,t,policy):
            state=getattr(public,SCOPE,None)
            if state is None:return previous_pair(public,obs,normal,q,normal_sig,data,seeds,t,policy)
            need(state['calls']==0 and system=='RIAL' and public.alias in choice.T.P.CONFIG,'ONE_ACTUAL_TRAFFIC_PAIR');state['calls']+=1
            actions,result=previous_pair(public,obs,normal,q,normal_sig,data,seeds,t,policy)
            chosen,note=select(public,obs,result,t)
            if note['changed']:
                note['parent_final']={k:result[k] for k in ('chosen','receiver','sent','env_changed','full_changed')}
                note['parent_response']=result['candidates'][result['chosen']]['signature']['response']
                c=result['candidates'][chosen];r=c['receiver']
                result.update(chosen=chosen,receiver=r,normal_receiver_input=obs[r],sent=int(c['point'] is not None and c['norm']>0),
                    env_changed=int(normal[r][0]!=c['actions'][r][0]),full_changed=int(not equal(normal_sig,c['signature']['response'])))
                actions=c['actions']
            result[FIELD]=note;return actions,result
        pair.pair_step=pair_call
    methods=ms['methods'];episode=ms['episode']
    if not hasattr(methods,'_paid_effect_previous_execute'):
        previous=methods.execute;methods._paid_effect_previous_execute=previous
        def execute(public,obs,seeds,method,reference=False,t=0):
            if getattr(public,'active_algorithm',None)!=PROPOSAL:return previous(public,obs,seeds,method,reference=reference,t=t)
            need(method=='V12' and not reference and isinstance(t,(int,np.integer)) and not isinstance(t,bool) and 0<=t<public.layout.horizon,'ORIGINAL_METHOD_TIME')
            need(not hasattr(public,SCOPE),'NONREENTRANT_CURRENT_PAIR')
            active=system=='RIAL' and public.alias in choice.T.P.CONFIG;state=dict(calls=0);began=time.perf_counter()
            if active:setattr(public,SCOPE,state)
            public.active_algorithm=PARENT
            try:
                actions,data=previous(public,obs,seeds,method,reference=reference,t=t)
                if active:need(state['calls']==int(data['trigger']),'REAL_NATIVE_PAIR_DISPATCH')
                note=data.setdefault(FIELD,note_base(data.get('chosen'),t,'CLOSED_EXACT_PARENT' if active else 'NONTRAFFIC_EXACT_PARENT'))
                public.meter.add('paid_effect_eligible',int(note['eligible']));public.meter.add('paid_effect_changes',int(note['changed']))
                if note['calculation'] is not None:
                    public.meter.add('paid_effect_program_comparisons',note['calculation']['program_effect_comparisons'])
                    public.meter.add('paid_effect_age_comparisons',note['calculation']['affine_member_comparisons'])
                public.meter.add('paid_effect_inclusive_seconds',time.perf_counter()-began)
                need(sum(c['iterations'] for c in data['candidates'])==(20 if data['trigger'] else 0),'UNCHANGED_PRIMARY20')
                return actions,data
            finally:
                if active:delattr(public,SCOPE)
                public.active_algorithm=PROPOSAL
        methods.execute=execute
    episode.execute=methods.execute
    need(episode.run_episode.__globals__['execute'] is methods.execute,'NATIVE_EPISODE_DISPATCH')
    if not hasattr(episode,'_paid_effect_previous_compact'):
        previous_compact=episode.compact_step;episode._paid_effect_previous_compact=previous_compact
        def compact(public,obs,cache,actions,data,*args,**kwargs):
            if getattr(public,'active_algorithm',None)!=PROPOSAL:return previous_compact(public,obs,cache,actions,data,*args,**kwargs)
            public.active_algorithm=PARENT
            try:row=previous_compact(public,obs,cache,actions,data,*args,**kwargs)
            finally:public.active_algorithm=PROPOSAL
            row[FIELD]=data[FIELD];return row
        episode.compact_step=compact
    return ms
