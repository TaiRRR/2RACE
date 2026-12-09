import copy,time
import numpy as np
import response_diverse_candidate as parent
import public_traffic_age_support as age
import bounded_program_cost as bounded

PROPOSAL='UNREGISTERED_PUBLIC_AGE_BOUNDED_PROGRAM'
PARENT=parent.PROPOSAL
FIELD='public_age_bounded_program'
MEMORY='_public_age_bounded_memory'
SCHEMA='CAUSAL_PUBLIC_AGE_BOUNDED_PROGRAM_V1'
need=parent.need


def choose(old,bounds):
    interval=bounded.choose(old['costs'],bounds)
    new=copy.deepcopy(old)
    for d,b in zip(new['decisions'],interval['decisions']):
        need(d['branch_index']==b['branch_index'],'SAME_FINITE_PROGRAM_IDENTITY')
        d.update(model_lower_bound=b['lower'],model_upper_bound=b['upper'],strict_model_dominance=b['strict'])
    new.update(schema=SCHEMA,selected_index=interval['selected_index'],public_age_bounds=copy.deepcopy(bounds),
        original_unbounded_choice=old['selected_index'],original_unbounded_decisions=old['decisions'],
        declared_model_bound_not_true_return_bound=True)
    return new


def install(system):
    ms=parent.install(system);methods=ms['methods'];episode=ms['episode']
    if not hasattr(methods,'_bounded_age_previous_execute'):
        previous=methods.execute;methods._bounded_age_previous_execute=previous
        def execute(public,obs,seeds,method,reference=False,t=0):
            if getattr(public,'active_algorithm',None)!=PROPOSAL:
                return previous(public,obs,seeds,method,reference=reference,t=t)
            need(method=='V12' and not reference and type(t) in (int,np.int64,np.int32),'ACTUAL_PUBLIC_HISTORY_METHOD_TIME')
            need(not any(hasattr(public,k) for k in ('env','root','snapshot','future','reward','private_state','G','task_id','baseline_table')),'PUBLIC_ONLINE_ONLY')
            t=int(t);active=system=='RIAL' and public.alias in age.P.CONFIG
            note=dict(schema=SCHEMA,parent=PARENT,actual_t=t,active=active,model_comparisons=[],extra_F=0,extra_B=0,
                extra_PGD=0,extra_random_draws=0,complete_G='NOT_MEASURED')
            began=time.perf_counter();support=None
            if active:
                if t==0:
                    setattr(public,MEMORY,age.AgeSupport(public.alias))
                need(hasattr(public,MEMORY),'COMPLETE_CAUSAL_PUBLIC_PREFIX_REQUIRED')
                support=getattr(public,MEMORY)
                observation=support.observe([np.asarray(obs[a],np.float32)[:public.layout.physical] for a in public.agents],t)
                note['observation']=observation
                public.meter.add('bounded_age_public_comparisons',observation['support_comparisons'])
            original=parent.core.terminal.choose
            def bounded_choice(alias,programs,branches,at,horizon):
                need(active and alias==public.alias and at==t,'SAME_ACTUAL_PUBLIC_COST_ROOT')
                old=original(alias,programs,branches,at,horizon)
                new=choose(old,note['observation']['bounds'])
                note['model_comparisons'].append(dict(old=old['selected_index'],new=new['selected_index'],
                    choice_changed=old['selected_index']!=new['selected_index']))
                return new
            public.active_algorithm=PARENT
            if active:parent.core.terminal.choose=bounded_choice
            try:
                actions,data=previous(public,obs,seeds,method,reference=reference,t=t)
                need(len(note['model_comparisons'])<=1,'ONE_EXISTING_FINITE_PROGRAM_COMPARISON')
                if active:
                    count=support.advance([int(actions[a][0]) for a in public.agents],t)
                    note['public_propagations']=count;public.meter.add('bounded_age_public_propagations',count)
                data[FIELD]=note
                public.meter.add('bounded_age_choice_changes',sum(n['choice_changed'] for n in note['model_comparisons']))
                public.meter.add('bounded_age_inclusive_seconds',time.perf_counter()-began)
                return actions,data
            finally:
                if active:parent.core.terminal.choose=original
                public.active_algorithm=PROPOSAL
        methods.execute=execute
    episode.execute=methods.execute
    need(episode.run_episode.__globals__['execute'] is methods.execute,'NATIVE_EPISODE_DISPATCH')
    if not hasattr(episode,'_bounded_age_previous_compact'):
        previous_compact=episode.compact_step;episode._bounded_age_previous_compact=previous_compact
        def compact(public,obs,cache,actions,data,*args,**kwargs):
            if getattr(public,'active_algorithm',None)!=PROPOSAL:
                return previous_compact(public,obs,cache,actions,data,*args,**kwargs)
            public.active_algorithm=PARENT
            try:row=previous_compact(public,obs,cache,actions,data,*args,**kwargs)
            finally:public.active_algorithm=PROPOSAL
            row[FIELD]=data[FIELD]
            return row
        episode.compact_step=compact
    return ms
