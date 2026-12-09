import copy,importlib,time
import numpy as np
import torch
import cold_live_logit_spread_margin as parent
import public_navigation_visibility_requests as core
import public_navigation_belief as belief

PROPOSAL='UNREGISTERED_NAVIGATION_VISIBILITY_PRIORITY'
PARENT=parent.PROPOSAL
FIELD='navigation_visibility_priority'
SCHEMA='PUBLIC_NAV_ACTIVE_GOAL_VISIBILITY_REQUEST_PRIORITY_V1'
SCOPE='_navigation_visibility_priority_scope'
MEMORY='_nav_visibility_public_support'
INHERITED=('cold_nearest_target_margin','cold_global_nearest_margin','cold_live_logit_spread_margin')
identity=lambda r:tuple(int(r[k]) for k in ('receiver_index','target','slot'))
ordered=lambda rows:sorted((r for r in rows if r['locally_eligible']),key=lambda r:(-r['normal_regret'],r['distance'],*identity(r)))
def need(value,message):
    if not value:raise ValueError(message)

def install(system):
    need(system in ('OBS','RIAL'),'ACTIVE_POOL_SYSTEM');ms=parent.install(system)
    prefix='frozen_v12' if system=='OBS' else 'frozen_rial_v12';pair=importlib.import_module(prefix+'.request_coverage');geom=importlib.import_module(prefix+'.boundary_geometry')
    if not hasattr(pair,'_nav_visibility_previous_geometry'):
        original=pair.select_geometry;pair._nav_visibility_previous_geometry=original
        def geometry(public,obs,q,*args,**kwargs):
            state=getattr(public,SCOPE,None)
            if state is None:return original(public,obs,q,*args,**kwargs)
            need(state['geometry_calls']==0 and kwargs.get('return_direction') and kwargs.get('direction_count')==2,'ONE_ORIGINAL_ACTIVE_POOL_GEOMETRY')
            state['geometry_calls']+=1;L=public.layout;navigation=public.alias=='Nav';captured={};previous=geom.geometry_row
            def capture(ri,target,gap,gradient,layout):
                row=previous(ri,target,gap,gradient,layout);clock=time.perf_counter()
                if row['locally_eligible']:
                    slot=row['slot'];part=gradient[L.physical+slot*L.message:L.physical+(slot+1)*L.message]
                    need(gradient.dtype==torch.float32 and gradient.shape==(L.width,) and torch.isfinite(part).all(),'ORIGINAL_PAID_ELIGIBLE_SLOT_GRADIENT')
                    captured[ri,target,slot]=part.detach().clone();public.meter.add('nav_visibility_paid_gradient_copies')
                public.meter.add('nav_visibility_capture_seconds',time.perf_counter()-clock);return row
            if navigation:geom.geometry_row=capture
            try:requests,rows,directions=original(public,obs,q,*args,**kwargs)
            finally:
                if navigation:geom.geometry_row=previous
            clock=time.perf_counter();pool=ordered(rows)
            need([identity(r) for r in requests]==[identity(r) for r in pool[:2]],'ORIGINAL_R31_POOL_ORDER')
            progress=None
            if navigation:
                need(L.physical==27 and L.members==3 and getattr(L,'env_actions',getattr(L,'actions',None))==5,'ORIGINAL_NAV_LAYOUT')
                physical=[np.asarray(obs[r],np.float32)[:27] for r in public.agents]
                normal_actions=[int(np.argmax(v))%5 for v in q]
                prioritized,progress=core.prioritize(pool,state['support'],physical,normal_actions)
                chosen=prioritized[:2];reason='NAV_STRICT_GOAL_VISIBILITY_PRIORITY' if progress['priority_requests'] else 'NO_VISIBILITY_LOCAL_SUPPLY_EXACT_PARENT'
                public.meter.add('nav_visibility_public_view_checks',len(physical))
                public.meter.add('nav_visibility_score_member_states',progress['evaluated_member_states'])
                public.meter.add('nav_visibility_scored_action_groups',progress['scored_action_groups'])
            else:chosen=list(requests);reason='NONNAV_EXACT_PARENT'
            new_directions=[];gradients=[]
            old={identity(r):d for r,d in zip(requests,directions)}
            for row in chosen:
                if not navigation:
                    new_directions.append(old[identity(row)]);continue
                part=captured[identity(row)];norm=torch.linalg.vector_norm(part,ord=2)
                need(float(norm)==row['gradient_L2'],'SAME_ORIGINAL_ELIGIBLE_GRADIENT_NORM')
                direction=(-part/norm).detach().clone().unsqueeze(0)
                if identity(row) in old:
                    need(torch.equal(direction,old[identity(row)]),'UNCHANGED_RECIPE_EXACT_PARENT_DIRECTION');direction=old[identity(row)]
                new_directions.append(direction);gradients.append(part.cpu().numpy().copy())
            changed=[identity(r) for r in chosen]!=[identity(r) for r in requests]
            if changed:
                scope=public._global_scope_note;public._global_scope_note=dict(scope,extra_requests=sum(not r['original_receiver_qualified'] for r in chosen))
            note=dict(schema=SCHEMA,parent=PARENT,actual_t=state['t'],navigation=navigation,progress=progress,reason=reason,
                original_requests=copy.deepcopy(requests),selected_requests=copy.deepcopy(chosen),original_pool_size=len(pool),
                direction_gradients=gradients,paid_gradient_copies=len(captured),changed=changed,count_changed=len(chosen)!=len(requests),
                extra_F=0,extra_B=0,extra_random_draws=0,primary_total=20,
                priority_source='CURRENT_PUBLIC_HISTORY_SUPPORT_NORMAL_ENV_ACTION' if navigation else 'NOT_APPLICABLE',
                unconstructed_response='NOT_MEASURED',continuation_G='NOT_MEASURED')
            need(len(chosen)==len(requests) and (not changed or navigation),'ONLY_PRIORITY_NO_COUNT_CHANGE')
            need(bool(chosen)==bool(requests),'COLD_BOUNDARY_UNCHANGED')
            state['note']=note;public.meter.add('nav_visibility_decisions');public.meter.add('nav_visibility_request_changes',int(changed))
            public.meter.add('nav_visibility_count_changes',int(len(chosen)!=len(requests)))
            public.meter.add('nav_visibility_priority_seconds',time.perf_counter()-clock)
            return chosen,rows,new_directions
        pair.select_geometry=geometry
    methods=ms['methods']
    if not hasattr(methods,'_nav_visibility_previous_execute'):
        parent_execute=methods.execute;methods._nav_visibility_previous_execute=parent_execute
        def execute(public,obs,seeds,method,reference=False,t=0):
            if getattr(public,'active_algorithm',None)!=PROPOSAL:return parent_execute(public,obs,seeds,method,reference=reference,t=t)
            need(method=='V12' and not reference and isinstance(t,(int,np.integer)) and not isinstance(t,bool)
                 and 0<=t<public.layout.horizon and not hasattr(public,SCOPE),'ACTIVE_POOL_NATIVE_TIME_SCOPE')
            need(not any(hasattr(public,k) for k in ('env','root','snapshot','future','reward','private_state','dev_id','baseline_table','required_wins')),'PUBLIC_ONLY_HISTORY_PERMISSION')
            began=time.perf_counter();support=None;observation=None;advance=None
            if public.alias=='Nav':
                L=public.layout
                need(L.physical==27 and L.members==3 and getattr(L,'env_actions',getattr(L,'actions',None))==5,'ORIGINAL_NAV_LAYOUT')
                if belief.tables.cache_info().currsize==0:
                    tick=time.perf_counter();belief.tables();public.meter.add('nav_visibility_table_build_seconds',time.perf_counter()-tick)
                    public.meter.add('nav_visibility_table_transition_entries',4500);public.meter.add('nav_visibility_table_observation_entries',900)
                if int(t)==0:support=belief.Support()
                else:
                    old=getattr(public,MEMORY,None)
                    need(old is not None and old.next_t==int(t) and not old.observed,'COMPLETE_PAST_PUBLIC_HISTORY')
                    support=copy.deepcopy(old)
                observation=support.observe([np.asarray(obs[a],np.float32)[:27] for a in public.agents],int(t))
                public.meter.add('nav_visibility_observation_comparisons',observation['observation_hypothesis_comparisons'])
            public.meter.add('nav_visibility_preparent_seconds',time.perf_counter()-began)
            state=dict(t=int(t),geometry_calls=0,note=None,support=support);setattr(public,SCOPE,state);public.active_algorithm=PARENT
            try:
                actions,data=parent_execute(public,obs,seeds,method,reference=reference,t=t)
                need(state['geometry_calls']==int(data['trigger']),'ONE_ORIGINAL_TRIGGER_GEOMETRY')
                data[FIELD]=state['note'] or dict(schema=SCHEMA,parent=PARENT,actual_t=int(t),navigation=public.alias=='Nav',
                    progress=None,reason='CLOSED_EXACT_PARENT',original_requests=[],selected_requests=[],original_pool_size=0,
                    direction_gradients=[],paid_gradient_copies=0,changed=False,count_changed=False,extra_F=0,extra_B=0,extra_random_draws=0,primary_total=0)
                tick=time.perf_counter()
                if support is not None:
                    advance=support.advance_delivered([int(actions[a][0]) for a in public.agents])
                    setattr(public,MEMORY,support)
                    public.meter.add('nav_visibility_observed_steps');public.meter.add('nav_visibility_propagated_member_states',advance['propagated_member_states'])
                data[FIELD]['observation']=observation;data[FIELD]['advance']=advance
                public.meter.add('nav_visibility_postparent_seconds',time.perf_counter()-tick)
                need(sum(c['iterations'] for c in data['candidates'])==(20 if data['trigger'] else 0),'ORIGINAL_TOTAL20')
                return actions,data
            finally:public.active_algorithm=PROPOSAL;delattr(public,SCOPE)
        methods.execute=execute
    episode=ms['episode'];episode.execute=methods.execute
    need(episode.run_episode.__globals__['execute'] is methods.execute,'ACTIVE_POOL_ACTUAL_EPISODE_DISPATCH')
    if not hasattr(episode,'_nav_visibility_previous_compact'):
        parent_compact=episode.compact_step;episode._nav_visibility_previous_compact=parent_compact
        def compact(public,obs,cache,actions,data,*args,**kwargs):
            row=parent_compact(public,obs,cache,actions,data,*args,**kwargs)
            if getattr(public,'active_algorithm',None)==PROPOSAL:
                for field in (*INHERITED,FIELD):
                    if field in data:row[field]=data[field]
                    for c,d in zip(row['candidates'],data['candidates']):
                        if field in d:c[field]=d[field]
            return row
        episode.compact_step=compact
    return ms
