import copy,importlib,time
import numpy as np
import torch
import cold_live_logit_spread_margin as parent
import active_warm_request_core as core

PROPOSAL='R55_ACTIVE_WARM_REQUEST_POOL'
PARENT=parent.PROPOSAL
FIELD='active_warm_request_pool'
SCHEMA='PUBLIC_TRAFFIC_ACTIVE_ORIGINAL_WARM_POOL_V1'
SCOPE='_active_warm_request_pool_scope'
INHERITED=('cold_nearest_target_margin','cold_global_nearest_margin','cold_live_logit_spread_margin')
identity=core.identity
ordered=lambda rows:sorted((r for r in rows if r['locally_eligible']),key=lambda r:(-r['normal_regret'],r['distance'],*identity(r)))
def need(value,message):
    if not value:raise ValueError(message)

def install(system):
    need(system in ('OBS','RIAL'),'ACTIVE_POOL_SYSTEM');ms=parent.install(system)
    prefix='frozen_v12' if system=='OBS' else 'frozen_rial_v12';pair=importlib.import_module(prefix+'.request_coverage');geom=importlib.import_module(prefix+'.boundary_geometry')
    if not hasattr(pair,'_active_warm_previous_geometry'):
        original=pair.select_geometry;pair._active_warm_previous_geometry=original
        def geometry(public,obs,q,*args,**kwargs):
            state=getattr(public,SCOPE,None)
            if state is None:return original(public,obs,q,*args,**kwargs)
            need(state['geometry_calls']==0 and kwargs.get('return_direction') and kwargs.get('direction_count')==2,'ONE_ORIGINAL_ACTIVE_POOL_GEOMETRY')
            state['geometry_calls']+=1;L=public.layout;traffic=public.alias in ('TJ-S','TJ-L');captured={};previous=geom.geometry_row
            def capture(ri,target,gap,gradient,layout):
                row=previous(ri,target,gap,gradient,layout);clock=time.perf_counter()
                if row['locally_eligible']:
                    slot=row['slot'];part=gradient[L.physical+slot*L.message:L.physical+(slot+1)*L.message]
                    need(gradient.dtype==torch.float32 and gradient.shape==(L.width,) and torch.isfinite(part).all(),'ORIGINAL_PAID_ELIGIBLE_SLOT_GRADIENT')
                    captured[ri,target,slot]=part.detach().clone();public.meter.add('active_warm_paid_gradient_copies')
                public.meter.add('active_warm_capture_seconds',time.perf_counter()-clock);return row
            if traffic:geom.geometry_row=capture
            try:requests,rows,directions=original(public,obs,q,*args,**kwargs)
            finally:
                if traffic:geom.geometry_row=previous
            clock=time.perf_counter();pool=ordered(rows)
            need([identity(r) for r in requests]==[identity(r) for r in pool[:2]],'ORIGINAL_R31_POOL_ORDER')
            active=None
            if traffic and requests:
                active=[]
                for r in public.agents:
                    x=np.asarray(obs[r]);need(x.dtype==np.float32 and x.shape==(L.width,) and np.isfinite(x[:L.physical]).all(),'CURRENT_PUBLIC_PHYSICAL_INPUT')
                    active.append(bool(np.any(x[:L.physical]!=0)))
                public.meter.add('active_warm_public_view_checks',len(active))
            chosen,reason=core.choose(pool,active,traffic);new_directions=[];gradients=[]
            old={identity(r):d for r,d in zip(requests,directions)}
            for row in chosen:
                if not traffic:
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
            note=dict(schema=SCHEMA,parent=PARENT,actual_t=state['t'],traffic=traffic,active_mask=active,reason=reason,
                original_requests=copy.deepcopy(requests),selected_requests=copy.deepcopy(chosen),original_pool_size=len(pool),
                active_pool_size=None if active is None else sum(active[r['receiver_index']] for r in pool),
                direction_gradients=gradients,paid_gradient_copies=len(captured),changed=changed,count_changed=len(chosen)!=len(requests),
                extra_F=0,extra_B=0,extra_random_draws=0,primary_total=20,
                activity_source='TRAFFIC_PUBLIC_NONZERO_PHYSICAL_VIEW_ONLY' if traffic else 'NOT_APPLICABLE',
                unconstructed_response='NOT_MEASURED',continuation_G='NOT_MEASURED')
            need(not changed or traffic and active is not None and chosen and all(active[r['receiver_index']] for r in chosen),'ONLY_ACTIVE_TRAFFIC_WARM_POOL_CHANGE')
            need(bool(chosen)==bool(requests),'COLD_BOUNDARY_UNCHANGED')
            state['note']=note;public.meter.add('active_warm_decisions');public.meter.add('active_warm_request_changes',int(changed))
            public.meter.add('active_warm_count_changes',int(len(chosen)!=len(requests)))
            public.meter.add('active_warm_priority_seconds',time.perf_counter()-clock)
            return chosen,rows,new_directions
        pair.select_geometry=geometry
    methods=ms['methods']
    if not hasattr(methods,'_active_warm_previous_execute'):
        parent_execute=methods.execute;methods._active_warm_previous_execute=parent_execute
        def execute(public,obs,seeds,method,reference=False,t=0):
            if getattr(public,'active_algorithm',None)!=PROPOSAL:return parent_execute(public,obs,seeds,method,reference=reference,t=t)
            need(method=='V12' and not reference and isinstance(t,(int,np.integer)) and not isinstance(t,bool)
                 and 0<=t<public.layout.horizon and not hasattr(public,SCOPE),'ACTIVE_POOL_NATIVE_TIME_SCOPE')
            state=dict(t=int(t),geometry_calls=0,note=None);setattr(public,SCOPE,state);public.active_algorithm=PARENT
            try:
                actions,data=parent_execute(public,obs,seeds,method,reference=reference,t=t)
                need(state['geometry_calls']==int(data['trigger']),'ONE_ORIGINAL_TRIGGER_GEOMETRY')
                data[FIELD]=state['note'] or dict(schema=SCHEMA,parent=PARENT,actual_t=int(t),traffic=public.alias in ('TJ-S','TJ-L'),
                    active_mask=None,reason='CLOSED_EXACT_PARENT',original_requests=[],selected_requests=[],original_pool_size=0,active_pool_size=None,
                    direction_gradients=[],paid_gradient_copies=0,changed=False,count_changed=False,extra_F=0,extra_B=0,extra_random_draws=0,primary_total=0)
                need(sum(c['iterations'] for c in data['candidates'])==(20 if data['trigger'] else 0),'ORIGINAL_TOTAL20')
                return actions,data
            finally:public.active_algorithm=PROPOSAL;delattr(public,SCOPE)
        methods.execute=execute
    episode=ms['episode'];episode.execute=methods.execute
    need(episode.run_episode.__globals__['execute'] is methods.execute,'ACTIVE_POOL_ACTUAL_EPISODE_DISPATCH')
    if not hasattr(episode,'_active_warm_previous_compact'):
        parent_compact=episode.compact_step;episode._active_warm_previous_compact=parent_compact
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
