import copy,importlib,time
import numpy as np
import torch
import cold_live_logit_spread_margin as parent
import public_conflict_second_core as core

PROPOSAL='UNREGISTERED_PUBLIC_CONFLICT_SECOND'
PARENT=parent.PROPOSAL
FIELD='public_conflict_second'
SCHEMA='PUBLIC_KINEMATIC_CONFLICT_NONLOCAL_SECOND_V1'
SCOPE='_public_conflict_second_scope'
INHERITED=('cold_nearest_target_margin','cold_global_nearest_margin','cold_live_logit_spread_margin')
need=core.need
identity=core.identity
ordered=lambda rows:sorted((r for r in rows if r['locally_eligible']),key=lambda r:(-r['normal_regret'],r['distance'],*identity(r)))

def install(system):
    need(system in ('OBS','RIAL'),'CONFLICT_SYSTEM');ms=parent.install(system)
    prefix='frozen_v12' if system=='OBS' else 'frozen_rial_v12'
    pair=importlib.import_module(prefix+'.request_coverage');geom=importlib.import_module(prefix+'.boundary_geometry')
    if not hasattr(pair,'_public_conflict_previous_geometry'):
        original=pair.select_geometry;pair._public_conflict_previous_geometry=original
        def geometry(public,obs,q,*args,**kwargs):
            state=getattr(public,SCOPE,None)
            if state is None:return original(public,obs,q,*args,**kwargs)
            need(state['calls']==0 and kwargs.get('return_direction') and kwargs.get('direction_count')==2,'ONE_ORIGINAL_GEOMETRY')
            state['calls']+=1;L=public.layout;traffic=public.alias in core.P.CONFIG;captured={};previous=geom.geometry_row
            def capture(ri,target,gap,gradient,layout):
                row=previous(ri,target,gap,gradient,layout);clock=time.perf_counter()
                if row['gradient_L2']>0 and row['distance'] is not None:
                    slot=row['slot'];part=gradient[L.physical+slot*L.message:L.physical+(slot+1)*L.message]
                    need(gradient.dtype==torch.float32 and gradient.shape==(L.width,) and torch.isfinite(part).all(),'PAID_NATIVE_GEOMETRY_GRADIENT')
                    captured[identity(row)]=part.detach().clone();public.meter.add('public_conflict_paid_gradient_copies')
                public.meter.add('public_conflict_capture_seconds',time.perf_counter()-clock);return row
            if traffic:geom.geometry_row=capture
            try:requests,rows,directions=original(public,obs,q,*args,**kwargs)
            finally:
                if traffic:geom.geometry_row=previous
            clock=time.perf_counter();need([identity(r) for r in requests]==[identity(r) for r in ordered(rows)[:2]],'ORIGINAL_R31_REQUESTS')
            physical=[np.asarray(obs[a],dtype=np.float32)[:L.physical] for a in public.agents] if traffic else []
            normal=[int(np.argmax(v))%2 for v in q] if traffic else []
            chosen,decision=core.choose(public.alias,physical,normal,rows,requests)
            new_directions=list(directions);gradient=None
            if decision['changed']:
                row=chosen[1];part=captured[identity(row)];norm=torch.linalg.vector_norm(part,ord=2)
                need(float(norm)==row['gradient_L2'] and not row['locally_eligible'] and row['distance']>=1,'NONLOCAL_ORIGINAL_PAID_DIRECTION')
                new_directions[1]=(-part/norm).detach().clone().unsqueeze(0);gradient=part.cpu().numpy().copy()
                scope=public._global_scope_note;public._global_scope_note=dict(scope,extra_requests=sum(not r['original_receiver_qualified'] for r in chosen))
            need(len(chosen)==len(requests) and (not chosen or chosen[0]==requests[0]),'FIRST_AND_COUNT_PRESERVED')
            note=dict(schema=SCHEMA,parent=PARENT,actual_t=state['t'],traffic=traffic,
                original_requests=copy.deepcopy(requests),selected_requests=copy.deepcopy(chosen),decision=decision,
                changed=decision['changed'],normal_env_actions=normal,selected_gradient=gradient,paid_gradient_copies=len(captured),
                extra_F=0,extra_B=0,extra_random_draws=0,primary_total=20,
                interpretation='CURRENT_PUBLIC_KINEMATIC_FEATURE_NOT_NATIVE_REACHABILITY_OR_COMPLETE_G')
            state['note']=note;public.meter.add('public_conflict_decisions');public.meter.add('public_conflict_second_changes',int(note['changed']))
            public.meter.add('public_conflict_kinematic_predictions',decision['kinematic_predictions'])
            public.meter.add('public_conflict_pair_comparisons',decision['kinematic_predictions']*L.members*(L.members-1)//2)
            public.meter.add('public_conflict_arithmetic_seconds',time.perf_counter()-clock)
            return chosen,rows,new_directions
        pair.select_geometry=geometry
    methods=ms['methods']
    if not hasattr(methods,'_public_conflict_previous_execute'):
        previous_execute=methods.execute;methods._public_conflict_previous_execute=previous_execute
        def execute(public,obs,seeds,method,reference=False,t=0):
            if getattr(public,'active_algorithm',None)!=PROPOSAL:return previous_execute(public,obs,seeds,method,reference=reference,t=t)
            need(method=='V12' and not reference and isinstance(t,(int,np.integer)) and not isinstance(t,bool)
                and 0<=t<public.layout.horizon and not hasattr(public,SCOPE),'CONFLICT_NATIVE_TIME_SCOPE')
            state=dict(calls=0,note=None,t=int(t));setattr(public,SCOPE,state);public.active_algorithm=PARENT
            try:
                actions,data=previous_execute(public,obs,seeds,method,reference=reference,t=t)
                need(state['calls']==int(data['trigger']),'ONE_GEOMETRY_PER_TRIGGER')
                data[FIELD]=state['note'] or dict(schema=SCHEMA,parent=PARENT,actual_t=int(t),traffic=public.alias in core.P.CONFIG,
                    original_requests=[],selected_requests=[],decision=None,changed=False,normal_env_actions=[],selected_gradient=None,
                    paid_gradient_copies=0,extra_F=0,extra_B=0,extra_random_draws=0,primary_total=0)
                if state['note'] and state['note']['traffic']:
                    need(state['note']['normal_env_actions']==[int(data['normal_actions'][a][0]) for a in public.agents],'ALREADY_PAID_NORMAL_ENV_BINDING')
                if data[FIELD]['changed']:
                    data['request_coverage']['nonlocal_second_request']=True
                    data['request_coverage']['local_eligibility_claim']=False
                    data['selection']['receiver_rule']='FIRST_ORIGINAL_SECOND_PUBLIC_CONFLICT_NONLOCAL'
                need(sum(c['iterations'] for c in data['candidates'])==(20 if data['trigger'] else 0),'ORIGINAL_TOTAL20')
                return actions,data
            finally:public.active_algorithm=PROPOSAL;delattr(public,SCOPE)
        methods.execute=execute
    episode=ms['episode'];episode.execute=methods.execute
    need(episode.run_episode.__globals__['execute'] is methods.execute,'ACTUAL_CONFLICT_EPISODE_DISPATCH')
    if not hasattr(episode,'_public_conflict_previous_compact'):
        previous_compact=episode.compact_step;episode._public_conflict_previous_compact=previous_compact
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
