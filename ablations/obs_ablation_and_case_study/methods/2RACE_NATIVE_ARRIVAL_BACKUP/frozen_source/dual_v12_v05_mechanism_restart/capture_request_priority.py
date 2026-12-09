import copy,importlib,time
import numpy as np
import torch
import cold_live_logit_spread_margin as parent
import public_capture_request_priority as core

PROPOSAL='UNREGISTERED_PUBLIC_CAPTURE_REQUEST_PRIORITY'
PARENT=parent.PROPOSAL
FIELD='capture_request_priority'
SCHEMA='PUBLIC_COMPATIBLE_CAPTURE_REQUEST_PRIORITY_NATIVE_V1'
SCOPE='_capture_request_priority_scope'
identity=core.identity
ordered=lambda rows:sorted((r for r in rows if r['locally_eligible']),key=lambda r:(-r['normal_regret'],r['distance'],*identity(r)))

def need(v,m):
    if not v:raise ValueError(m)

def install(system):
    need(system in ('OBS','RIAL'),'ORIGINAL_SYSTEM')
    ms=parent.install(system)
    prefix='frozen_v12' if system=='OBS' else 'frozen_rial_v12'
    pair=importlib.import_module(prefix+'.request_coverage')
    geom=importlib.import_module(prefix+'.boundary_geometry')
    if not hasattr(pair,'_capture_request_previous_geometry'):
        previous_geometry=pair.select_geometry
        pair._capture_request_previous_geometry=previous_geometry
        def geometry(public,obs,q,*args,**kwargs):
            state=getattr(public,SCOPE,None)
            if state is None:return previous_geometry(public,obs,q,*args,**kwargs)
            need(not any(hasattr(public,k) for k in ('env','root','snapshot','future','reward','private_state','dev_id','baseline_table','required_wins')),'PUBLIC_REQUEST_ONLY')
            need(state['geometry_calls']==0 and kwargs.get('return_direction') and kwargs.get('direction_count')==2,'ONE_ORIGINAL_GEOMETRY')
            state['geometry_calls']+=1;L=public.layout;active=public.alias=='PP-O'
            captured={};prior_row=geom.geometry_row
            def capture(ri,target,gap,gradient,layout):
                row=prior_row(ri,target,gap,gradient,layout);began=time.perf_counter()
                if row['locally_eligible']:
                    slot=row['slot'];part=gradient[L.physical+slot*L.message:L.physical+(slot+1)*L.message]
                    need(gradient.dtype==torch.float32 and gradient.shape==(L.width,) and torch.isfinite(part).all(),'ORIGINAL_PAID_GRADIENT')
                    captured[ri,target,slot]=part.detach().clone()
                    public.meter.add('capture_request_paid_gradient_copies')
                public.meter.add('capture_request_capture_seconds',time.perf_counter()-began)
                return row
            if active:geom.geometry_row=capture
            try:requests,rows,directions=previous_geometry(public,obs,q,*args,**kwargs)
            finally:
                if active:geom.geometry_row=prior_row
            began=time.perf_counter();pool=ordered(rows)
            need([identity(r) for r in requests]==[identity(r) for r in pool[:2]],'ORIGINAL_R31_REQUEST_POOL')
            calculation=None
            if active:
                need(L.physical==27 and L.members==3 and getattr(L,'env_actions',getattr(L,'actions',None))==6,'ORIGINAL_PPO_LAYOUT')
                physical=[np.asarray(obs[a],np.float32)[:27] for a in public.agents]
                normal=[int(np.argmax(v))%6 for v in q]
                ranked,calculation=core.prioritize(pool,physical,normal)
                chosen=ranked[:2]
                reason='PUBLIC_CAPTURE_REQUEST_PRIORITY' if calculation['priority_requests'] else 'NO_STRICT_PRIORITY_EXACT_PARENT'
            else:chosen=list(requests);reason='NON_PP_O_EXACT_PARENT'
            old={identity(r):d for r,d in zip(requests,directions)}
            new_directions=[];gradients=[]
            for r in chosen:
                if not active:new_directions.append(old[identity(r)]);continue
                part=captured[identity(r)];norm=torch.linalg.vector_norm(part,ord=2)
                need(float(norm)==r['gradient_L2'],'ORIGINAL_GRADIENT_NORM')
                direction=(-part/norm).detach().clone().unsqueeze(0)
                if identity(r) in old:
                    need(torch.equal(direction,old[identity(r)]),'EXACT_PARENT_EXISTING_DIRECTION')
                    direction=old[identity(r)]
                new_directions.append(direction);gradients.append(part.cpu().numpy().copy())
            changed=[identity(r) for r in chosen]!=[identity(r) for r in requests]
            need(len(chosen)==len(requests) and bool(chosen)==bool(requests),'ORIGINAL_COUNT_AND_COLD_BOUNDARY')
            if changed:
                scope=public._global_scope_note
                public._global_scope_note=dict(scope,extra_requests=sum(not r['original_receiver_qualified'] for r in chosen))
            note=dict(schema=SCHEMA,parent=PARENT,actual_t=state['t'],capture_scope=active,calculation=calculation,
                reason=reason,original_requests=copy.deepcopy(requests),selected_requests=copy.deepcopy(chosen),
                original_pool_size=len(pool),direction_gradients=gradients,paid_gradient_copies=len(captured),
                changed=changed,count_changed=False,extra_F=0,extra_B=0,extra_random_draws=0,primary_total=20,
                unconstructed_response='NOT_MEASURED',continuation_G='NOT_MEASURED')
            state['note']=note
            public.meter.add('capture_request_decisions')
            public.meter.add('capture_request_changes',int(changed))
            if calculation is not None:
                for k in ('priority_requests','unique_catch_flip_comparisons','pair_checks','triple_checks','compatible_worlds'):
                    public.meter.add('capture_request_'+k,calculation[k])
            public.meter.add('capture_request_priority_seconds',time.perf_counter()-began)
            return chosen,rows,new_directions
        pair.select_geometry=geometry
    methods=ms['methods']
    if not hasattr(methods,'_capture_request_previous_execute'):
        previous_execute=methods.execute
        methods._capture_request_previous_execute=previous_execute
        def execute(public,obs,seeds,method,reference=False,t=0):
            if getattr(public,'active_algorithm',None)!=PROPOSAL:return previous_execute(public,obs,seeds,method,reference=reference,t=t)
            need(method=='V12' and not reference and isinstance(t,(int,np.integer)) and not isinstance(t,bool)
                 and 0<=t<public.layout.horizon and not hasattr(public,SCOPE),'ORIGINAL_NATIVE_TIME_SCOPE')
            state=dict(t=int(t),geometry_calls=0,note=None)
            setattr(public,SCOPE,state);public.active_algorithm=PARENT
            try:
                actions,data=previous_execute(public,obs,seeds,method,reference=reference,t=t)
                need(state['geometry_calls']==int(data['trigger']),'ONE_GEOMETRY_PER_GATE')
                data[FIELD]=state['note'] or dict(schema=SCHEMA,parent=PARENT,actual_t=int(t),capture_scope=public.alias=='PP-O',
                    calculation=None,reason='CLOSED_EXACT_PARENT',original_requests=[],selected_requests=[],original_pool_size=0,
                    direction_gradients=[],paid_gradient_copies=0,changed=False,count_changed=False,extra_F=0,extra_B=0,extra_random_draws=0,
                    primary_total=0,unconstructed_response='NOT_MEASURED',continuation_G='NOT_MEASURED')
                need(sum(c['iterations'] for c in data['candidates'])==(20 if data['trigger'] else 0),'ORIGINAL_TOTAL20')
                return actions,data
            finally:public.active_algorithm=PROPOSAL;delattr(public,SCOPE)
        methods.execute=execute
    episode=ms['episode'];episode.execute=methods.execute
    need(episode.run_episode.__globals__['execute'] is methods.execute,'ACTUAL_NATIVE_DISPATCH')
    if not hasattr(episode,'_capture_request_previous_compact'):
        prior_compact=episode.compact_step;episode._capture_request_previous_compact=prior_compact
        def compact(public,obs,cache,actions,data,*args,**kwargs):
            active=getattr(public,'active_algorithm',None)
            if active!=PROPOSAL:return prior_compact(public,obs,cache,actions,data,*args,**kwargs)
            public.active_algorithm=PARENT
            try:row=prior_compact(public,obs,cache,actions,data,*args,**kwargs)
            finally:public.active_algorithm=active
            row[FIELD]=data[FIELD]
            return row
        episode.compact_step=compact
    return ms
