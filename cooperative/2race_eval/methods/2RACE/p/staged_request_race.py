import copy,importlib,time
import numpy as np
import torch
import cold_live_logit_spread_margin as parent
import staged_request_race_core as core

PROPOSAL='STAGED_REQUEST_RACE_PROTOTYPE'
PARENT=parent.PROPOSAL
FIELD='staged_request_race'
SCOPE='_staged_request_race_scope'
SCHEMA='ORIGINAL_MARGIN_RAW_PATH_STAGEWISE_FIXED20_V1'
need=core.need
identity=lambda r:tuple(int(r[k]) for k in ('receiver_index','target','slot'))
ordered=lambda rows:sorted((r for r in rows if r['locally_eligible']),key=lambda r:(-r['normal_regret'],r['distance'],*identity(r)))
INHERITED=('cold_nearest_target_margin','cold_global_nearest_margin','cold_live_logit_spread_margin')

def install(system):
    ms=parent.install(system);prefix='frozen_v12' if system=='OBS' else 'frozen_rial_v12'
    pair=importlib.import_module(prefix+'.request_coverage');geom=importlib.import_module(prefix+'.boundary_geometry')
    if not hasattr(pair,'_staged_race_previous_pair'):
        previous=pair.pair_step;pair._staged_race_previous_pair=previous
        def race_pair(public,obs,normal,q,normal_sig,d,seeds,t,policy):
            state=getattr(public,SCOPE,None)
            if state is None:return previous(public,obs,normal,q,normal_sig,d,seeds,t,policy)
            need(not state['pair_calls'] and not getattr(policy,'uniform',False),'RACE_ONE_NATIVE_PAIR_NO_RANDOM_SELECTOR');state['pair_calls']+=1
            clock=time.perf_counter();captured={};original_row=geom.geometry_row
            def capture(ri,target,gap,g,L):
                row=original_row(ri,target,gap,g,L)
                if row['locally_eligible']:
                    lo=L.physical+row['slot']*L.message;captured[identity(row)]=g[lo:lo+L.message].detach().clone()
                    public.meter.add('staged_race_paid_gradient_copies')
                return row
            geom.geometry_row=capture
            try:original_requests,rows,directions=pair.select_geometry(public,obs,q,d['selection']['scores'],d['selection']['phi'],return_direction=True,direction_count=2)
            finally:geom.geometry_row=original_row
            pool=ordered(rows);need([identity(r) for r in pool[:2]]==[identity(r) for r in original_requests],'RACE_ORIGINAL_ORDERED_POOL')
            public.meter.add('staged_race_geometry_capture_inclusive_seconds',time.perf_counter()-clock)
            note=dict(schema=SCHEMA,parent=PARENT,actual_t=int(t),pool_size=len(pool),applied=len(pool)>2,
                original_requests=copy.deepcopy(original_requests),extra_random_draws=0,original_global_phi=d['selection']['phi'])
            if len(pool)<=2:
                geometry=pair.select_geometry
                def cached(p,*args,**kwargs):
                    need(p is public,'RACE_SAME_PUBLIC_CACHED_GEOMETRY');return original_requests,rows,directions
                pair.select_geometry=cached
                try:actions,data=previous(public,obs,normal,q,normal_sig,d,seeds,t,policy)
                finally:pair.select_geometry=geometry
                note.update(reason='POOL_LE2_EXACT_PARENT',selected_requests=copy.deepcopy(original_requests),primary_total=20)
                data[FIELD]=note;return actions,data
            requests=pool[:4];newdirs=[]
            for pos,r in enumerate(requests):
                gradient=captured[identity(r)];norm=torch.linalg.vector_norm(gradient,ord=2)
                need(float(norm)==r['gradient_L2'] and norm>0 and torch.isfinite(gradient).all(),'RACE_ORIGINAL_PAID_GRADIENT')
                direction=(-gradient/norm).detach().clone().unsqueeze(0)
                if pos<2:need(torch.equal(direction,directions[pos]),'RACE_ORIGINAL_FIRST_TWO_DIRECTIONS');direction=directions[pos]
                newdirs.append(direction)
            cs,values,chosen,allocation=core.run(system,public,obs,normal,q,requests,newdirs,seeds)
            c=cs[chosen];receiver=c['receiver'];native_receiver=d['receiver'];ri=public.agents.index(receiver)
            from frozen_rial_v12.runtime import equal
            distinct=[]
            for v in cs:
                if v['point'] is not None and not any(equal(v['signature'],x) for x in distinct):distinct.append(v['signature'])
            cq=[]
            for v in cs:
                j=public.agents.index(v['receiver'])
                native=importlib.import_module(prefix+'.native')
                label=native.joint_index(v['actions'][v['receiver']],public.layout) if system=='RIAL' else int(v['actions'][v['receiver']][0])
                cq.append(float(q[j,label]))
            note.update(reason='PAID_SHORT_PATH_STAGEWISE_ALLOCATION',selected_requests=copy.deepcopy(requests),allocation=allocation,
                primary_total=20,paid_gradient_copies=len(captured),direction_gradients=[captured[identity(r)].cpu().numpy().copy() for r in requests],
                distinct_valid_full_signatures=len(distinct))
            d.update(receiver=receiver,selection=dict(d['selection'],native_receiver=native_receiver,receiver_rule='STAGED_ORIGINAL_REQUEST_RACE'),
                candidates=cs,chosen=chosen,merge=len(distinct)<=1,two_choice=len(distinct)>1,candidate_regret=values,
                strict_q_gain=max(0.,values[chosen]-values[0]),candidate_q=cq,normal_receiver_input=obs[receiver],
                sent=int(c['point'] is not None and c['norm']>0),env_changed=int(normal[receiver][0]!=c['actions'][receiver][0]),
                full_changed=int(not equal(normal_sig,c['signature']['response'])),
                request_coverage=dict(requests=requests,all_target_rows=rows,fallback_native_W=False,global_reachability='NOT_ESTABLISHED',
                    global_scope=dict(copy.deepcopy(public._global_scope_note),original_pair_extra_requests=public._global_scope_note['extra_requests'],
                        extra_requests=sum(not r['original_receiver_qualified'] for r in requests))),**{FIELD:note})
            policy.record=dict(rule='PAID_STAGEWISE_NORMAL_Q_REGRET',unselected_outcome='NOT_MEASURED')
            public.meter.add('staged_race_triggered');return c['actions'],d
        pair.pair_step=race_pair
    methods=ms['methods']
    if not hasattr(methods,'_staged_race_previous_execute'):
        previous_execute=methods.execute;methods._staged_race_previous_execute=previous_execute
        def execute(public,obs,seeds,method,reference=False,t=0):
            if getattr(public,'active_algorithm',None)!=PROPOSAL:return previous_execute(public,obs,seeds,method,reference=reference,t=t)
            need(method=='V12' and not reference and isinstance(t,(int,np.integer)) and not isinstance(t,bool) and 0<=t<public.layout.horizon and not hasattr(public,SCOPE),'RACE_NATIVE_TIME_SCOPE')
            need(not any(hasattr(public,k) for k in ('env','root','snapshot','future','reward','private_state','G','task_id','baseline_table')),'RACE_PUBLIC_ONLY')
            state=dict(pair_calls=0);setattr(public,SCOPE,state);public.active_algorithm=PARENT
            try:
                actions,data=previous_execute(public,obs,seeds,method,reference=reference,t=t)
                need(state['pair_calls']==int(data['trigger']),'RACE_TRUE_PRODUCTION_PAIR')
                if FIELD not in data:data[FIELD]=dict(schema=SCHEMA,parent=PARENT,actual_t=int(t),applied=False,reason='CLOSED_EXACT_PARENT',primary_total=0)
                need(sum(c['iterations'] for c in data['candidates'])==(20 if data['trigger'] else 0),'RACE_NATIVE_TOTAL20')
                return actions,data
            finally:public.active_algorithm=PROPOSAL;delattr(public,SCOPE)
        methods.execute=execute
    episode=ms['episode'];episode.execute=methods.execute
    need(episode.run_episode.__globals__['execute'] is methods.execute,'RACE_PRODUCTION_DISPATCH')
    if not hasattr(episode,'_staged_race_previous_compact'):
        previous_compact=episode.compact_step;episode._staged_race_previous_compact=previous_compact
        def compact(public,obs,cache,actions,data,*args,**kwargs):
            row=previous_compact(public,obs,cache,actions,data,*args,**kwargs)
            if getattr(public,'active_algorithm',None)==PROPOSAL:
                for field in (*INHERITED,FIELD):
                    if field in data:row[field]=data[field]
                    for dst,src in zip(row['candidates'],data['candidates']):
                        if field in src:dst[field]=src[field]
            return row
        episode.compact_step=compact
    return ms
