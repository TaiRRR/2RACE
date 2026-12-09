import copy,importlib,time
import numpy as np
import capture_supply_candidate as parent
import public_navigation_belief as belief
import first_response_dominance_core as core
from first_response_dominance_regions import team_difference_lower_bound
from public_navigation_arrival import next_goal_flags

PROPOSAL='UNREGISTERED_FIRST_RESPONSE_DOMINANCE_PROGRAM'
PARENT='R83_FIRST_RESPONSE_RETREAT_PROGRAM'
EXECUTION_BASE=parent.PROPOSAL
FIELD='first_response_dominance_program'
SCOPE='_first_response_dominance_program_scope'
MEMORY='_first_response_dominance_support'
SCHEMA='ACTUAL_FIRST10_SECOND10_STRICT_TEAM_DOMINANCE_V1'
need=core.need

def install(system):
    ms=parent.install(system);prefix='frozen_v12' if system=='OBS' else 'frozen_rial_v12'
    pair=importlib.import_module(prefix+'.request_coverage')
    attack=importlib.import_module(prefix+'.attack')
    if not hasattr(pair,'_first_dominance_previous_pair'):
        previous_pair=pair.pair_step;pair._first_dominance_previous_pair=previous_pair
        def pair_call(public,obs,normal,q,normal_sig,data,seeds,t,policy):
            state=getattr(public,SCOPE,None)
            if state is None:return previous_pair(public,obs,normal,q,normal_sig,data,seeds,t,policy)
            need(state['pair_calls']==0 and not getattr(policy,'uniform',False),'ONE_ACTUAL_PARENT_PAIR')
            state['pair_calls']+=1;began=time.perf_counter()
            note=dict(schema=SCHEMA,parent=PARENT,actual_t=int(t),applied=False,reason='NONNAV_EXACT_PARENT',
                first_unchanged=True,original_second_response='NOT_MEASURED_IF_REPLACED',complete_G='NOT_MEASURED',extra_random_draws=0)
            first=[];selected=[];prior_constructor=attack.constructor
            def constructor(p,observations,receiver,normals,slot,seed,iterations,loss,*args,**kwargs):
                need(p is public and observations is obs,'ACTUAL_CURRENT_PUBLIC_INPUT')
                if public.alias!='Nav' or iterations!=10:
                    return prior_constructor(p,observations,receiver,normals,slot,seed,iterations,loss,*args,**kwargs)
                if not first:
                    need(seed==seeds['BASE'] and slot is not None and loss=='max','UNCHANGED_ORIGINAL_FIRST10')
                    c=prior_constructor(p,observations,receiver,normals,slot,seed,iterations,loss,*args,**kwargs)
                    c.update(receiver=receiver,normal_receiver_input=obs[receiver]);first.append(c)
                    note['reason']='FIRST_PAID_NO_USABLE_SECOND_PROGRAM'
                    return c
                need(len(first)==1 and not selected and seed==seeds['ALT'],'ONE_REMAINING_ORIGINAL_ALT10')
                if first[0]['point'] is None:
                    note['reason']='ILLEGAL_FIRST_EXACT_PARENT'
                    return prior_constructor(p,observations,receiver,normals,slot,seed,iterations,loss,*args,**kwargs)
                row,direction,supply=core.supply(public,obs,normal,first[0]['actions'],q,t,state['support'])
                note['supply']=supply
                if row is None:return prior_constructor(p,observations,receiver,normals,slot,seed,iterations,loss,*args,**kwargs)
                c=core.construct(system,public,obs,normal,q,row,direction,seeds['ALT'])
                selected.append(row);note.update(applied=True,reason='ACTUAL_FIRST_CONDITIONED_SECOND10',selected_request=row)
                return c
            prior_select=pair.select_actual
            def select_actual(qq,nn,agents,cs,*extra):
                if selected:
                    ri=selected[0]['receiver_index'];r=public.agents[ri]
                    need(len(cs)==2,'EXACT_TWO_CONSTRUCTED_PATHS')
                    cs[1].update(receiver=r,normal_receiver_input=obs[r])
                return prior_select(qq,nn,agents,cs,*extra)
            if public.alias=='Nav':attack.constructor=constructor;pair.select_actual=select_actual
            try:actions,result=previous_pair(public,obs,normal,q,normal_sig,data,seeds,t,policy)
            finally:
                if public.alias=='Nav':attack.constructor=prior_constructor;pair.select_actual=prior_select
            if selected:


                cs=result['candidates'];row=selected[0];c=cs[1];ri=row['receiver_index'];r=public.agents[ri]
                need(len(cs)==2 and [v['iterations'] for v in cs]==[10,10],'ORIGINAL_TOTAL20')
                c.update(receiver=r,normal_receiver_input=obs[r])
                actual=[int(c['actions'][a][0]) for a in public.agents]
                f=[int(cs[0]['actions'][a][0]) for a in public.agents]
                physical=[np.asarray(obs[a],np.float32)[:27] for a in public.agents]
                hit=actual[ri] in row['desired_env_actions']
                bound=team_difference_lower_bound(state['support'],actual,f)
                goal_ok=sum(next_goal_flags(physical,actual))<=sum(next_goal_flags(physical,f))
                accept=c['point'] is not None and hit and bound>0 and goal_ok
                chosen=int(accept)


                regrets=[];values=[]
                native=importlib.import_module(prefix+'.native')
                for v in cs:
                    j=public.agents.index(v['receiver']);label=native.joint_index(v['actions'][v['receiver']],public.layout) if system=='RIAL' else int(v['actions'][v['receiver']][0])
                    values.append(float(q[j,label]));regrets.append(float(q[j,int(np.argmax(q[j]))]-q[j,label]))
                from frozen_rial_v12.runtime import equal
                merged=equal(cs[0]['signature'],cs[1]['signature']);c=cs[chosen];r=c['receiver']
                note.update(actual_region_hit=hit,actual_team_difference_bound=bound,actual_goal_count_not_increased=goal_ok,
                    accepted_second=accept,first_retained=not accept,original_requests=copy.deepcopy(result['request_coverage']['requests']),
                    original_Q_choice_not_used=result['chosen'])
                result['request_coverage']['requests'][1]=row
                result.update(chosen=chosen,receiver=r,normal_receiver_input=obs[r],merge=merged,
                    two_choice=cs[1]['point'] is not None and not merged,candidate_regret=regrets,candidate_q=values,
                    strict_q_gain=max(0.,max(regrets)-regrets[0]),sent=int(c['point'] is not None and c['norm']>0),
                    env_changed=int(normal[r][0]!=c['actions'][r][0]),full_changed=int(not equal(normal_sig,c['signature']['response'])))
                policy.record=dict(rule='ACTUAL_FIRST_THEN_REALIZED_RETREAT_SECOND_ELSE_FIRST',unselected_outcome='NOT_MEASURED')
                actions=c['actions'];public.meter.add('first_response_dominance_program_applied')
                public.meter.add('first_response_dominance_program_accepted',int(accept))
            result[FIELD]=note
            public.meter.add('first_response_dominance_program_pair_inclusive_seconds',time.perf_counter()-began)
            return actions,result
        pair.pair_step=pair_call
    methods=ms['methods']
    if not hasattr(methods,'_first_dominance_previous_execute'):
        previous_execute=methods.execute;methods._first_dominance_previous_execute=previous_execute
        def execute(public,obs,seeds,method,reference=False,t=0):
            if getattr(public,'active_algorithm',None)!=PROPOSAL:return previous_execute(public,obs,seeds,method,reference=reference,t=t)
            need(method=='V12' and not reference and isinstance(t,(int,np.integer)) and not isinstance(t,bool)
                and 0<=t<public.layout.horizon and not hasattr(public,SCOPE),'ACTUAL_METHOD_TIME')
            need(not any(hasattr(public,k) for k in ('env','root','snapshot','future','reward','private_state','G','task_id','baseline_table')),'PUBLIC_ONLINE_ONLY')
            began=time.perf_counter();state=dict(pair_calls=0,support=None,observation=None)
            if public.alias=='Nav':
                need(public.layout.physical==27 and public.layout.members==3 and getattr(public.layout,'env_actions',getattr(public.layout,'actions',None))==5,'ORIGINAL_NAV_LAYOUT')
                if belief.tables.cache_info().currsize==0:
                    tick=time.perf_counter();belief.tables();public.meter.add('first_response_dominance_table_seconds',time.perf_counter()-tick)
                    public.meter.add('first_response_dominance_table_entries',5400)
                support=belief.Support() if t==0 else copy.deepcopy(getattr(public,MEMORY,None))
                need(support is not None and support.next_t==int(t) and not support.observed,'COMPLETE_PUBLIC_HISTORY')
                state['observation']=support.observe([np.asarray(obs[a],np.float32)[:27] for a in public.agents],int(t))
                state['support']=support;public.meter.add('first_response_dominance_observation_comparisons',state['observation']['observation_hypothesis_comparisons'])
            public.meter.add('first_response_dominance_history_prepare_seconds',time.perf_counter()-began)
            setattr(public,SCOPE,state);public.active_algorithm=EXECUTION_BASE
            try:
                actions,data=previous_execute(public,obs,seeds,method,reference=reference,t=t)
                need(state['pair_calls']==int(data['trigger']),'REAL_PRODUCTION_PAIR')
                data.setdefault(FIELD,dict(schema=SCHEMA,parent=PARENT,actual_t=int(t),applied=False,reason='CLOSED_EXACT_PARENT'))
                if public.alias=='Nav':
                    tick=time.perf_counter();advance=state['support'].advance_delivered([int(actions[a][0]) for a in public.agents])
                    setattr(public,MEMORY,state['support']);data[FIELD].update(public_history_observation=state['observation'],public_history_advance=advance)
                    public.meter.add('first_response_dominance_history_propagations',advance['propagated_member_states'])
                    public.meter.add('first_response_dominance_history_advance_seconds',time.perf_counter()-tick)
                need(sum(c['iterations'] for c in data['candidates'])==(20 if data['trigger'] else 0),'EXACT_ORIGINAL_PRIMARY20')
                return actions,data
            finally:public.active_algorithm=PROPOSAL;delattr(public,SCOPE)
        methods.execute=execute
    episode=ms['episode'];episode.execute=methods.execute
    need(episode.run_episode.__globals__['execute'] is methods.execute,'ACTUAL_EPISODE_DISPATCH')
    if not hasattr(episode,'_first_dominance_previous_compact'):
        prior_compact=episode.compact_step;episode._first_dominance_previous_compact=prior_compact
        def compact(public,obs,cache,actions,data,*args,**kwargs):
            active=getattr(public,'active_algorithm',None)
            if active!=PROPOSAL:return prior_compact(public,obs,cache,actions,data,*args,**kwargs)
            public.active_algorithm=EXECUTION_BASE
            try:row=prior_compact(public,obs,cache,actions,data,*args,**kwargs)
            finally:public.active_algorithm=active
            row[FIELD]=data[FIELD]
            for dst,src in zip(row['candidates'],data['candidates']):
                if FIELD in src:dst[FIELD]=src[FIELD]
            return row
        episode.compact_step=compact
    return ms
