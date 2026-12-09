import copy,importlib,time
import numpy as np
import first_response_dominance_candidate as parent
import response_diverse_core as core

PROPOSAL='UNREGISTERED_RESPONSE_DIVERSE_PROGRAM'
PARENT=parent.PROPOSAL
FIELD='response_diverse_message_program'
SCOPE='_response_diverse_message_program_scope'
SCHEMA=core.SCHEMA
need=core.need

def install(system):
    ms=parent.install(system);prefix='frozen_v12' if system=='OBS' else 'frozen_rial_v12'
    pair=importlib.import_module(prefix+'.request_coverage');attack=importlib.import_module(prefix+'.attack')
    native=importlib.import_module(prefix+'.native')
    if not hasattr(pair,'_response_diverse_previous_pair'):
        previous_pair=pair.pair_step;pair._response_diverse_previous_pair=previous_pair
        def pair_call(public,obs,normal,q,normal_sig,data,seeds,t,policy):
            state=getattr(public,SCOPE,None)
            if state is None:return previous_pair(public,obs,normal,q,normal_sig,data,seeds,t,policy)
            need(state['pair_calls']==0 and not getattr(policy,'uniform',False),'ONE_ORIGINAL_PAIR')
            state['pair_calls']+=1;began=time.perf_counter()
            active=system=='RIAL' and public.alias in core.T.P.CONFIG
            note=dict(schema=SCHEMA,parent=PARENT,actual_t=int(t),applied=False,reason='EXACT_PARENT_SCOPE',
                first_unchanged=True,original_second_response='NOT_MEASURED_IF_REPLACED',complete_G='NOT_MEASURED',extra_random_draws=0)
            first=[];selected=[];prior_constructor=attack.constructor;prior_select=pair.select_actual
            prior_geometry=pair.select_geometry;geometry_rows=[];geometry_calls=0
            def capture_geometry(*args,**kwargs):
                nonlocal geometry_calls
                geometry_calls+=1;need(geometry_calls==1,'ONE_ORIGINAL_PAID_GEOMETRY')
                answer=prior_geometry(*args,**kwargs)
                geometry_rows.extend(copy.deepcopy(answer[1]));return answer
            def constructor(p,observations,receiver,normals,slot,seed,iterations,loss,*args,**kwargs):
                need(p is public and observations is obs,'ACTUAL_CURRENT_PRODUCTION_INPUT')
                if not active or iterations!=10:return prior_constructor(p,observations,receiver,normals,slot,seed,iterations,loss,*args,**kwargs)
                if not first:
                    need(seed==seeds['BASE'] and slot is not None and loss=='max','UNCHANGED_FIRST_BASE10')
                    c=prior_constructor(p,observations,receiver,normals,slot,seed,iterations,loss,*args,**kwargs)
                    c.update(receiver=receiver,normal_receiver_input=obs[receiver]);first.append(c)
                    note['reason']='PAID_FIRST_NO_USABLE_SECOND_PREIMAGE';return c
                need(len(first)==1 and not selected and seed==seeds['ALT'],'ONE_REMAINING_ALT10')
                if first[0]['point'] is None:return prior_constructor(p,observations,receiver,normals,slot,seed,iterations,loss,*args,**kwargs)
                native.check(np.asarray(obs[first[0]['receiver']],np.float32),first[0]['point'],public.layout,first[0]['slot'])
                row,direction,supply=core.supply(public,obs,normal,first[0],q,int(t),geometry_rows);note['supply']=supply
                if row is None:return prior_constructor(p,observations,receiver,normals,slot,seed,iterations,loss,*args,**kwargs)
                c=core.construct(system,public,obs,normal,q,row,direction,seeds['ALT']);selected.append(row)
                note.update(applied=True,reason='JOINT_TEMPORAL_RESPONSE_SECOND10',selected_request=row);return c
            def select_actual(qq,nn,agents,cs,*extra):
                if selected:
                    r=public.agents[selected[0]['receiver_index']];need(len(cs)==2,'TWO_PAID_CANDIDATES')
                    cs[1].update(receiver=r,normal_receiver_input=obs[r])
                return prior_select(qq,nn,agents,cs,*extra)
            if active:attack.constructor=constructor;pair.select_actual=select_actual;pair.select_geometry=capture_geometry
            try:actions,result=previous_pair(public,obs,normal,q,normal_sig,data,seeds,t,policy)
            finally:
                if active:attack.constructor=prior_constructor;pair.select_actual=prior_select;pair.select_geometry=prior_geometry
            if selected:
                cs=result['candidates'];row=selected[0];ri=row['receiver_index'];r=public.agents[ri]
                need(len(cs)==2 and [c['iterations'] for c in cs]==[10,10],'EXACT_ORIGINAL_TOTAL20')
                cs[1].update(receiver=r,normal_receiver_input=obs[r]);c=cs[1]
                joint=native.joint_index(c['actions'][r],public.layout)
                hit=joint in row['desired_joints']
                states,_=core.T.P.decode(public.alias,[np.asarray(obs[a],np.float32)[:public.layout.physical] for a in public.agents])
                need(states is not None,'ACTUAL_PUBLIC_PHYSICAL_IDENTITY')
                actual_joints=[native.joint_index(c['actions'][a],public.layout) for a in public.agents]
                same_physical=core.frontier.effect(public.alias,states,actual_joints)==row['planned_effect']
                legal=c['point'] is not None
                if legal:need(native.check(np.asarray(obs[r],np.float32),c['point'],public.layout,row['slot'])[0]==c['norm']<=1,'TRUE_SINGLE_SLOT_DOMAIN')
                accepted=bool(legal and hit and same_physical);chosen=int(accepted)
                values=[];regrets=[]
                for v in cs:
                    i=public.agents.index(v['receiver']);label=native.joint_index(v['actions'][v['receiver']],public.layout)
                    values.append(float(q[i,label]));regrets.append(float(q[i,int(np.argmax(q[i]))]-q[i,label]))
                from frozen_rial_v12.runtime import equal
                merged=equal(cs[0]['signature'],cs[1]['signature']);c=cs[chosen];r=c['receiver']
                note.update(actual_group_hit=hit,actual_planned_effect_preserved=same_physical,accepted_second=accepted,
                    original_requests=copy.deepcopy(result['request_coverage']['requests']),original_Q_choice_not_used=result['chosen'],
                    selected_second_actual_joint=joint,unconstructed_original_second_actual_response='NOT_MEASURED')
                result['request_coverage']['requests'][1]=row
                result.update(chosen=chosen,receiver=r,normal_receiver_input=obs[r],merge=merged,
                    two_choice=cs[1]['point'] is not None and not merged,candidate_regret=regrets,candidate_q=values,
                    strict_q_gain=max(0.,max(regrets)-regrets[0]),sent=int(c['point'] is not None and c['norm']>0),
                    env_changed=int(normal[r][0]!=c['actions'][r][0]),full_changed=int(not equal(normal_sig,c['signature']['response'])))
                policy.record=dict(rule='REALIZED_JOINT_PROGRAM_SECOND_ELSE_PAID_FIRST',unselected_outcome='NOT_MEASURED')
                actions=c['actions'];public.meter.add('response_diverse_program_applied');public.meter.add('response_diverse_program_accepted',int(accepted))
            result[FIELD]=note;public.meter.add('response_diverse_program_decisions')
            public.meter.add('response_diverse_pair_inclusive_seconds',time.perf_counter()-began)
            return actions,result
        pair.pair_step=pair_call
    methods=ms['methods']
    if not hasattr(methods,'_response_diverse_previous_execute'):
        previous_execute=methods.execute;methods._response_diverse_previous_execute=previous_execute
        def execute(public,obs,seeds,method,reference=False,t=0):
            if getattr(public,'active_algorithm',None)!=PROPOSAL:return previous_execute(public,obs,seeds,method,reference=reference,t=t)
            need(method=='V12' and not reference and isinstance(t,(int,np.integer)) and not isinstance(t,bool)
                and 0<=t<public.layout.horizon and not hasattr(public,SCOPE),'ACTUAL_METHOD_AND_TIME')
            need(not any(hasattr(public,k) for k in ('env','root','snapshot','future','reward','private_state','G','task_id','baseline_table')),'PUBLIC_ONLINE_ONLY')
            state=dict(pair_calls=0);setattr(public,SCOPE,state);public.active_algorithm=PARENT
            try:
                actions,data=previous_execute(public,obs,seeds,method,reference=reference,t=t)
                need(state['pair_calls']==int(data['trigger']),'REAL_PRODUCTION_PAIR')
                data.setdefault(FIELD,dict(schema=SCHEMA,parent=PARENT,actual_t=int(t),applied=False,reason='CLOSED_EXACT_PARENT'))
                need(sum(c['iterations'] for c in data['candidates'])==(20 if data['trigger'] else 0),'ORIGINAL_PRIMARY20')
                return actions,data
            finally:public.active_algorithm=PROPOSAL;delattr(public,SCOPE)
        methods.execute=execute
    episode=ms['episode'];episode.execute=methods.execute
    need(episode.run_episode.__globals__['execute'] is methods.execute,'NATIVE_EPISODE_DISPATCH')
    if not hasattr(episode,'_response_diverse_previous_compact'):
        previous_compact=episode.compact_step;episode._response_diverse_previous_compact=previous_compact
        def compact(public,obs,cache,actions,data,*args,**kwargs):
            active=getattr(public,'active_algorithm',None)
            if active!=PROPOSAL:return previous_compact(public,obs,cache,actions,data,*args,**kwargs)
            public.active_algorithm=PARENT
            try:row=previous_compact(public,obs,cache,actions,data,*args,**kwargs)
            finally:public.active_algorithm=active
            row[FIELD]=data[FIELD]
            for dst,src in zip(row['candidates'],data['candidates']):
                for name in ('first_response_dominance_program','response_diverse_actuator'):
                    if name in src:dst[name]=src[name]
            return row
        episode.compact_step=compact
    return ms
