import copy,hashlib,os,random,sys,time,traceback
from collections import Counter
import numpy as np
import torch
import context as C
import bounded_age_program as S
from anchor_evidence import inputs,equal
from scope_diagnostic import public_from_saved
from inspect_delayed_control_witness import plain
from rial_eval.storage import write_trajectory
from dispatch_guard import verify
OUT=C.ROOT/'diagnostics/PUBLIC_AGE_BOUNDED_PROGRAM_COST'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def bind(p):return dict(path=str(p),sha256=sha(p))
def run():
    plan=C.read(OUT/'CASE_PLAN.json');assert not (OUT/'TECHNICAL_RECEIPT.json').exists()
    assert len(plan['cases'])==1,'NO_ELIGIBLE_SAVED_CASES_DO_NOT_RUN'
    for n,h in plan['sources'].items():assert sha(C.ROOT/n)==h
    assert sha(OUT/'PROGRAM_TEST.json')==plan['tests']['sha256'];C.inherited.initialize_cpu()
    with C.lock(C.ROOT/'WORKER_DISPATCH.lock'),C.lock(C.ROOT/'WORKER.lock'):
        assert not C.read(C.ROOT/'STATE.json')['experimental_worker_running'] and not (C.ROOT/'STOP.json').exists()
        identity=dict(pid=os.getpid(),interpreter=sys.executable,started_utc=C.utc(),diagnostic=S.PROPOSAL)
        C.atomic(OUT/'PROCESS.json',identity);C.update(research_stage='FINITE_TECHNICAL_CHECK',goal_reached=False,active_diagnostic=str(OUT),next_action='COMPLETE_PREDECLARED_ONE_BOUNDED_AGE_INPUT')
        for i,case in enumerate(plan['cases']):
            receipt=OUT/f'CASE_{i:02d}.json';attempt=OUT/f'ATTEMPT_{i:02d}.json'
            if receipt.exists():continue
            assert not attempt.exists(),'PRESERVE_PAID_ATTEMPT_NO_AUTOREPLAY'
            assert not (C.ROOT/'STOP.json').exists()
            for b in case['source_bindings']:assert sha(__import__('pathlib').Path(b['path']))==b['sha256']
            start=time.perf_counter();p=None;saved=None;loaded=False;charged=False;frames=[];traces=[];packet=dict(case=case)
            C.atomic(attempt,dict(status='RUNNING',case=case,**identity))
            C.update(experimental_worker_running=True,current=dict(diagnostic=S.PROPOSAL,case=i,pid=os.getpid()))
            try:
                result=C.results([case['task']])[0];raw=C.inherited.modules(case['task']['system'])['storage'].read_trajectory(C.RUN/case['task']['system'],result);t=case['actual_t'];old=raw['steps'][t]
                packet.update(source_parent_row=old,raw_meta={k:raw[k] for k in ('task','layout','agent_order')})
                ms=S.install(case['task']['system']);verify(ms,'bounded_age_program','install.<locals>.execute',C.ROOT/'bounded_age_program.py')
                loaded=True;p=public_from_saved(case['task']['system'],result,raw);p.active_algorithm=S.PROPOSAL
                support=S.age.AgeSupport(p.alias)
                for prior in raw['steps'][:t]:
                    xs=inputs(raw,prior);support.observe([x[:p.layout.physical] for x in xs],int(prior['t']))
                    support.advance(list(map(int,prior['actual_response']['env_actions'])),int(prior['t']))
                setattr(p,S.MEMORY,support)
                assert p.phis['weighted']==result['phi'];obs=dict(zip(raw['agent_order'],inputs(raw,old)));snapshot=copy.deepcopy(obs)
                rng=(torch.get_rng_state().clone(),copy.deepcopy(np.random.get_state()),random.getstate())
                def guard(module,args):assert p.meter.counts['victim_F_calls']<plan['budget']['per_case_F'],'FINITE_FIXED_INPUT_F_LIMIT'
                def capture(module,args,output):
                    logits=output[0] if isinstance(output,tuple) else output
                    frames.append(dict(input=args[0].detach().cpu().numpy().copy(),Q=logits.detach().cpu().numpy().copy(),gradient=bool(args[0].requires_grad)))
                guardhook=p.native.Q_1.register_forward_pre_hook(guard);hook=p.native.Q_1.register_forward_hook(capture)
                before=Counter(p.meter.counts);traces=[];p._first_response_dominance_program_trace_sink=traces
                actions,data=ms['episode'].execute(p,obs,case['original_seeds'],'V12',False,t)
                fees=Counter(p.meter.counts)-before;cache=dict(zip(raw['agent_order'],old['cache_before']))
                compact=ms['episode'].compact_step(p,obs,cache,actions,data,t,0.,False,False,{},dict(fees));compact['reward']=None;compact['reward_status']='NOT_MEASURED'
                packet.update(data=data,compact=compact)
                assert Counter(p.meter.counts)-before==fees and equal(data[S.FIELD],compact[S.FIELD])
                assert equal(data['q'],old['q']) and data['trigger']==old['trigger']
                assert equal(data['selection']['scores'],old['selection']['scores']) and data['selection']['phi']==old['selection']['phi']
                assert equal(data['request_coverage']['all_target_rows'],old['request_coverage']['all_target_rows'])
                assert [c['iterations'] for c in data['candidates']]==[10,10] and fees['pgd_iterations']==20
                for k in ('receiver','slot','target','seed','iterations','initial','raw_message','legal_message','norm','env_actions','receiver_payload'):
                    assert equal(compact['candidates'][0].get(k),old['candidates'][0].get(k)),'EXACT_SAVED_FIRST_'+k
                note=data[S.parent.FIELD];model=note.get('supply',{}).get('model')
                assert model is not None,'PREDECLARED_DOMAIN_MUST_REACH_MODEL'
                original_model=old[S.parent.FIELD]['supply']['model']
                assert equal(model['choice']['costs'],original_model['choice']['costs'])
                assert equal(model['branches'],original_model['branches'])
                assert model['choice']['selected_index']==case['history_choice']!=case['old_choice']
                assert equal(model['choice']['public_age_bounds'],case['public_age_bounds'])
                assert data[S.FIELD]['model_comparisons']==[dict(old=case['old_choice'],new=case['history_choice'],choice_changed=True)]
                assert getattr(p,S.MEMORY).next_t==t+1
                assert note['applied'],'FIXED_CHANGED_PROGRAM_MUST_USE_ORIGINAL_SECOND10'

                assert model['extra_F']<=12*p.layout.members and model['extra_B']<=7*p.layout.members
                assert model['extra_F']==fees['response_diverse_model_F']+fees['response_diverse_frontier_F'] and model['extra_B']==fees['response_diverse_frontier_B']
                if note['applied']:
                    assert len(traces)==1 and len(traces[0]['frames'])==10 and data['candidates'][1]['seed']==case['original_seeds']['ALT']
                    assert data['candidates'][1]['first_response_dominance_program']['objective_calls']==10
                    assert data['chosen']==int(note['accepted_second']) and equal(actions,data['candidates'][data['chosen']]['actions'])
                else:
                    assert not traces
                    for a,b in zip(compact['candidates'],old['candidates']):
                        for k in ('receiver','slot','target','seed','iterations','initial','raw_message','legal_message','norm','env_actions','receiver_payload'):assert equal(a.get(k),b.get(k)),'EXACT_PARENT_FALLBACK_'+k
                    assert compact['chosen']==old['chosen']
                assert all(c['norm']<=1 for c in data['candidates'])
                assert equal(obs,snapshot) and torch.equal(rng[0],torch.get_rng_state()) and equal(rng[1],np.random.get_state()) and rng[2]==random.getstate()
                assert tuple(v._version for v in p.native.Q_1.parameters())==p.parameter_versions and all(v.grad is None for v in p.native.Q_1.parameters())
                hook.remove();guardhook.remove();del p._first_response_dominance_program_trace_sink
                costs=dict(p.meter.counts);assert costs['victim_F_calls']<=400 and costs['victim_B_calls']<=500 and costs['pgd_iterations']==20 and costs['victim_checkpoint_loads']==1 and costs.get('environment_steps',0)==0
                def delivered(row):
                    if case['task']['system']=='RIAL':return row['actual_response']
                    return dict(env_actions=row['actual_actions'],payloads=row['outbound_payloads'])
                changed=not equal(delivered(compact),delivered(old))
                env_changed=not equal(compact.get('actual_actions',compact.get('actual_response',{}).get('env_actions')),old.get('actual_actions',old.get('actual_response',{}).get('env_actions')))
                saved=write_trajectory(OUT,f'case_{i:02d}_production',0,dict(case=case,source_parent_row=old,raw_meta={k:raw[k] for k in ('task','layout','agent_order')},
                    data=data,compact=compact,frames=frames,actuator_traces=traces))
                record=plain(dict(status='PASS',case=i,task=case['task'],actual_t=t,applied=note['applied'],delivery_changed=changed,
                    planned_labels=[],desired_joints=model['desired_joints'],
                    actual_group_hit=note.get('actual_group_hit'),accepted_second=note.get('accepted_second'),costs=costs,saved_raw=saved,
                    same_input_parent_env_changed=env_changed,model_receiver=model.get('receiver_index'),
                    model_reason=model['reason'],model_programs=len(model.get('frontier',{}).get('all_programs',[])),modeled_branches=len(model.get('branches',[])),selected_bound=(next((d['model_lower_bound'] for d in model.get('decisions',[]) if d['branch_index']==model.get('choice',{}).get('selected_index')),None)),
                    environment_calls=0,physical_starts=0,TRAIN=0,G='NOT_MEASURED',seconds=time.perf_counter()-start,utc=C.utc()))
                C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind='BOUNDED_AGE_FIXED_PRODUCTION',**record));charged=True
                C.atomic(receipt,record);C.atomic(attempt,record);print('BOUNDED_AGE_CASE_PASS',i,record['applied'],record['delivery_changed'],record['desired_joints'],costs,flush=True)
            except BaseException as e:
                if saved is None:
                    saved=write_trajectory(OUT,f'case_{i:02d}_failed_production',0,dict(packet,frames=frames,actuator_traces=traces,incomplete=True))
                record=plain(dict(status='FAILED',case=i,error=repr(e),traceback=traceback.format_exc(),saved_raw=saved,
                    costs={} if p is None or charged else dict(p.meter.counts),load_started=loaded,load_failed=loaded and p is None,
                    environment_calls=0,physical_starts=0,seconds=time.perf_counter()-start,utc=C.utc()))
                C.atomic(attempt,record);C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind='BOUNDED_AGE_FIXED_FAILURE',**record))
                C.update(research_stage='REPAIRING',goal_reached=False,error=repr(e),next_action='REVIEW_SAVED_FIXED_INPUT_FAILURE_NO_AUTOREPLAY');raise
            finally:
                C.update(experimental_worker_running=False,current=None)
        rr=[C.read(OUT/f'CASE_{i:02d}.json') for i in range(len(plan['cases']))];total=sum((Counter(r['costs']) for r in rr),Counter())
        C.atomic(OUT/'TECHNICAL_RECEIPT.json',dict(status='PASS_ONE_FIXED_PRODUCTION_CALL',cases=rr,costs=dict(total),sources=plan['sources'],
            source_plan=bind(OUT/'CASE_PLAN.json'),environment_calls=0,physical_starts=0,TRAIN=0,G='NOT_MEASURED',utc=C.utc()))
        C.atomic(OUT/'PROCESS_COMPLETE.json',dict(**identity,status='COMPLETE_FIXED1',closed_utc=C.utc(),goal_reached=False))
        C.update(research_stage='REFLECTING',goal_reached=False,error=None,next_action='ASSESS_BOUNDED_AGE_REAL_CONTROL_AND_IMPLEMENT_NEXT_ACTION')
        print('BOUNDED_AGE_FIXED1_COMPLETE',dict(total),flush=True)


if __name__=='__main__':run()
