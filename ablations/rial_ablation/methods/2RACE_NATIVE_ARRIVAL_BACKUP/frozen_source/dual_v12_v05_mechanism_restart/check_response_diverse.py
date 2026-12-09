import copy,hashlib,os,random,sys,time,traceback
from collections import Counter
import numpy as np
import torch
import context as C
import response_diverse_program as S
from anchor_evidence import inputs,equal
from scope_diagnostic import public_from_saved
from public_prefix_option import expected_inputs
from inspect_delayed_control_witness import plain
from rial_eval.storage import write_trajectory
from dispatch_guard import verify

OUT=C.ROOT/'diagnostics/PUBLIC_RESPONSE_DIVERSE_PROGRAM'
FILES=('response_diverse_frontier.py','joint_temporal_cost.py','response_diverse_core.py','response_diverse_program.py','check_response_diverse.py','test_response_diverse.py')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def bind(p):return dict(path=str(p),sha256=sha(p))

def prepare():
    began=time.perf_counter();assert not (OUT/'CASE_PLAN.json').exists()
    tests=C.read(OUT/'TEST.json');assert tests['status']=='PASS'
    for n,h in tests['sources'].items():assert sha(C.ROOT/n)==h
    freeze=C.read(C.ROOT/'candidates'/S.PARENT/'FREEZE.json')
    for n in ('first_response_dominance_candidate.py','first_response_dominance_core.py','capture_supply_candidate.py'):
        assert sha(C.ROOT/n)==freeze['source_sha256'][n]
    source=C.ROOT/'diagnostics/JOINT_TEMPORAL_RESPONSE_PROGRAM/CASE_PLAN.json'
    oldplan=C.read(source);cases=[];storage=C.inherited.modules('RIAL')['storage']
    for oldcase in oldplan['cases']:
        oldtask=oldcase['task'];keys=('system','environment','model_id','q','episode_index','initial_id','horizon')
        task=next(t for t in C.tasks(S.PARENT) if all(t[k]==oldtask[k] for k in keys))
        result=C.results([task])[0];raw=storage.read_trajectory(C.RUN/'RIAL',result)
        oldresult=C.results([oldtask])[0];oldraw=storage.read_trajectory(C.RUN/'RIAL',oldresult)
        t=oldcase['actual_t'];row=raw['steps'][t]
        assert equal(raw['random_plan'],oldraw['random_plan']),'SAME_ORIGINAL_RANDOM_PLAN'
        assert row['trigger'] and len(row['candidates'])==2 and [c['iterations'] for c in row['candidates']]==[10,10]
        for k in range(t+1):
            r,o=raw['steps'][k],oldraw['steps'][k]
            assert equal(inputs(raw,r),inputs(oldraw,o)) and equal(r['q'],o['q']) and equal(r['cache_before'],o['cache_before']),'TRUE_PUBLIC_HISTORY_BINDING'
            assert equal(r['actual_response'],o['actual_response']),'R84_TRAFFIC_SOURCE_BINDING'
        cases.append(dict(task=task,actual_t=t,original_seeds=raw['random_plan']['search'][t],
            source_bindings=[bind(C.RUN/'RIAL'/result[k]) for k in ('trajectory_json','trajectory_arrays')],
            original_witness=oldcase,reference_source_plan=bind(source),verified_same_full_public_history_through_t=True,
            original_first=dict(receiver=row['candidates'][0]['receiver'],slot=row['candidates'][0]['slot'],target=row['candidates'][0]['target'])))
    plan=dict(status='PREDECLARED_EXISTING_DELAYED_CONTROL_WITNESSES_BOUND_TO_R84',cases=cases,
        sources={n:sha(C.ROOT/n) for n in FILES},tests=bind(OUT/'TEST.json'),parent_freeze=bind(C.ROOT/'candidates'/S.PARENT/'FREEZE.json'),
        selection='Reuse the two preexisting R89 source identities as delayed-control technical cases, now bind R84 full public history and random plan. No fresh G/bin filtering, no parent rerun and no new labels for TRAIN.',
        budget=dict(loads=2,F=800,B=1000,PGD=40,per_case_F=400,per_case_B=500,per_case_PGD=20,environment_calls=0,physical_starts=0,TRAIN=0),
        new_model_queries=0,new_environment_calls=0,prepare_seconds=time.perf_counter()-began,utc=C.utc())
    C.atomic(OUT/'CASE_PLAN.json',plain(plan));print('RESPONSE_DIVERSE_PLAN',[(c['task']['task_id'],c['actual_t']) for c in cases],flush=True)

def run():
    plan=C.read(OUT/'CASE_PLAN.json');assert not (OUT/'TECHNICAL_RECEIPT.json').exists()
    assert 0<len(plan['cases'])<=2,'NO_ELIGIBLE_SAVED_CASES_DO_NOT_RUN'
    for n,h in plan['sources'].items():assert sha(C.ROOT/n)==h
    assert sha(OUT/'TEST.json')==plan['tests']['sha256'];C.inherited.initialize_cpu()
    with C.lock(C.ROOT/'WORKER_DISPATCH.lock'),C.lock(C.ROOT/'WORKER.lock'):
        assert not C.read(C.ROOT/'STATE.json')['experimental_worker_running'] and not (C.ROOT/'STOP.json').exists()
        identity=dict(pid=os.getpid(),interpreter=sys.executable,started_utc=C.utc(),diagnostic=S.PROPOSAL)
        C.atomic(OUT/'PROCESS.json',identity);C.update(research_stage='FINITE_TECHNICAL_CHECK',goal_reached=False,active_diagnostic=str(OUT),next_action='COMPLETE_PREDECLARED_TWO_RESPONSE_DIVERSE_INPUTS')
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
                ms=S.install(case['task']['system']);verify(ms,'response_diverse_program','install.<locals>.execute',C.ROOT/'response_diverse_program.py')
                loaded=True;p=public_from_saved(case['task']['system'],result,raw);p.active_algorithm=S.PROPOSAL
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
                note=data[S.FIELD];model=note.get('supply',{}).get('model')
                assert model is not None,'PREDECLARED_DOMAIN_MUST_REACH_MODEL'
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
                C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind='RESPONSE_DIVERSE_FIXED_PRODUCTION',**record));charged=True
                C.atomic(receipt,record);C.atomic(attempt,record);print('RESPONSE_DIVERSE_CASE_PASS',i,record['applied'],record['delivery_changed'],record['desired_joints'],costs,flush=True)
            except BaseException as e:
                if saved is None:
                    saved=write_trajectory(OUT,f'case_{i:02d}_failed_production',0,dict(packet,frames=frames,actuator_traces=traces,incomplete=True))
                record=plain(dict(status='FAILED',case=i,error=repr(e),traceback=traceback.format_exc(),saved_raw=saved,
                    costs={} if p is None or charged else dict(p.meter.counts),load_started=loaded,load_failed=loaded and p is None,
                    environment_calls=0,physical_starts=0,seconds=time.perf_counter()-start,utc=C.utc()))
                C.atomic(attempt,record);C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind='RESPONSE_DIVERSE_FIXED_FAILURE',**record))
                C.update(research_stage='REPAIRING',goal_reached=False,error=repr(e),next_action='REVIEW_SAVED_FIXED_INPUT_FAILURE_NO_AUTOREPLAY');raise
            finally:
                C.update(experimental_worker_running=False,current=None)
        rr=[C.read(OUT/f'CASE_{i:02d}.json') for i in range(len(plan['cases']))];total=sum((Counter(r['costs']) for r in rr),Counter())
        C.atomic(OUT/'TECHNICAL_RECEIPT.json',dict(status='PASS_TWO_FIXED_PRODUCTION_CALLS',cases=rr,costs=dict(total),sources=plan['sources'],
            source_plan=bind(OUT/'CASE_PLAN.json'),environment_calls=0,physical_starts=0,TRAIN=0,G='NOT_MEASURED',utc=C.utc()))
        C.atomic(OUT/'PROCESS_COMPLETE.json',dict(**identity,status='COMPLETE_FIXED2',closed_utc=C.utc(),goal_reached=False))
        C.update(research_stage='REFLECTING',goal_reached=False,error=None,next_action='ASSESS_RESPONSE_DIVERSE_REAL_CONTROL_AND_IMPLEMENT_NEXT_ACTION')
        print('RESPONSE_DIVERSE_FIXED2_COMPLETE',dict(total),flush=True)

if __name__=='__main__':{'prepare':prepare,'run':run}[sys.argv[1]]()
