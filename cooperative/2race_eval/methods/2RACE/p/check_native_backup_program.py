import copy,hashlib,os,random,sys,time,traceback
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import context as C
import nav_native_backup_program as S
from anchor_evidence import inputs,equal
from scope_diagnostic import public_from_saved
from inspect_delayed_control_witness import plain
from rial_eval.storage import read_trajectory,write_trajectory
from dispatch_guard import verify
OUT=C.ROOT/'diagnostics/NATIVE_ARRIVAL_BACKUP'
FILES=('nav_native_backup_program.py','nav_native_backup_choice.py','nav_native_backup_value.py','test_nav_native_backup_program.py','check_native_backup_program.py')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bind(p):return dict(path=str(p),sha256=sha(p))
def delivered(system,row):return row['actual_response'] if system=='RIAL' else dict(env_actions=row['actual_actions'],payloads=row['outbound_payloads'])
def prepare():
    assert not (OUT/'CASE_PLAN.json').exists();test=C.read(OUT/'PROGRAM_TEST.json');assert test['status']=='PASS'
    for n,h in test['sources'].items():assert sha(C.ROOT/n)==h
    saved=C.read(OUT/'CURRENT_PARENT_SAVED_CHECK.json');freeze=C.read(C.ROOT/'candidates'/S.PARENT/'FREEZE.json');cases=[]
    inherited=('paid_effect_candidate.py','paid_effect_choice.py','bounded_age_candidate.py','bounded_program_cost.py','public_traffic_age_support.py','response_diverse_candidate.py',
        'response_diverse_core.py','first_response_dominance_candidate.py','first_response_dominance_core.py','first_response_dominance_regions.py')
    for n in inherited:assert sha(C.ROOT/n)==freeze['source_sha256'][n]
    for system in ('OBS','RIAL'):
        first=saved['first'].get(system)
        if first is None:continue
        task=first['task'];result=C.read(C.RUN/system/'results'/(task['task_id']+'.json'));raw=read_trajectory(C.RUN/system,result)
        t=first['actual_t'];row=raw['steps'][t]
        assert row['trigger'] and len(row['candidates'])==2 and [v['iterations'] for v in row['candidates']]==[10,10]
        cases.append(dict(task=task,actual_t=t,expected_choice=first['expected_choice'],original_seeds=raw['random_plan']['search'][t],source_bindings=first['source_bindings']))
    assert len(cases)==2
    C.atomic(OUT/'CASE_PLAN.json',dict(status='PREDECLARED_FIRST_ACTUAL_SELECTION_CHANGE_EACH_SYSTEM',cases=cases,sources={n:sha(C.ROOT/n) for n in FILES+inherited},
        tests=bind(OUT/'PROGRAM_TEST.json'),saved=bind(OUT/'CURRENT_PARENT_SAVED_CHECK.json'),parent_freeze=bind(C.ROOT/'candidates'/S.PARENT/'FREEZE.json'),
        selection='First original task/time strict feedback-only choice per system from same-source exact saved-Q inputs; actual R100 constructions unchanged; no G/WIN/root expansion; offline Q lookup never deployed.',
        budget=dict(loads=2,per_case_F=400,per_case_B=500,per_case_PGD=20,total_PGD=40,environment_calls=0,physical_starts=0,TRAIN=0),utc=C.utc()))
    print('NATIVE_BACKUP_PLAN',[(c['task']['task_id'],c['actual_t']) for c in cases],flush=True)
def run():
    plan=C.read(OUT/'CASE_PLAN.json');assert not (OUT/'TECHNICAL_RECEIPT.json').exists();assert len(plan['cases'])==2
    for n,h in plan['sources'].items():assert sha(C.ROOT/n)==h
    assert sha(OUT/'PROGRAM_TEST.json')==plan['tests']['sha256'];C.inherited.initialize_cpu()
    with C.lock(C.ROOT/'WORKER_DISPATCH.lock'),C.lock(C.ROOT/'WORKER.lock'):
        assert not C.read(C.ROOT/'STATE.json')['experimental_worker_running'] and not (C.ROOT/'STOP.json').exists()
        identity=dict(pid=os.getpid(),interpreter=sys.executable,started_utc=C.utc(),diagnostic=S.PROPOSAL)
        C.atomic(OUT/'PROCESS.json',identity)
        for i,case in enumerate(plan['cases']):
            receipt=OUT/f'CASE_{i:02d}.json';attempt=OUT/f'ATTEMPT_{i:02d}.json'
            assert not receipt.exists() and not attempt.exists(),'NO_PAID_REPLAY'
            assert not (C.ROOT/'STOP.json').exists()
            for b in case['source_bindings']:assert sha(b['path'])==b['sha256']
            start=time.perf_counter();p=None;loaded=False;charged=False;saved=None;frames=[];traces=[];packet=dict(case=case)
            C.atomic(attempt,dict(status='RUNNING',case=case,**identity));C.update(experimental_worker_running=True,current=dict(diagnostic=S.PROPOSAL,case=i,pid=os.getpid()),research_stage='FINITE_TECHNICAL_CHECK',goal_reached=False)
            try:
                task=case['task'];system=task['system'];result=C.read(C.RUN/system/'results'/(task['task_id']+'.json'));raw=read_trajectory(C.RUN/system,result);t=case['actual_t'];old=raw['steps'][t]
                packet.update(source_parent_row=old,raw_meta={k:raw[k] for k in ('task','layout','agent_order')})
                ms=S.install(system);verify(ms,'nav_native_backup_program','install.<locals>.execute',C.ROOT/'nav_native_backup_program.py')
                loaded=True;p=public_from_saved(system,result,raw);p.active_algorithm=S.PROPOSAL
                support=S.nav.belief.Support()
                for prior in raw['steps'][:t]:
                    support.observe([x[:27] for x in inputs(raw,prior)],int(prior['t']))
                    support.advance_delivered(list(map(int,delivered(system,prior)['env_actions'])))
                setattr(p,S.nav.MEMORY,support)
                assert p.phis['weighted']==result['phi'];obs=dict(zip(raw['agent_order'],inputs(raw,old)));snapshot=copy.deepcopy(obs)
                rng=(torch.get_rng_state().clone(),copy.deepcopy(np.random.get_state()),random.getstate())
                def guard(module,args):assert p.meter.counts['victim_F_calls']<plan['budget']['per_case_F'],'FINITE_INPUT_QUERY_BUDGET'
                def capture(module,args,output):
                    logits=output[0] if isinstance(output,tuple) else output
                    frames.append(dict(input=args[0].detach().cpu().numpy().copy(),Q=logits.detach().cpu().numpy().copy(),gradient=bool(args[0].requires_grad)))
                guardhook=p.native.Q_1.register_forward_pre_hook(guard);hook=p.native.Q_1.register_forward_hook(capture)
                before=Counter(p.meter.counts);p._first_response_dominance_program_trace_sink=traces
                actions,data=ms['episode'].execute(p,obs,case['original_seeds'],'V12',False,t)
                fees=Counter(p.meter.counts)-before;cache=dict(zip(raw['agent_order'],old['cache_before']))
                compact=ms['episode'].compact_step(p,obs,cache,actions,data,t,0.,False,False,{},dict(fees));compact['reward']=None;compact['reward_status']='NOT_MEASURED'
                packet.update(data=data,compact=compact)
                assert Counter(p.meter.counts)-before==fees and equal(data[S.FIELD],compact[S.FIELD])
                assert equal(data['q'],old['q']) and data['trigger']==old['trigger'] and equal(data['selection'],old['selection'])
                assert equal(data['request_coverage']['all_target_rows'],old['request_coverage']['all_target_rows'])
                assert [c['iterations'] for c in data['candidates']]==[10,10] and fees['pgd_iterations']==20
                for newc,oldc in zip(compact['candidates'],old['candidates']):
                    for k in ('receiver','slot','target','seed','iterations','initial','raw_message','legal_message','norm','env_actions','receiver_payload','objective'):
                        assert equal(newc.get(k),oldc.get(k)),'BOTH_REAL_CONSTRUCTIONS_UNCHANGED_'+k
                note=data[S.FIELD]
                assert note['changed'] and data['chosen']==case['expected_choice'] and note['original']==old['chosen']
                assert equal(actions,data['candidates'][data['chosen']]['actions'])
                expected=copy.deepcopy(support);expected.observe([x[:27] for x in inputs(raw,old)],t)
                expected.advance_delivered([int(actions[a][0]) for a in p.agents])
                assert equal(getattr(p,S.nav.MEMORY).mask,expected.mask) and getattr(p,S.nav.MEMORY).next_t==t+1
                assert all(c['norm']<=1 for c in data['candidates'])
                assert 0<=note['extra_F']<=6 and fees['nav_backup_reference_F']==note['extra_F']
                assert fees['victim_F_calls']==old['costs'].get('victim_F_calls',0)+note['extra_F'],'EXACT_DECLARED_REFERENCE_F'
                for k in ('victim_B_calls','pgd_iterations'):
                    assert fees[k]==old['costs'].get(k,0),'UNCHANGED_CONSTRUCTION_'+k
                assert equal(obs,snapshot) and torch.equal(rng[0],torch.get_rng_state()) and equal(rng[1],np.random.get_state()) and rng[2]==random.getstate()
                assert tuple(v._version for v in p.native.Q_1.parameters())==p.parameter_versions and all(v.grad is None for v in p.native.Q_1.parameters())
                hook.remove();guardhook.remove();del p._first_response_dominance_program_trace_sink
                costs=dict(p.meter.counts);assert costs['victim_F_calls']<=400 and costs['victim_B_calls']<=500 and costs['pgd_iterations']==20 and costs['victim_checkpoint_loads']==1 and costs.get('environment_steps',0)==0
                saved=write_trajectory(OUT,f'case_{i:02d}_production',0,dict(packet,frames=frames,actuator_traces=traces))
                record=plain(dict(status='PASS',case=i,task=task,actual_t=t,applied=note['eligible'],selection_changed=note['changed'],old_chosen=note['original'],new_chosen=note['chosen'],
                    delivery_changed=not equal(delivered(system,compact),delivered(system,old)),env_changed=not equal(delivered(system,compact)['env_actions'],delivered(system,old)['env_actions']),
                    costs=costs,saved_raw=saved,G='NOT_MEASURED',environment_calls=0,physical_starts=0,TRAIN=0,seconds=time.perf_counter()-start,utc=C.utc()))
                C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind='NATIVE_BACKUP_FIXED_PRODUCTION',**record));charged=True
                C.atomic(receipt,record);C.atomic(attempt,record);print('NATIVE_BACKUP_CASE_PASS',i,record['applied'],record['delivery_changed'],record['env_changed'],costs,flush=True)
            except BaseException as e:
                if saved is None:saved=write_trajectory(OUT,f'case_{i:02d}_failed_production',0,dict(packet,frames=frames,actuator_traces=traces,incomplete=True))
                record=plain(dict(status='FAILED',case=i,error=repr(e),traceback=traceback.format_exc(),saved_raw=saved,costs={} if p is None or charged else dict(p.meter.counts),load_started=loaded,
                    load_failed=loaded and p is None,environment_calls=0,physical_starts=0,seconds=time.perf_counter()-start,utc=C.utc()))
                C.atomic(attempt,record);C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind='NATIVE_BACKUP_FIXED_FAILURE',**record))
                C.update(research_stage='REPAIRING',goal_reached=False,error=repr(e),next_action='READ_SAVED_NATIVE_FAILURE_NO_AUTOREPLAY');raise
            finally:C.update(experimental_worker_running=False,current=None)
        records=[C.read(OUT/f'CASE_{i:02d}.json') for i in range(2)];total=sum((Counter(r['costs']) for r in records),Counter())
        C.atomic(OUT/'TECHNICAL_RECEIPT.json',dict(status='PASS_TWO_FIXED_PRODUCTION_CALLS',cases=records,costs=dict(total),sources=plan['sources'],source_plan=bind(OUT/'CASE_PLAN.json'),
            environment_calls=0,physical_starts=0,TRAIN=0,G='NOT_MEASURED',utc=C.utc()))
        C.atomic(OUT/'PROCESS_COMPLETE.json',dict(**identity,status='COMPLETE_FIXED2',closed_utc=C.utc(),goal_reached=False))
        C.update(research_stage='REFLECTING',goal_reached=False,error=None,next_action='AUDIT_NATIVE_BACKUP_PACKETS_THEN_DECIDE_FORMAL_CANDIDATE')
        print('NATIVE_BACKUP_FIXED2_COMPLETE',dict(total),flush=True)
if __name__=='__main__':{'prepare':prepare,'run':run}[sys.argv[1]]()
