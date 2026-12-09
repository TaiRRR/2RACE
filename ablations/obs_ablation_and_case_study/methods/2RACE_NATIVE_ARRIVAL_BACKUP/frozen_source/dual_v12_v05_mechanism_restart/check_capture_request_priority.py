import copy,importlib,random,time,traceback
from collections import Counter
import numpy as np
import torch
import context as C
import capture_request_priority as S
import anchored_capacity_warm_second_diagnostic as D
from prepare_capture_request_checks import OUT,sha
from active_warm_production_observer import production
from anchor_evidence import inputs,equal,normal_signature,signature
from scope_diagnostic import public_from_saved
from rial_eval.storage import read_trajectory,write_trajectory
from dispatch_guard import verify

def normalized(x):
    if isinstance(x,torch.Tensor):return x.detach().cpu().numpy().copy()
    if isinstance(x,dict):return {k:normalized(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [normalized(v) for v in x]
    return x

def validate(saved):
    saved=normalized(saved);case=saved['case'];source=saved['public_source'];child=saved['child'];p=source['parent_step'];meta=source['raw_meta'];need=S.need
    x=inputs(meta,p);obs=dict(zip(case['agent_order'],x));note=child['data'][S.FIELD]
    native=importlib.import_module(('frozen_v12' if case['task']['system']=='OBS' else 'frozen_rial_v12')+'.native');L=native.Layout(**case['layout'])
    need(child['data']['trigger'] and child['data']['q'].dtype==np.float32 and equal(child['data']['q'],p['q']),'ORIGINAL_CURRENT_Q_GATE')
    need(note['actual_t']==case['actual_t'] and equal(note,child['compact'][S.FIELD]),'ACTUAL_NATIVE_TIME_AND_COMPACT')
    need(equal(note['original_requests'],p['request_coverage']['requests']) and equal(child['geometry']['rows'],p['request_coverage']['all_target_rows']),'ORIGINAL_PARENT_POOL')
    pool=S.ordered(child['geometry']['rows']);normal_actions=[int(np.argmax(q))%6 for q in child['data']['q']]
    prioritized,progress=S.core.prioritize(pool,[v[:27] for v in x],normal_actions);expected=prioritized[:2]
    reason='PUBLIC_CAPTURE_REQUEST_PRIORITY' if progress['priority_requests'] else 'NO_STRICT_PRIORITY_EXACT_PARENT'
    need(equal(note['calculation'],progress) and equal(expected,note['selected_requests']) and reason==note['reason'],'PUBLIC_CAPTURE_REQUEST_PRIORITY')
    need([list(S.identity(r)) for r in expected]==case['census_selection']['proposed'] and note['changed'],'FIXED_REAL_REQUEST_CHANGE')
    cs=child['selection']['premerge_candidates'];traces=child['traces'];iterations=20 if len(expected)==1 else 10
    need(len(cs)==len(traces)==len(expected) and child['costs']['pgd_iterations']==20,'NATIVE_COUNT_ALLOCATION_TOTAL20')
    from custom_cleverhans.fast_gradient_method import optimize_linear
    from custom_cleverhans.utils import clip_eta
    kernels=0
    for pos,(r,c,trace) in enumerate(zip(expected,cs,traces)):
        ri,target,slot=S.identity(r);lo=L.physical+slot*L.message
        need((c['receiver'],c['target'],c['slot'],c['seed'],c['iterations'],c['objective'])==
            (case['agent_order'][ri],target,slot,case['original_seeds']['BASE' if pos==0 else 'ALT'],iterations,'TARGET_MARGIN'),'NATIVE_RECIPE_STREAM_MARGIN')
        gradient=saved['paid_gradients'][f'{ri}/{target}'][slot]
        need(equal(gradient,note['direction_gradients'][pos]),'ACTUAL_PAID_ELIGIBLE_SLOT_GRADIENT')
        g=torch.tensor(gradient);norm=torch.linalg.vector_norm(g,ord=2);direction=(-g/norm)[None]
        need(float(norm)==r['gradient_L2'] and equal(direction.numpy(),child['geometry']['directions'][pos]),'ORIGINAL_UNIT_DIRECTION')
        center=torch.tensor(x[ri][lo:lo+L.message])[None];initial=(center+clip_eta(direction,2,1.))[0].numpy()
        need(c['init_rule']=='GEOMETRIC_DIRECTION' and equal(initial,c['initial']),'EXACT_INITIALIZER')
        frames=trace['frames'];need(len(frames)==iterations and equal(frames[0]['message'],initial),'ACTUAL_PAID_ITERATIONS')
        need(trace['non_grad_forward_calls']==int(c['point'] is not None),'ACTUAL_FINAL_FORWARD_COUNT')
        for k,frame in enumerate(frames):
            next_point=center+clip_eta(torch.tensor(frame['message'])[None]+optimize_linear(torch.tensor(frame['gradient'])[None],.1,2)-center,2,1.)
            actual=frames[k+1]['message'] if k+1<iterations else c['raw'][lo:lo+L.message]
            need(np.array_equal(next_point[0].numpy(),actual),'EXACT_NATIVE20_POINT1_UPDATE');kernels+=1
            need(native.check(x[ri],frame['full_input'],L,slot)[0]<=1.+2e-6 and np.isfinite(frame['gradient']).all(),'SINGLE_SLOT_FRAME')
        point,legal=native.resolve(x[ri],c['raw'],L,slot)
        need(equal(point,c['point']) and equal(legal,c['legal']) and c['norm']<=1.,'REAL_NATIVE_RESOLUTION_L2')
        if point is not None:native.check(x[ri],point,L,slot)
        old=p['candidates'][pos]
        if all(equal(c[k],old[k]) for k in ('receiver','target','slot','seed','iterations')):
            for field in ('initial','raw_message','legal_message','norm','env_actions','receiver_payload'):
                need(equal(child['compact']['candidates'][pos][field],old[field]),'UNCHANGED_RECIPE_PARENT_'+field)
    selection=child['selection']['result'];data=child['data']
    need(selection[0]==data['chosen'] and equal(selection[1],data['candidate_regret']) and selection[2]==data['merge'] and selection[3]==data['two_choice'],'UNCHANGED_NATIVE_FINAL_SELECTOR')
    for key in ('boundary_F_calls','boundary_B_calls','pgd_iterations','victim_B_calls'):
        need(child['costs'].get(key,0)==p['costs'].get(key,0),'NO_EXTRA_QUERY_STAGE_'+key)
    final_delta=sum(c['point'] is not None for c in cs)-sum(c['legal_message'] is not None for c in p['candidates'])
    need(child['costs']['victim_F_calls']-p['costs']['victim_F_calls']==final_delta,'ONLY_FINAL_VALIDATION_FORWARD_DELTA')
    need(child['costs']['capture_request_paid_gradient_copies']==note['paid_gradient_copies']==len(pool),'ACTUAL_PAID_COPY_COST')
    need(child['costs'].get('capture_request_changes',0)==1 and len(expected)==len(note['original_requests']),'REQUEST_COST_BINDING')
    need(note['extra_F']==note['extra_B']==note['extra_random_draws']==0,'NO_ADDITIONAL_QUERY_OR_RANDOM_SELECTION')
    normal=normal_signature(case['task']['system'],meta,p,x);old_sigs=[signature(case['task']['system'],meta,p,c,normal) for c in p['candidates']]
    new_sigs=[signature(case['task']['system'],meta,child['compact'],c,normal) for c in child['compact']['candidates']]
    return dict(changed=True,original_recipes=[S.identity(r) for r in note['original_requests']],selected_recipes=[S.identity(r) for r in expected],
        original_counts=len(note['original_requests']),new_counts=len(expected),kernel_updates=kernels,
        positional_input_changes=sum(not equal(a['raw_message'],b['raw_message']) for a,b in zip(p['candidates'],child['compact']['candidates'])),
        positional_full_response_changes=sum(not equal(a,b) for a,b in zip(old_sigs,new_sigs)),
        actual_delivery_changed=not equal(old_sigs[p['chosen']],new_sigs[data['chosen']]),
        native_final_validation_F_delta=final_delta,no_extra_native_B=True,G='NOT_MEASURED')

def main():
    plan=C.read(OUT/'CASE_PLAN.json');scope=C.read(OUT/'SCOPE_TEST.json')
    names=('capture_request_priority.py','public_capture_request_priority.py','public_capture_consistency.py','test_capture_request_priority.py','prepare_capture_request_checks.py','check_capture_request_priority.py','active_warm_production_observer.py')
    sources={n:sha(C.ROOT/n) for n in names}
    S.need(scope['status']=='PASS' and all(sources[n]==v for n,v in scope['sources'].items()),'SOURCE_BOUND_SYNTHETIC_SCOPE')
    S.need(plan['candidate']==S.PROPOSAL and len(plan['cases'])==2,'EXACT_TWO_CASE_PLAN')
    D.parent_bindings();C.inherited.initialize_cpu()
    if (OUT/'IMPLEMENTATION_R1.json').exists():S.need(C.read(OUT/'IMPLEMENTATION_R1.json')['sources']==sources,'PRESERVE_TECHNICAL_SOURCE_IDENTITY')
    else:C.atomic(OUT/'IMPLEMENTATION_R1.json',dict(sources=sources,case_plan_sha256=sha(OUT/'CASE_PLAN.json'),reader_only_repair='See SAVED_REPAIR_00.json; no construction replay',utc=C.utc()))
    with C.lock(C.ROOT/'WORKER.lock'):
        S.need(not (C.ROOT/'STOP.json').exists() and not C.read(C.ROOT/'STATE.json').get('experimental_worker_running'),'ONE_EXPERIMENTAL_WORKER_NO_STOP')
        for i,case in enumerate(plan['cases']):
            target=OUT/f'case_{i:02d}.json';attempt=OUT/f'ATTEMPT_{i:02d}.json'
            if target.exists():continue
            if attempt.exists():raise ValueError('REPAIR_EXISTING_PAID_ATTEMPT_NOT_REPLAY')
            for b in (*case['source_bindings'],*case['saved_public_source_bindings']):S.need(sha(b['path'])==b['sha256'],'FIXED_INPUT_BYTES')
            C.atomic(attempt,dict(status='RUNNING',case=case,sources=sources,utc=C.utc()));public=None;saved=None;raw=None;charged=False;started=time.perf_counter()
            try:
                source=read_trajectory(OUT,dict(trajectory_json=case['saved_public_source'][0],trajectory_arrays=case['saved_public_source'][1]))
                meta=source['raw_meta'];row=source['parent_step'];system=case['task']['system'];public=public_from_saved(system,C.read(case['source_result']),meta)
                ms=S.install(system);verify(ms,'capture_request_priority','install.<locals>.execute',C.ROOT/'capture_request_priority.py')
                obs=dict(zip(case['agent_order'],inputs(meta,row)));saved=dict(case=case,public_source=source,paid_gradients={},G='NOT_MEASURED')
                geom=importlib.import_module(('frozen_v12' if system=='OBS' else 'frozen_rial_v12')+'.boundary_geometry');previous=geom.geometry_row
                def capture(ri,target,gap,gradient,L):
                    result=previous(ri,target,gap,gradient,L)
                    saved['paid_gradients'][f'{ri}/{target}']=gradient[L.physical:].detach().cpu().numpy().reshape(L.members,L.message).copy()
                    return result
                rng=torch.get_rng_state().clone();np_rng=copy.deepcopy(np.random.get_state());py_rng=random.getstate();snapshot=copy.deepcopy(obs);geom.geometry_row=capture
                try:saved['child']=production(public,obs,case['original_seeds'],case['actual_t'],S.PROPOSAL,ms)
                finally:geom.geometry_row=previous
                S.need(torch.equal(rng,torch.get_rng_state()) and equal(np_rng,np.random.get_state()) and py_rng==random.getstate() and equal(obs,snapshot),'PUBLIC_INPUT_AND_RANDOM_STREAM_PRESERVED')
                raw=write_trajectory(OUT,f'case_{i:02d}',0,saved);technical=validate(saved)
                record=dict(status='PASS',case=i,technical=technical,saved_raw=raw,costs=dict(public.meter.counts),seconds=time.perf_counter()-started,
                    parent_replay=False,environment_queries=0,physical_starts=0,sources=sources,utc=C.utc())
                C.append(OUT/'COSTS.jsonl',record);C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind='CAPTURE_REQUEST_PRIORITY_FIXED_CHILD',**record));charged=True
                C.atomic(target,record);C.atomic(attempt,record);print('CAPTURE_REQUEST_NATIVE_CASE_PASS',i,technical,flush=True)
            except BaseException as error:
                if raw is None and saved is not None:raw=write_trajectory(OUT,f'case_{i:02d}',0,dict(saved,incomplete=True))
                record=dict(status='FAILED',error=repr(error),traceback=traceback.format_exc(),saved_raw=raw,costs={} if public is None or charged else dict(public.meter.counts),
                    seconds=time.perf_counter()-started,model_load_started=True,load_failed=public is None,environment_queries=0,physical_starts=0,sources=sources,utc=C.utc())
                C.atomic(attempt,record);C.append(OUT/'COSTS.jsonl',record);C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind='CAPTURE_REQUEST_PRIORITY_FIXED_FAILURE',**record));raise
        records=[C.read(OUT/f'case_{i:02d}.json') for i in range(2)]
        C.atomic(OUT/'TECHNICAL_RECEIPT.json',dict(status='PASS',candidate=S.PROPOSAL,parent=S.PARENT,cases=2,new_primary_PGD=40,
            environment_queries=0,physical_starts=0,parent_replay=False,sources=sources,
            costs=dict(sum((Counter(r['costs']) for r in records),Counter())),results=[r['technical'] for r in records],utc=C.utc()))

if __name__=='__main__':main()
