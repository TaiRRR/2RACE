import copy,importlib,json,time
from pathlib import Path
import numpy as np
import torch
from collections import Counter
import context as C
from bootstrap import immutable
from cold_scope import geometry_with_cold_scope

ROOT=C.ROOT/'diagnostics/COLD_SCOPE'
DIAG_KIND='COLD_SCOPE'

def freeze():
    if (ROOT/'CASE_FREEZE.json').exists():return C.read(ROOT/'CASE_FREEZE.json')
    ts=C.inherited.tasks(C.read(C.OLD/'SAMPLE_PLAN_LOCK.json')['n_map'],['V05_REFERENCE'])
    ms=C.inherited.modules('RIAL')['storage'];available=[]
    support={(r['system'],r['environment']):r.get('cold',0) for r in C.read(C.ROOT/'PURE_V05_BUDGET_EVIDENCE.json')['rows']}
    for s in C.SYSTEMS:
        for e in C.ENVS:
            if support[s,e]==0:available.append([]);continue
            found=[];seen=set()
            for t in ts:
                if (t['system'],t['environment'])!=(s,e) or t['initial_id'] in seen:continue
                r=C.existing(C.inherited.RUN/s,t);raw=ms.read_trajectory(C.inherited.RUN/s,r)
                for row in raw['steps']:
                    if row['trigger'] and row.get('request_coverage',{}).get('fallback_native_W'):
                        found.append(dict(source_task=t,source_result=r['task']['task_id'],t=row['t'],
                            source_json=r['trajectory_json'],source_npz=r['trajectory_arrays'],initial=t['initial_id']))
                        seen.add(t['initial_id']);break
                if len(found)==2:break
            available.append(found)
    cases=[]
    for k in range(2):
        for found in available:
            if len(found)>k and len(cases)<8:cases.append(found[k])
    record=dict(cases=cases,selection='first cold trigger per original task-order physical initial, round-robin system/environment, maximum8; no reward/hit/geometry selection',
        model_queries_at_freeze=0,environment_queries=0,original_streams_reused=True)
    immutable(ROOT/'CASE_FREEZE.json',record);print('FROZEN_SCOPE_CASES',len(cases));return record

def public_from_saved(system,result,raw):


    ms=C.inherited.modules(system);native_mod=importlib.import_module('frozen_v12.native' if system=='OBS' else 'frozen_rial_v12.native')
    L=native_mod.Layout(**raw['layout']);entry=result['source'];path=ms['models'].PACKAGE/entry['path']
    if path.stat().st_size!=entry['bytes']:raise ValueError('MODEL_SOURCE_SIZE')
    state=torch.load(path,map_location='cpu',weights_only=True)
    if not all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in state.values()):raise ValueError('MODEL_DTYPE_FINITE')
    cls=importlib.import_module('marl_algs.observation_sharing' if system=='OBS' else 'marl_algs.RIAL')
    native=(cls.ObservationSharing if system=='OBS' else cls.RIAL).__new__(cls.ObservationSharing if system=='OBS' else cls.RIAL)
    native.device=torch.device('cpu');native.env_action_space=L.actions if system=='OBS' else L.env_actions
    native.observation_space=L.width;native.msg_space=L.message;native.hidden_dim=64;native.gamma=.99
    from rial_eval.rng import IsolatedRNG
    with IsolatedRNG(2026092912).use():native.Q_1=native.create_network()
    native.Q_1.load_state_dict(state);native.Q_1.eval().requires_grad_(False)
    meter=ms['models'].Meter();native.Q_1.register_forward_hook(meter.forward)
    native.Q_1.register_forward_pre_hook(ms['models'].validate_tensor)
    p=native_mod.PublicModel(native,L,raw['agent_order'],{},entry['source'],meter)
    p.parameter_versions=tuple(v._version for v in native.Q_1.parameters());p.alias=result['task']['environment'];p.model_id=result['task']['model_id'];p.source=entry
    ms['models'].set_q(p,result['task']['q']);p.active_algorithm='V05_TARGET_MARGIN';meter.add('victim_checkpoint_loads')
    return p

def run():
    clock=time.perf_counter();cases=freeze()['cases'];C.inherited.initialize_cpu();ms=C.inherited.modules('RIAL')['storage'];results=[];current=None;charged=[];cache={};before=Counter()
    try:
        for i,case in enumerate(cases):
            output=ROOT/'cases'/f'case_{i:02d}.json'
            if output.exists():results.append(C.read(output));continue
            current=case;t=case['source_task'];source=C.existing(C.inherited.RUN/t['system'],t);raw=ms.read_trajectory(C.inherited.RUN/t['system'],source)
            key=(t['system'],t['environment'],t['model_id'])
            if key not in cache:
                load_start=time.perf_counter();cache[key]=public_from_saved(t['system'],source,raw)
                C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind=DIAG_KIND+'_MODEL_LOAD',identity=key,
                    costs=dict(cache[key].meter.counts),seconds=time.perf_counter()-load_start))
            public=cache[key];C.inherited.modules(t['system'])['models'].set_q(public,t['q'])
            if public.phis['weighted']!=source['phi']:raise ValueError('SOURCE_PHI_CONFLICT')
            before=Counter(public.meter.counts);started=time.perf_counter();row=next(r for r in raw['steps'] if r['t']==case['t'])
            agents=raw['agent_order'];obs={}
            for ri,a in enumerate(agents):obs[a]=np.concatenate([row['physical_observations'][ri],*list(row['cache_before'][ri:]),*list(row['cache_before'][:ri])]).astype(np.float32)
            normal,q=public.normal(obs)
            if not np.array_equal(q,row['q']):raise ValueError('NATIVE_NORMAL_Q_SOURCE_MISMATCH')
            prefix='frozen_v12' if t['system']=='OBS' else 'frozen_rial_v12'
            geom=importlib.import_module(prefix+'.boundary_geometry');attack=importlib.import_module(prefix+'.attack')
            (requests,rows,directions),note=geometry_with_cold_scope(geom.select_geometry,public,obs,q,row['selection']['scores'],row['selection']['phi'],return_direction=True,direction_count=2)
            cs=[];rp=raw['random_plan']['search'][row['t']]
            for k,(req,direction) in enumerate(zip(requests,directions)):
                ri=req['receiver_index'];receiver=public.agents[ri]
                c=attack.constructor(public,obs,receiver,normal,req['slot'],rp['BASE' if k==0 else 'ALT'],20 if len(requests)==1 else 10,
                    'max',target_override=req['target'],target_normal_q=q[ri],initial_delta=direction)
                c.update(receiver=receiver,normal_receiver_input=obs[receiver]);cs.append(c)
            native=importlib.import_module(prefix+'.native')
            normal_sig=native.response(normal,agents,public.layout) if t['system']=='RIAL' else native.response(normal,agents)
            source_c=row['candidates'][0]
            source_cs=row['candidates'] if globals().get('COMPARE_ALL_SOURCE_CANDIDATES',False) else [source_c]
            def old_equal(c):
                from frozen_rial_v12.runtime import equal
                sig=c['signature']['response']
                for sc in source_cs:
                    old_response=sc.get('full_response')
                    if old_response is not None:
                        if equal(sig,old_response):return True
                    else:
                        ri=agents.index(sc['receiver']);source_payloads=copy.deepcopy(normal_sig['payloads']);source_payloads[ri]=sc['receiver_payload'].tolist()
                        if sig['env_actions']==sc['env_actions'] and sig['payloads']==source_payloads:return True
                return False
            from frozen_rial_v12.runtime import equal
            effect=any(c['point'] is not None and not equal(c['signature']['response'],normal_sig) and not old_equal(c) for c in cs)
            artifact=dict(case=case,layout=vars(public.layout),observations=obs,q=q,normal_response=normal_sig,requests=requests,all_rows=rows,
                note=note,candidates=cs,source_candidate=source_c,no_environment_outcome='NOT_MEASURED')
            rj,ra=ms.write_trajectory(ROOT,'scope_'+str(i),0,artifact)
            result=dict(case=i,source_task=t['task_id'],source_initial=t['initial_id'],system=t['system'],environment=t['environment'],
                source_request_keys=[(v['receiver_index'],v['target'],v['slot']) for v in row['request_coverage']['requests']],
                request_keys=[(v['receiver_index'],v['target'],v['slot']) for v in requests],
                extra_requests=len(requests),non_normal_new_response=effect,PGD_iterations=sum(c['iterations'] for c in cs),costs=dict(public.meter.counts-before),
                seconds=time.perf_counter()-started,json=rj,npz=ra,environment_steps=0,environment_reset_clone_restore=0,training_updates=0)
            C.atomic(output,result);results.append(result)
            C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind=DIAG_KIND+'_DIAGNOSTIC',**result));charged.append(i)
            print('SCOPE',i,t['system'],t['environment'],'extra',len(requests),'new_response',effect,flush=True)
        C.atomic(ROOT/'SUMMARY.json',dict(status='COMPLETE_MODEL_ONLY',cases=len(results),extra_requests=sum(r['extra_requests'] for r in results),
            new_response_cases=sum(r['non_normal_new_response'] for r in results),independent_source_initials=len({r['source_initial'] for r in results if r['non_normal_new_response']}),
            rows=results,outcome_queries=0,environment_created=False,decisive_scope='fixed8 inputs only, not a reachability or harm proof'))
    except BaseException as e:
        costs=dict(public.meter.counts-before) if 'public' in locals() else {}
        C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind='FAILED_'+DIAG_KIND+'_DIAG',case=current,costs=costs,seconds=time.perf_counter()-clock,error=repr(e)))
        raise
    finally:C.append(C.ROOT/'TIMING.jsonl',dict(kind=DIAG_KIND+'_DIAG',seconds=time.perf_counter()-clock,nested_case_times_not_additive=True))

if __name__=='__main__':
    import sys
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='run':run()
    else:raise ValueError('freeze or run')
