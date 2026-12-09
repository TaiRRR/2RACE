import sys
from pathlib import Path
if '--syntax-only' in sys.argv:
    import ast,hashlib,json
    root=Path(__file__).resolve().parent;out=root/'diagnostics/COLD_GLOBAL_NEAREST_MARGIN';out.mkdir(parents=True,exist_ok=True)
    sources={}
    for name in ('cold_global_nearest_margin.py','test_cold_global_nearest_margin.py'):
        data=(root/name).read_bytes();ast.parse(data.decode('utf-8'),filename=name);sources[name]=hashlib.sha256(data).hexdigest()
    (out/'AST_RECEIPT.json').write_text(json.dumps(dict(status='PASS_AST_CORE_TEST_ONLY',sources=sources,real_model_queries=0,environment_queries=0)),encoding='utf-8')
    print('GLOBAL_NEAREST_CORE_TEST_AST_PASS');raise SystemExit(0)

import copy,hashlib,importlib,time
from collections import Counter
from unittest.mock import patch
import numpy as np
import torch
import context as C
import cold_global_nearest_margin as S
import test_cold_nearest_target_margin as T
from frozen_rial_v12.runtime import equal,plain
from dispatch_guard import verify

ROOT=C.ROOT/'diagnostics/COLD_GLOBAL_NEAREST_MARGIN'


def behavior(value):
    if isinstance(value,dict):return {k:behavior(v) for k,v in value.items() if k not in ('cold_nearest_target_margin','cold_global_nearest_margin') and 'seconds' not in k}
    if isinstance(value,(tuple,list)):return [behavior(v) for v in value]
    return value


def fixture(system):
    p,obs=T.public_fixture(system)
    class Net(torch.nn.Module):
        def forward(self,x):
            L=p.layout;nq=L.actions if system=='OBS' else L.q_outputs
            marker=x[0];z=x[L.physical:L.physical+L.message]
            q=x.new_full((nq,),-100.)
            q[0]=-20.+16.*marker+(4.-3.*marker)*z[0]+100.*marker*z.square().sum();q[-1]=0.
            return (q,x[:L.message]) if system=='OBS' else q
    net=Net().eval().requires_grad_(False);p.native.Q_1=net;p.parameter_versions=()
    def counter(mod,args,out):
        q=out[0] if isinstance(out,tuple) else out;p.meter.add('synthetic_F_calls')
        if q.requires_grad:q.register_hook(lambda g:p.meter.add('synthetic_B_calls'))
    net.register_forward_hook(counter)
    for i,a in enumerate(p.agents):obs[a][0]=(0.,1.,.5)[i]
    return p,obs


def main():
    C.inherited.initialize_cpu();started=time.perf_counter();checks=[];meters=[]
    sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in ('cold_global_nearest_margin.py','test_cold_global_nearest_margin.py')}
    old=C.read(C.ROOT/'diagnostics/COLD_NEAREST_TARGET_MARGIN/TEST_RECEIPT.json')
    if old['source_sha256']!=hashlib.sha256((C.ROOT/'cold_nearest_target_margin.py').read_bytes()).hexdigest():raise ValueError('SOURCE_BOUND_IMMUTABLE_R28_COMPONENT_REQUIRED')
    attempts=ROOT/'CHECKS';attempt=attempts/f'attempt_{len(list(attempts.glob("attempt_*"))):03d}'
    for name in sources:C.atomic_bytes(attempt/name,(C.ROOT/name).read_bytes())
    seeds=dict(BASE=7721,ALT=7722,SELECTION=7723)
    try:
        for system in ('OBS','RIAL'):
            ms=S.install(system);p,obs=fixture(system);meters.append(p);prefix='frozen_v12' if system=='OBS' else 'frozen_rial_v12'
            pair=importlib.import_module(prefix+'.request_coverage');native=importlib.import_module(prefix+'.native')
            original_selector=pair.select_actual;p.active_algorithm=S.PARENT;before=Counter(p.meter.counts)
            parent_actions,parent_data=ms['episode'].execute(p,obs,seeds,'V12',False,7);parent_cost=Counter(p.meter.counts)-before
            p.active_algorithm=S.PROPOSAL;before=Counter(p.meter.counts);rng=(np.random.get_state(),torch.get_rng_state().clone());seen=[]
            def spy(q,normal,agents,cs,*args,**kwargs):
                c=cs[0];n=c['cold_global_nearest_margin'];ri=n['chosen_receiver_index']
                assert len(cs)==1 and c['receiver']==p.agents[1] and n['original_W_receiver']==p.agents[0],(len(cs),c['receiver'],n['original_W_receiver'])
                assert n['native_receiver_restored_before_selector'] and equal(c['normal_receiver_input'],obs[c['receiver']])
                assert equal(c['label_q'],q[ri]) and c['seed']==seeds['BASE'] and c['iterations']==20


                counts_before=Counter(p.meter.counts);attack=importlib.import_module(prefix+'.attack')
                try:attack.constructor(p,obs,n['original_W_receiver'],normal,None,seeds['BASE'],20,'weighted')
                except ValueError as error:assert str(error)=='ONE_COLD_PARENT_R28_SCOPE_AND_ORIGINAL_BASE_CALL'
                else:raise AssertionError('SECOND_COLD_CONSTRUCTOR_ACCEPTED')
                assert Counter(p.meter.counts)==counts_before
                assert all(equal(c['actions'][a],normal[a]) for a in agents if a!=c['receiver'])
                point,legal=native.resolve(obs[c['receiver']],c['raw'],p.layout,c['slot'])
                assert equal(point,c['point']) and equal(legal,c['legal'])
                expected=native.response(c['actions'],agents) if system=='OBS' else native.response(c['actions'],agents,p.layout)
                assert equal(expected,c['signature']['response']);seen.append((q.copy(),copy.deepcopy(c)))
                return original_selector(q,normal,agents,cs,*args,**kwargs)
            with patch.object(pair,'select_actual',spy):actions,data=ms['episode'].run_episode.__globals__['execute'](p,obs,seeds,'V12',False,7)
            paid=Counter(p.meter.counts)-before;c=data['candidates'][0];n=c['cold_global_nearest_margin']
            assert len(seen)==1 and data['receiver']==p.agents[1] and data['selection']['native_receiver']==p.agents[0]
            assert equal(actions,c['actions']) and equal(data['normal_receiver_input'],obs[p.agents[1]])
            assert data['sent']==int(c['point'] is not None and c['norm']>0)
            assert data['env_changed']==1 and data['full_changed']==1 and parent_data['receiver']==p.agents[0]
            ri=1;actual=int(c['actions'][c['receiver']][0]) if system=='OBS' else native.joint_index(c['actions'][c['receiver']],p.layout)
            assert data['candidate_q']==[float(data['q'][ri,actual])]
            assert data['candidate_regret']==[float(data['q'][ri,int(np.argmax(data['q'][ri]))]-data['q'][ri,actual])]
            assert c['cold_nearest_target_margin']['receiver']==p.agents[1] and c['objective']=='TARGET_MARGIN'
            assert n['global_row']['distance']==4. and n['original_same_receiver_row']['distance']==5.
            for key in ('synthetic_F_calls','synthetic_B_calls','pgd_iterations','pgd_constructs','global_geometry_scans'):
                assert paid[key]==parent_cost[key]
            assert paid['pgd_constructs']==1 and paid['pgd_iterations']==20
            T.paid_sampler_kernel_and_permission(p,obs,c)
            assert equal(rng[0],np.random.get_state()) and torch.equal(rng[1],torch.get_rng_state())
            assert pair.select_actual is original_selector and not hasattr(p,S.SCOPE) and not hasattr(p,S.parent.SCOPE)
            checks.append(system+'_ACTUAL_PAIR_OVERWRITE_RESTORE_BEFORE_ONE_NATIVE_SELECTOR_REAL_GLOBAL_DELIVERY_AND_SAME_PARENT_FEES')
            checks.append(system+'_DUPLICATE_COLD_CONSTRUCTOR_REJECTED_WITH_ZERO_PAID_CALLS_OR_NEW_DRAW')
            p.active_algorithm=S.PROPOSAL;before=Counter(p.meter.counts)
            with patch.object(S,'ENABLED',False):actions,disabled=ms['episode'].execute(p,obs,seeds,'V12',False,7)
            disabled_cost=Counter(p.meter.counts)-before
            assert equal(actions,parent_actions) and equal(behavior(disabled),behavior(parent_data))
            for key in ('synthetic_F_calls','synthetic_B_calls','pgd_iterations'):assert disabled_cost[key]==parent_cost[key]
            checks.append(system+'_DISABLED_FULL_R28_PARENT_INPUT_ACTION_SELECTOR_RNG_BYTES')

            q=data['q'];rows=data['request_coverage']['all_target_rows'];tied=[]
            for row in rows:
                r=dict(row)
                if r['target']==0:r.update(gradient_L2=r['normal_regret']/2.,distance=2.,locally_eligible=False)
                tied.append(r)
            assert S.global_row(q,tied,p.layout)['receiver_index']==0
            zeros=[dict(r,slot=0,gradient_L2=0.,distance=None,locally_eligible=False) for r in rows]
            assert S.global_row(q,zeros,p.layout) is None
            for badq,badrows in ((q.astype(np.float64),rows),(q[:,None],rows),(q,rows[:-1]),(q,[dict(r,gradient_L2=float('nan')) for r in rows])):
                try:S.global_row(badq,badrows,p.layout)
                except ValueError:pass
                else:raise AssertionError('INVALID_GLOBAL_Q_ROWS_SILENTLY_ACCEPTED')
            checks.append(system+'_ALL_RECEIVER_SOURCE_FINITE_COMPLETE_ZERO_AND_NATIVE_AGENT_ORDER_EXACT_TIES')
        for system in ('OBS','RIAL'):
            ms=S.install(system);p,obs=T.public_fixture(system,none=True);meters.append(p);outputs=[]
            for algorithm in (S.PARENT,S.PROPOSAL):
                p.active_algorithm=algorithm;before=Counter(p.meter.counts);actions,data=ms['episode'].execute(p,obs,seeds,'V12',False,8)
                outputs.append((actions,behavior(data),Counter(p.meter.counts)-before))
                if algorithm==S.PROPOSAL:assert not data['candidates'][0]['cold_global_nearest_margin']['applied'] and data['receiver']==data['selection']['native_receiver']
            assert equal(outputs[0][:2],outputs[1][:2])
            for key in ('synthetic_F_calls','synthetic_B_calls','pgd_iterations'):assert outputs[0][2][key]==outputs[1][2][key]
            checks.append(system+'_ALL_GLOBAL_NONE_ORIGINAL_R0_W20_ONCE_SAME_BASE_PARENT_BYTES_FEES')
        for system in ('OBS','RIAL'):
            ms=S.install(system);p,obs=T.public_fixture(system,warm=True);meters.append(p);pair=importlib.import_module(('frozen_v12' if system=='OBS' else 'frozen_rial_v12')+'.request_coverage');geometry=pair.select_geometry
            def sole(*args,**kwargs):
                requests,rows,directions=geometry(*args,**kwargs);return requests[:1],rows,directions[:1]
            for one in (False,True):
                outputs=[]
                with patch.object(pair,'select_geometry',sole if one else geometry):
                    for algorithm in (S.PARENT,S.PROPOSAL):
                        p.active_algorithm=algorithm;before=Counter(p.meter.counts);actions,data=ms['episode'].execute(p,obs,seeds,'V12',False,9)
                        assert data['request_coverage']['requests'] and all('cold_global_nearest_margin' not in c for c in data['candidates'])
                        outputs.append((actions,behavior(data),Counter(p.meter.counts)-before))
                assert equal(outputs[0][:2],outputs[1][:2])
                for key in ('synthetic_F_calls','synthetic_B_calls','pgd_iterations'):assert outputs[0][2][key]==outputs[1][2][key]
            checks.append(system+'_WARM_ONE_AND_TWO_FULL_PARENT_CANDIDATE_SELECTOR_ACTION_BYTES')
        ms=S.install('RIAL');p,obs=fixture('RIAL');meters.append(p);p.active_algorithm=S.PROPOSAL
        pair=importlib.import_module('frozen_rial_v12.request_coverage');geometry=pair.select_geometry;selector=pair.select_actual
        def error_selector(*args,**kwargs):raise ValueError('SYNTHETIC_SELECTOR_ERROR')
        with patch.object(pair,'select_actual',error_selector):
            try:ms['episode'].execute(p,obs,seeds,'V12',False,10)
            except ValueError as error:assert str(error)=='SYNTHETIC_SELECTOR_ERROR'
            else:raise AssertionError('ERROR_NOT_PROPAGATED')
        assert pair.select_geometry is geometry and pair.select_actual is selector and not hasattr(p,S.SCOPE) and not hasattr(p,S.parent.SCOPE)
        assert p.active_algorithm==S.PROPOSAL and not hasattr(p,'_cold_global_nearest_actual_t') and not hasattr(p,'_cold_nearest_target_actual_t')
        for t in (None,True,-1,p.layout.horizon):
            try:ms['episode'].execute(p,obs,seeds,'V12',False,t)
            except ValueError:pass
            else:raise AssertionError('INVALID_TRUE_T_ACCEPTED')
        checks.append('ACTUAL_SELECTOR_ERROR_FINALLY_RESTORES_SCOPE_HANDLERS_AND_TRUE_INTEGER_TIME')
        dispatch=verify(ms,'cold_global_nearest_margin','install.<locals>.execute',C.ROOT/'cold_global_nearest_margin.py')
        record=dict(status='PASS',checks=checks,source_sha256=sources['cold_global_nearest_margin.py'],test_sha256=sources['test_cold_global_nearest_margin.py'],
            parent_source_sha256=old['source_sha256'],parent_actual_margin_source=old['actual_margin_source'],dispatch=dispatch,
            costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),seconds=time.perf_counter()-started,
            real_model_queries=0,environment_queries=0,checkpoint_loads=0,STATE_written=False,worker_lock_taken=False,MAIN_registered=False,snapshots=str(attempt))
        C.atomic(attempt/'RECEIPT.json',plain(record));C.atomic(ROOT/'TEST_RECEIPT.json',plain(record));C.append(C.ROOT/'CHECK_COSTS.jsonl',dict(kind='SYNTHETIC_COLD_GLOBAL_NEAREST_MARGIN',**plain(record)))
        print('COLD_GLOBAL_NEAREST_SYNTHETIC_PASS',len(checks),'0realmodel/env',flush=True)
    except BaseException as error:
        record=dict(status='FAILED',error=repr(error),source_sha256=sources['cold_global_nearest_margin.py'],test_sha256=sources['test_cold_global_nearest_margin.py'],
            costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),seconds=time.perf_counter()-started,real_model_queries=0,environment_queries=0,snapshots=str(attempt))
        C.atomic(attempt/'RECEIPT.json',plain(record));C.append(ROOT/'FAILED_CHECKS.jsonl',plain(record));C.append(C.ROOT/'CHECK_COSTS.jsonl',dict(kind='FAILED_SYNTHETIC_COLD_GLOBAL_NEAREST_MARGIN',**plain(record)));raise


if __name__=='__main__':main()
