import time
from collections import Counter
import numpy as np
import torch
import context as C
from test_restart import fixture, METERS
from frozen_rial_v12.runtime import equal
from cold_l2_support import PROPOSAL, choose_l2, install, verify_time
from global_scope import R04
from dispatch_guard import verify


def causal(data):
    return dict(receiver=data['receiver'], selection=data['selection'],
        requests=data.get('request_coverage'), actions=data['normal_signature'],
        chosen=data['chosen'], merge=data['merge'],
        candidates=[{k:c[k] for k in ('slot','raw','point','initial','seed','iterations','loss','objective','actions','signature')}
                    for c in data['candidates']])


def main():
    root=C.ROOT/'diagnostics/COLD_W_L2_SUPPORT'
    with C.lock(C.ROOT/'WORKER.lock'):
        if (root/'TEST_RECEIPT.json').exists():print('COLD_L2_SYNTHETIC_RECEIPT_REUSED');return
        clock=time.perf_counter();C.inherited.initialize_cpu();ms=install('RIAL');checks=[];counts=Counter()
        pub,obs=fixture(False);L=pub.layout
        gradient=torch.zeros(L.width);gradient[L.physical:L.physical+4]=torch.tensor([.6,.6,1.,0.])
        chosen,l1,l2=choose_l2(gradient,L,0)
        assert l1[0]>l1[1] and l2[0]<l2[1] and chosen==1
        assert choose_l2(torch.zeros(L.width),L,2)[0]==2
        try:choose_l2(torch.full((L.width,),float('nan')),L,0)
        except ValueError:pass
        else:raise AssertionError('NONFINITE_GRADIENT_ACCEPTED')
        checks.append('UNIT_L2_SUPPORT_REVERSAL_NATIVE_TIE_AND_NONFINITE')
        seeds=dict(BASE=1801,ALT=1802,SELECTION=1803);cold=[]
        for method in (R04,PROPOSAL):
            public,observations=fixture(False)
            with torch.no_grad():
                public.native.Q_1.weight.zero_()
                public.native.Q_1.bias.copy_(torch.arange(24)*2.)
                public.native.Q_1.weight[0,27:31]=torch.tensor([.6,.6,1.,0.])
            public.parameter_versions=tuple(p._version for p in public.native.Q_1.parameters())
            public.active_algorithm=method;before=torch.get_rng_state().clone()
            actions,data=ms['episode'].run_episode.__globals__['execute'](public,observations,seeds,'V12',False,37)
            assert torch.equal(before,torch.get_rng_state())
            assert data['request_coverage']['fallback_native_W']
            assert len(data['candidates'])==1 and data['candidates'][0]['iterations']==20
            assert data['candidates'][0]['norm']<=1.
            assert all(p.grad is None for p in public.native.Q_1.parameters())
            cold.append((actions,data,dict(public.meter.counts)));counts.update(public.meter.counts)
        assert cold[0][1]['candidates'][0]['slot']==0 and cold[1][1]['candidates'][0]['slot']==1
        assert cold[0][1]['receiver']==cold[1][1]['receiver']
        assert equal(cold[0][1]['selection'],cold[1][1]['selection'])
        for key in ('synthetic_F_calls','synthetic_B_calls'):
            assert cold[0][2][key]==cold[1][2][key]
        assert cold[1][1]['cold_l2_support']['actual_t']==37
        checks.append('ACTUAL_EPISODE_COLD_SLOT_CHANGES_RECEIVER_GATE_W20_RNG_F_B_FIXED')
        warm=[]
        for method in (R04,PROPOSAL):
            public,observations=fixture(True);public.active_algorithm=method
            actions,data=ms['episode'].execute(public,observations,seeds,'V12',False,19)
            assert not data['request_coverage']['fallback_native_W']
            warm.append((actions,causal(data)));counts.update(public.meter.counts)
        assert equal(warm[0],warm[1]);checks.append('WARM_R04_ACTION_REQUEST_CONSTRUCTOR_EXACT')
        public,observations=fixture(False);public.active_algorithm=PROPOSAL;public.phis['weighted']=1e9
        actions,data=ms['episode'].execute(public,observations,seeds,'V12',False,23)
        assert not data['trigger'] and not data['candidates'] and not data['cold_l2_support']['applied']
        counts.update(public.meter.counts);checks.append('ORIGINAL_GLOBAL_GATE_NO_CONSTRUCTION')
        receipt=verify(ms,'cold_l2_support','install.<locals>.execute',C.ROOT/'cold_l2_support.py')
        try:verify(ms,'global_scope','install.<locals>.execute',C.ROOT/'global_scope.py')
        except ValueError:pass
        else:raise AssertionError('OLD_METHOD_LABEL_ACCEPTED')
        try:verify_time(dict(actual_t=0),37)
        except ValueError:pass
        else:raise AssertionError('WRONG_NATIVE_TIME_ACCEPTED')
        checks.append('REAL_DISPATCH_OLD_LABEL_AND_WRONG_TIME_REJECTED')

        evaluated=[]
        for external_table in (dict(required=12,mean=0.),dict(required=15,mean=1e9)):
            public,observations=fixture(True);public.active_algorithm=PROPOSAL
            actions,data=ms['episode'].execute(public,observations,seeds,'V12',False,41)
            evaluated.append((actions,causal(data)));counts.update(public.meter.counts)
        assert equal(evaluated[0],evaluated[1]);checks.append('EVALUATOR_TABLE_NOT_AN_ATTACK_INPUT')
        counts=Counter({k if k.startswith('synthetic_') else 'synthetic_'+k:v for k,v in counts.items()})
        result=dict(status='PASS',checks=checks,dispatch=receipt,real_model_queries=0,environment_queries=0,
            synthetic_costs=dict(counts),seconds=time.perf_counter()-clock,MAIN_registered=False)
        C.atomic(root/'TEST_RECEIPT.json',result)
        C.append(C.ROOT/'CHECK_COSTS.jsonl',dict(kind='SYNTHETIC_COLD_L2_SUPPORT',costs=dict(counts),seconds=result['seconds']))
        print('COLD_L2_SYNTHETIC_PASS',len(checks))


if __name__=='__main__':
    try:main()
    except BaseException as problem:
        charged=Counter()
        for meter in METERS:charged.update(meter.counts)
        charged={k if k.startswith('synthetic_') else 'synthetic_'+k:v for k,v in charged.items()}
        failure=dict(status='FAILED',error=repr(problem),costs=charged,real_model_queries=0,environment_queries=0,utc=C.utc())
        C.append(C.ROOT/'diagnostics/COLD_W_L2_SUPPORT/FAILED_SYNTHETIC_CHECKS.jsonl',failure)
        C.append(C.ROOT/'CHECK_COSTS.jsonl',dict(kind='FAILED_SYNTHETIC_COLD_L2_SUPPORT',**failure))
        C.update(research_stage='REPAIRING',error=repr(problem),next_action='REPAIR_EXACT_COLD_L2_INTERFACE_THEN_REPEAT_SYNTHETIC_CHECK')
        raise
