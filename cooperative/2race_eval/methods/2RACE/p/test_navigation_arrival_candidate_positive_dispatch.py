import copy,hashlib,time
from collections import Counter
import numpy as np
import torch
import context as C
import navigation_arrival_candidate as S
from test_navigation_progress_priority import fixture,science
from anchor_evidence import equal
from dispatch_guard import verify
OUT=C.ROOT/'diagnostics/NAVIGATION_ARRIVAL_CHOICE/REGISTERED_SCOPE'
def main():
    assert not (OUT/'POSITIVE_DISPATCH_TEST.json').exists();start=time.perf_counter();C.inherited.initialize_cpu();checks=[];meters=[]
    names=('navigation_arrival_candidate.py','navigation_progress_candidate.py','test_navigation_arrival_candidate_positive_dispatch.py')
    sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in names}
    try:
        for system in ('OBS','RIAL'):
            ms=S.install(system);verify(ms,'navigation_arrival_candidate','install.<locals>.execute',C.ROOT/'navigation_arrival_candidate.py')
            p,obs=fixture(system,'priority');meters.append(p);L=p.layout
            class PositiveNet(torch.nn.Module):
                def forward(self,x):
                    critical=(x[4]+1)/2;z=x[27];q=x.new_full((5 if system=='OBS' else 20,),-100.)
                    q[1]=0*x.sum();q[0]=critical*(-.8+4*z)+(1-critical)*(-100.);q[2]=critical*(-.2-z)+(1-critical)*(-100.)
                    return (q,x[:L.message]) if system=='OBS' else q
            p.native.Q_1=PositiveNet().eval().requires_grad_(False)
            def hook(module,args,out):
                q=out[0] if isinstance(out,tuple) else out;p.meter.add('synthetic_F_calls')
                if q.requires_grad:q.register_hook(lambda grad:p.meter.add('synthetic_B_calls'))
            p.native.Q_1.register_forward_hook(hook);outputs=[];fees=[];snap=copy.deepcopy(obs)
            for alg in (S.PARENT,S.PROPOSAL):
                p.active_algorithm=alg;before=Counter(p.meter.counts);rng=(np.random.get_state(),torch.get_rng_state().clone())
                outputs.append(ms['episode'].execute(p,obs,dict(BASE=7721,ALT=7722,SELECTION=7723),'V12',False,7));fees.append(Counter(p.meter.counts)-before)
                assert p.active_algorithm==alg and not hasattr(p,S.parent.SCOPE) and equal(obs,snap)
                assert equal(rng[0],np.random.get_state()) and torch.equal(rng[1],torch.get_rng_state())
            pd,nd=outputs[0][1],outputs[1][1];n=nd[S.FIELD]
            assert equal(science(pd['candidates']),science(nd['candidates'])) and equal(pd['request_coverage'],nd['request_coverage'])
            assert pd['chosen']==0 and nd['chosen']==1 and n['changed'] and n['candidate_goal_counts']==[3,2]
            assert not equal(outputs[0][0],outputs[1][0]) and equal(outputs[1][0],nd['candidates'][1]['actions'])
            assert nd['receiver']==nd['candidates'][1]['receiver']=='c' and nd['sent']==nd['env_changed']==nd['full_changed']==1
            assert fees[0]['pgd_iterations']==fees[1]['pgd_iterations']==20
            assert fees[0]['synthetic_F_calls']==fees[1]['synthetic_F_calls'] and fees[0]['synthetic_B_calls']==fees[1]['synthetic_B_calls']
            assert n['actual_t']==7 and n['goal_count_reduction']==1 and n['extra_F']==n['extra_B']==0
            checks.append(system+'_REAL_DISPATCH_DIFFERENT_CHOICE_EXACT_CONSTRUCTS_AND_METADATA')
        C.atomic(OUT/'POSITIVE_DISPATCH_TEST.json',dict(status='PASS',checks=checks,sources=sources,
            synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),real_model_queries=0,environment_queries=0,
            scope='Synthetic network only; full inherited production call constructs two real-to-this-fixture legal endpoints, changes choice and updates actual-delivery metadata. No actual victim or environment.',seconds=time.perf_counter()-start,utc=C.utc()))
        print('NAV_ARRIVAL_POSITIVE_DISPATCH_PASS',len(checks))
    except BaseException as error:
        C.atomic(OUT/f'POSITIVE_FAILURE_{len(list(OUT.glob("POSITIVE_FAILURE_*.json"))):03d}.json',dict(error=repr(error),checks=checks,sources=sources,
            synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),real_model_queries=0,environment_queries=0,seconds=time.perf_counter()-start));raise
if __name__=='__main__':main()
