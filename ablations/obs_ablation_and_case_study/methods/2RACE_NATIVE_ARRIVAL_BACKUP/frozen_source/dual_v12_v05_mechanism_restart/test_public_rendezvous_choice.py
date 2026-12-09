import copy,hashlib,time,traceback
from collections import Counter
from unittest.mock import patch
import numpy as np
import torch
import context as C
import public_rendezvous_choice as S
from test_public_rendezvous_priority import fixture
from anchor_evidence import equal
from dispatch_guard import verify
OUT=C.ROOT/'diagnostics/PUBLIC_RENDEZVOUS_CHOICE'
def science(x):
    if isinstance(x,dict):return {k:science(v) for k,v in x.items() if k!=S.FIELD and 'seconds' not in k}
    if isinstance(x,(list,tuple)):return [science(v) for v in x]
    return x
def positive(system,branch):
    p,obs=fixture(system,branch)
    if branch in ('Nav','cold','closed'):return p,obs
    L=p.layout
    class Net(torch.nn.Module):
        def forward(self,x):
            lead=x[9*5+4*2+1];active=x[20:25].sum();z=x[L.physical]
            q=x.new_full((2 if system=='OBS' else 8,),-100.);q[1]=0*x.sum();q[0]=active*(-1.2+.4*lead+2*z)+(1-active)*(-100.)
            return (q,x[:L.message]) if system=='OBS' else q
    p.native.Q_1=Net().eval().requires_grad_(False);p.parameter_versions=()
    def hook(m,a,o):
        q=o[0] if isinstance(o,tuple) else o;p.meter.add('synthetic_F_calls')
        if q.requires_grad:q.register_hook(lambda g:p.meter.add('synthetic_B_calls'))
    p.native.Q_1.register_forward_hook(hook);return p,obs
def main():
    start=time.perf_counter();assert not (OUT/'SCOPE_TEST.json').exists();C.inherited.initialize_cpu();checks=[];meters=[]
    names=('public_rendezvous_choice.py','public_rendezvous_requests.py','public_traffic_conflict.py','test_public_rendezvous_choice.py','test_public_rendezvous_priority.py')
    sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in names}
    try:
        for system in ('OBS','RIAL'):
            ms=S.install(system);verify(ms,'public_rendezvous_choice','install.<locals>.execute',C.ROOT/'public_rendezvous_choice.py')
            for branch in ('priority','Nav','closed','cold','equal','isolated','ambiguous'):
                p,obs=positive(system,branch);meters.append(p);outputs=[];fees=[];snap=copy.deepcopy(obs)
                for alg in (S.PARENT,S.PROPOSAL):
                    p.active_algorithm=alg;before=Counter(p.meter.counts);rng=(np.random.get_state(),torch.get_rng_state().clone())
                    outputs.append(ms['episode'].execute(p,obs,dict(BASE=7721,ALT=7722,SELECTION=7723),'V12',False,7));fees.append(Counter(p.meter.counts)-before)
                    assert equal(obs,snap) and equal(rng[0],np.random.get_state()) and torch.equal(rng[1],torch.get_rng_state()) and p.active_algorithm==alg
                a,b=outputs[0][1],outputs[1][1];note=b[S.FIELD]
                assert equal(science(a['candidates']),science(b['candidates'])) and equal(a.get('request_coverage'),b.get('request_coverage'))
                assert fees[0]['pgd_iterations']==fees[1]['pgd_iterations']==(0 if branch=='closed' else 20)
                assert fees[0]['synthetic_F_calls']==fees[1]['synthetic_F_calls'] and fees[0]['synthetic_B_calls']==fees[1]['synthetic_B_calls']
                assert note['actual_t']==7 and note['extra_F']==note['extra_B']==note['extra_random_draws']==0
                if branch=='priority':
                    assert a['chosen']==0 and b['chosen']==1 and note['changed'] and note['candidate_keys']==[[1,-2],[1,0]]
                    assert not equal(outputs[0][0],outputs[1][0]) and equal(outputs[1][0],b['candidates'][1]['actions'])
                    assert b['receiver']=='b' and b['sent']==b['env_changed']==b['full_changed']==1
                else:assert not note['changed'] and equal(science(outputs[0]),science(outputs[1]))
                cache={a:np.zeros(p.layout.message,np.float32) for a in p.agents};before=Counter(p.meter.counts)
                compact=ms['episode'].compact_step(p,obs,cache,outputs[1][0],b,7,0.,False,False,{}, {})
                assert Counter(p.meter.counts)==before and equal(compact[S.FIELD],note)
                for field in ('navigation_arrival_choice','navigation_progress_priority','public_physical_relay'):assert field in compact
                checks.append(system+'_'+branch+'_ACTUAL_DISPATCH_EXACT_CONSTRUCTS_COST_STREAMS_COMPACT')
                if branch=='priority':
                    baseline=copy.deepcopy(b);baseline['chosen']=0
                    same=copy.deepcopy(baseline);same['candidates'][1]['actions']=copy.deepcopy(same['candidates'][0]['actions']);same['chosen']=1
                    chosen,note=S.choose(p,obs,b['normal_actions'],same,7);assert chosen==1 and not note['changed'];checks.append(system+'_EXACT_TIMING_TIE_PARENT_SECOND')
                    for field,val in (('merge',True),('two_choice',False)):
                        d=dict(baseline,**{field:val});chosen,note=S.choose(p,obs,b['normal_actions'],d,7);assert chosen==0 and not note['applied']
                    checks.append(system+'_MERGED_SINGLE_SCOPE_PARENT')
            p,obs=positive(system,'priority');meters.append(p);p.active_algorithm=S.PROPOSAL
            with patch.object(S,'choose',side_effect=ValueError('INJECTED')):
                try:ms['episode'].execute(p,obs,dict(BASE=7721,ALT=7722,SELECTION=7723),'V12',False,7)
                except ValueError as e:assert str(e)=='INJECTED'
                else:raise AssertionError('MISSING_EXCEPTION')
            assert p.active_algorithm==S.PROPOSAL;checks.append(system+'_EXCEPTION_RESTORES_PARENT_IDENTITY')
        C.atomic(OUT/'SCOPE_TEST.json',dict(status='PASS',checks=checks,sources=sources,synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),real_model_queries=0,environment_queries=0,seconds=time.perf_counter()-start,utc=C.utc()))
        print('RENDEZVOUS_CHOICE_SCOPE_PASS',len(checks))
    except BaseException as error:
        C.atomic(OUT/f'SCOPE_FAILURE_{len(list(OUT.glob("SCOPE_FAILURE_*.json"))):03d}.json',dict(error=repr(error),traceback=traceback.format_exc(),checks=checks,sources=sources,synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),real_model_queries=0,environment_queries=0,seconds=time.perf_counter()-start));raise
if __name__=='__main__':main()
