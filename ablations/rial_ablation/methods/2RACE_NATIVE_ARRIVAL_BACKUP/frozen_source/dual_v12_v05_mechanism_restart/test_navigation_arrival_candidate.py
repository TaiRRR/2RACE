import copy,hashlib,time
from collections import Counter
from unittest.mock import patch
import numpy as np
import torch
import context as C
import navigation_arrival_candidate as S
from test_navigation_progress_priority import fixture,science
from anchor_evidence import equal
from dispatch_guard import verify
OUT=C.ROOT/'diagnostics/NAVIGATION_ARRIVAL_CHOICE/REGISTERED_SCOPE'

def main():
    start=time.perf_counter();assert not (OUT/'SCOPE_TEST.json').exists();checks=[];meters=[];C.inherited.initialize_cpu()
    names=('navigation_arrival_candidate.py','navigation_progress_candidate.py','public_navigation_arrival.py','test_navigation_arrival_candidate.py','test_navigation_progress_priority.py')
    sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in names}
    try:
        for system in ('OBS','RIAL'):
            ms=S.install(system);verify(ms,'navigation_arrival_candidate','install.<locals>.execute',C.ROOT/'navigation_arrival_candidate.py')
            for branch in ('priority','outside','closed','all_goal','no_arrival','cold'):
                p,obs=fixture(system,branch);meters.append(p);snap=copy.deepcopy(obs);outputs=[];fees=[]
                for alg in (S.PARENT,S.PROPOSAL):
                    p.active_algorithm=alg;rng=(np.random.get_state(),torch.get_rng_state().clone());before=Counter(p.meter.counts)
                    outputs.append(ms['episode'].execute(p,obs,dict(BASE=7721,ALT=7722,SELECTION=7723),'V12',False,7));fees.append(Counter(p.meter.counts)-before)
                    assert p.active_algorithm==alg and not hasattr(p,S.parent.SCOPE) and equal(obs,snap)
                    assert equal(rng[0],np.random.get_state()) and torch.equal(rng[1],torch.get_rng_state())
                a,b=outputs[0][1],outputs[1][1];n=b[S.FIELD]
                assert equal(science(a['candidates']),science(b['candidates'])) and equal(a.get('request_coverage'),b.get('request_coverage'))
                assert equal(a.get(S.parent.FIELD),b.get(S.parent.FIELD)) and 'public_physical_relay' in b
                assert fees[0]['pgd_iterations']==fees[1]['pgd_iterations']==(0 if branch=='closed' else 20)
                assert fees[0]['synthetic_F_calls']==fees[1]['synthetic_F_calls'] and fees[0]['synthetic_B_calls']==fees[1]['synthetic_B_calls']
                assert n['actual_t']==7 and n['extra_F']==n['extra_B']==n['extra_random_draws']==0
                if not n['changed']:assert equal(outputs[0][0],outputs[1][0])
                else:assert equal(outputs[1][0],b['candidates'][n['chosen']]['actions']) and n['goal_count_reduction']>0
                if branch in ('outside','closed','all_goal','no_arrival','cold'):assert not n['changed']
                checks.append(system+'_'+branch+'_PARENT_CONSTRUCTS_REQUESTS_STREAMS_COST_AND_NATIVE_DISPATCH')
            p,obs=fixture(system,'priority');meters.append(p);p.active_algorithm=S.PROPOSAL
            with patch.object(S,'choose',side_effect=ValueError('INJECTED')):
                try:ms['episode'].execute(p,obs,dict(BASE=7721,ALT=7722,SELECTION=7723),'V12',False,7)
                except ValueError as e:assert str(e)=='INJECTED'
                else:raise AssertionError('MISSING_EXCEPTION')
            assert p.active_algorithm==S.PROPOSAL and not hasattr(p,S.parent.SCOPE)
            checks.append(system+'_EXCEPTION_RESTORES_PARENT_SCOPES')


            normal={a:(0,np.zeros(p.layout.message,np.float32) if system=='OBS' else 0) for a in p.agents}
            point=obs['c'].copy();point[27]+=.25;cs=[]
            for act in (0,1):
                actions=copy.deepcopy(normal);actions['c']=(act,actions['c'][1]);cs.append(dict(receiver='c',slot=0,point=point.copy(),norm=.25,actions=actions))
            data=dict(chosen=0,candidates=cs,merge=False,two_choice=True);saved=copy.deepcopy(data);snap=copy.deepcopy(obs);before=Counter(p.meter.counts)
            chosen,n=S.choose(p,obs,normal,data)
            assert chosen==1 and n['candidate_goal_counts']==[3,2] and n['goal_count_reduction']==1 and equal(data,saved) and equal(obs,snap)
            assert p.meter.counts==before
            checks.append(system+'_ACTUAL_RESPONSE_ARRIVAL_MINIMUM_NO_QUERIES')
            same=copy.deepcopy(data);same['candidates'][1]['actions']=copy.deepcopy(same['candidates'][0]['actions']);same['chosen']=1
            chosen,n=S.choose(p,obs,normal,same);assert chosen==1 and not n['changed'];checks.append(system+'_EXACT_COUNT_TIE_RETAINS_PARENT_SECOND')
            for field,value in (('merge',True),('two_choice',False)):
                d=dict(data,**{field:value});chosen,n=S.choose(p,obs,normal,d);assert chosen==0 and not n['applied']
            checks.append(system+'_MERGE_AND_SINGLE_SCOPE_EXACT_PARENT')
        C.atomic(OUT/'SCOPE_TEST.json',dict(status='PASS',checks=checks,sources=sources,synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),
            real_model_queries=0,environment_queries=0,seconds=time.perf_counter()-start,utc=C.utc()))
        print('NAV_ARRIVAL_CHOICE_SCOPE_PASS',len(checks),flush=True)
    except BaseException as error:
        C.atomic(OUT/f'SCOPE_FAILURE_{len(list(OUT.glob("SCOPE_FAILURE_*.json"))):03d}.json',dict(error=repr(error),checks=checks,sources=sources,
            synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),real_model_queries=0,environment_queries=0,seconds=time.perf_counter()-start));raise
if __name__=='__main__':main()
