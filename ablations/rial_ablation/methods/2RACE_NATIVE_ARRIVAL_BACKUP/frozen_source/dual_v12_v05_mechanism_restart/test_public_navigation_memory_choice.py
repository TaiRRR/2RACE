import copy,hashlib,time,traceback
from collections import Counter
from unittest.mock import patch
import numpy as np
import torch
import context as C
import public_navigation_memory_choice as S
from test_navigation_progress_priority import fixture
from test_public_navigation_belief import render,move
from anchor_evidence import equal
from dispatch_guard import verify
OUT=C.ROOT/'diagnostics/PUBLIC_NAVIGATION_BELIEF'
def science(x):
    if isinstance(x,dict):return {k:science(v) for k,v in x.items() if k!=S.FIELD and 'seconds' not in k}
    if isinstance(x,(list,tuple)):return [science(v) for v in x]
    return x
def public(system):
    p,_=fixture(system,'priority');L=p.layout;p.phis=dict(p.phis,weighted=-1.)
    class Net(torch.nn.Module):
        def forward(self,x):
            q=x.new_full((5 if system=='OBS' else 20,),-100.)+0*x.sum();z=x[27]
            if float(x[13])==1.:q[4]=0*x.sum()
            elif float(x[16])==1.:q[2]=0*x.sum()
            else:q[4]=0*x.sum();q[3]=-.8+2*z;q[2]=-.2-2*z
            return (q,x[:L.message]) if system=='OBS' else q
    p.native.Q_1=Net().eval().requires_grad_(False);p.parameter_versions=()
    def hook(m,a,o):
        q=o[0] if isinstance(o,tuple) else o;p.meter.add('synthetic_F_calls')
        if q.requires_grad:q.register_hook(lambda g:p.meter.add('synthetic_B_calls'))
    p.native.Q_1.register_forward_hook(hook);return p
def observations(p,positions,goal):
    return {a:np.concatenate((render(pos,goal),np.zeros(p.layout.members*p.layout.message,np.float32))) for a,pos in zip(p.agents,positions)}
def call(ms,p,obs,t,alg):
    p.active_algorithm=alg;snap=copy.deepcopy(obs);rng=(np.random.get_state(),torch.get_rng_state().clone());before=Counter(p.meter.counts)
    actions,d=ms['episode'].execute(p,obs,dict(BASE=7721+t,ALT=7822+t,SELECTION=7923+t),'V12',False,t)
    assert p.active_algorithm==alg and equal(obs,snap) and equal(rng[0],np.random.get_state()) and torch.equal(rng[1],torch.get_rng_state())
    return actions,d,Counter(p.meter.counts)-before
def main():
    start=time.perf_counter();assert not (OUT/'PRODUCTION_SCOPE_TEST.json').exists();C.inherited.initialize_cpu();checks=[];meters=[]
    names=('public_navigation_memory_choice.py','public_navigation_belief.py','test_public_navigation_memory_choice.py','test_public_navigation_belief.py')
    sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in names}
    try:
        for system in ('OBS','RIAL'):
            ms=S.install(system);verify(ms,'public_navigation_memory_choice','install.<locals>.execute',C.ROOT/'public_navigation_memory_choice.py')
            parents=[];children=[];goal=(2,4)
            for alg,output in ((S.PARENT,parents),(S.PROPOSAL,children)):
                p=public(system);meters.append(p);positions=[(2,3),goal,goal]
                for t in range(2):
                    obs=observations(p,positions,goal)

                    p.phis=dict(p.phis,weighted=1e30 if t==0 else -1.)
                    a,d,fee=call(ms,p,obs,t,alg);output.append((a,d,fee,copy.deepcopy(obs)))
                    if alg==S.PROPOSAL:
                        assert getattr(p,S.MEMORY).next_t==t+1 and not getattr(p,S.MEMORY).observed
                        assert d[S.FIELD]['observation']['t']==t
                    positions=[move(pos,goal,int(a[agent][0])) for pos,agent in zip(positions,p.agents)]
            for t in range(2):
                pa,pd,pf,_=parents[t];ca,cd,cf,obs=children[t]
                assert equal(science(pd['candidates']),science(cd['candidates'])) and equal(pd.get('request_coverage'),cd.get('request_coverage'))
                assert pf['synthetic_F_calls']==cf['synthetic_F_calls'] and pf.get('synthetic_B_calls',0)==cf.get('synthetic_B_calls',0)
                assert pf.get('pgd_iterations',0)==cf.get('pgd_iterations',0)==(0 if t==0 else 20)
                if t==0:assert equal(pa,ca) and cd[S.FIELD]['choice']['reason']=='CLOSED_EXACT_PARENT'
                else:
                    note=cd[S.FIELD]['choice'];assert pd['chosen']==0 and cd['chosen']==1 and note['changed']
                    assert note['goal_counts']==[2,2] and note['bounds'][1]['min_team_distance']>note['bounds'][0]['min_team_distance']
                    assert not equal(pa,ca) and equal(ca,cd['candidates'][1]['actions']) and cd['receiver']=='a'
                    assert cd['sent']==cd['env_changed']==cd['full_changed']==1
                cache={a:np.zeros(p.layout.message,np.float32) for a in p.agents};before=Counter(p.meter.counts)
                compact=ms['episode'].compact_step(p,obs,cache,ca,cd,t,0.,False,False,{}, {})
                assert Counter(p.meter.counts)==before and equal(compact[S.FIELD],cd[S.FIELD])
                for field in ('navigation_arrival_choice','navigation_progress_priority','public_physical_relay'):assert field in compact
            checks.append(system+'_CLOSED_HISTORY_THEN_DIFFERENT_REAL_DISPATCH_EXACT_CONSTRUCTS_COSTS')

            old=copy.deepcopy(getattr(p,S.MEMORY));reset_obs=observations(p,[(1,1),(1,1),(1,1)],(4,4));p.phis=dict(p.phis,weighted=1e30)
            _,reset,_=call(ms,p,reset_obs,0,S.PROPOSAL);fresh=core=S.core.Support();fresh.observe([v[:27] for v in reset_obs.values()],0)
            fresh.advance_delivered([int(reset['normal_actions'][a][0]) for a in p.agents]);assert np.array_equal(getattr(p,S.MEMORY).mask,fresh.mask) and old.next_t==2
            checks.append(system+'_T0_RESETS_HISTORY_WITHOUT_TASK_IDENTITY')

            p2=public(system);meters.append(p2);p2.phis=dict(p2.phis,weighted=1e30);pos=[(2,3),goal,goal];o0=observations(p2,pos,goal)
            actions,_,_=call(ms,p2,o0,0,S.PROPOSAL);pos=[move(v,goal,int(actions[a][0])) for v,a in zip(pos,p2.agents)]
            o1=observations(p2,pos,goal);before=copy.deepcopy(getattr(p2,S.MEMORY));p2.phis=dict(p2.phis,weighted=-1.)
            with patch.object(S,'choose',side_effect=ValueError('INJECTED')):
                try:call(ms,p2,o1,1,S.PROPOSAL)
                except ValueError as e:assert str(e)=='INJECTED'
                else:raise AssertionError('MISSING_EXCEPTION')
            assert p2.active_algorithm==S.PROPOSAL and np.array_equal(getattr(p2,S.MEMORY).mask,before.mask) and getattr(p2,S.MEMORY).next_t==1
            checks.append(system+'_FAILURE_PRESERVES_LAST_COMMITTED_HISTORY')
        C.atomic(OUT/'PRODUCTION_SCOPE_TEST.json',dict(status='PASS_SYNTHETIC_FULL_HISTORY_DISPATCH',checks=checks,sources=sources,
            synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),real_model_queries=0,environment_queries=0,seconds=time.perf_counter()-start,utc=C.utc()))
        print('NAV_PUBLIC_MEMORY_PRODUCTION_SCOPE_PASS',len(checks))
    except BaseException as error:
        C.atomic(OUT/f'PRODUCTION_SCOPE_FAILURE_{len(list(OUT.glob("PRODUCTION_SCOPE_FAILURE_*.json"))):03d}.json',dict(error=repr(error),traceback=traceback.format_exc(),checks=checks,sources=sources,
            synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),real_model_queries=0,environment_queries=0,seconds=time.perf_counter()-start));raise
if __name__=='__main__':main()
