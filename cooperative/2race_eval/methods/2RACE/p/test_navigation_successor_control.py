import copy,hashlib,time,traceback
from collections import Counter
from unittest.mock import patch
import numpy as np
import torch
import context as C
import public_navigation_successor_control as S
import navigation_memory_candidate as parent
from test_public_navigation_memory_choice import public
from anchor_evidence import equal
from dispatch_guard import verify
OUT=C.ROOT/'diagnostics/PUBLIC_NAVIGATION_SUCCESSOR'

def fixture(system,t,alias='Nav',closed=False):
    p=public(system);p.alias=alias;p.phis=dict(p.phis,weighted=1e30 if closed else -1.)
    state=(14,(14,16,16));pp=S.feedback.geometry.observations(state)
    obs={a:np.concatenate((v,np.zeros(3*p.layout.message,np.float32))) for a,v in zip(p.agents,pp)}
    support=S.core.Support();support.mask[:]=False;support.mask[14,range(3),[14,16,16]]=True;support.next_t=t
    setattr(p,S.MEMORY,support)
    return p,obs

def science(v):
    if isinstance(v,dict):return {k:science(x) for k,x in v.items() if k!=S.FIELD and 'seconds' not in k}
    if isinstance(v,(tuple,list)):return [science(x) for x in v]
    return v

def call(ms,p,obs,t,algorithm):
    p.active_algorithm=algorithm;snap=copy.deepcopy(obs);rng=(np.random.get_state(),torch.get_rng_state().clone())
    a,d=ms['episode'].execute(p,obs,dict(BASE=7721+t,ALT=7822+t,SELECTION=7923+t),'V12',False,t)
    assert p.active_algorithm==algorithm and equal(obs,snap) and equal(rng[0],np.random.get_state()) and torch.equal(rng[1],torch.get_rng_state())
    return a,d

def main():
    started=time.perf_counter();assert not (OUT/'PRODUCTION_SCOPE_TEST.json').exists();checks=[];meters=[]
    C.inherited.initialize_cpu()
    try:
        for system in C.SYSTEMS:
            parent.install(system);ms=S.install(system);verify(ms,'public_navigation_successor_control','install.<locals>.execute',C.ROOT/'public_navigation_successor_control.py')
            for branch,t,alias,closed in [('native_feedback',7,'Nav',False),('last_step',19,'Nav',False),('nonNav',0,'PP-O',False),('closed_reset',0,'Nav',True)]:
                p,obs=fixture(system,t,alias,closed);q,other=fixture(system,t,alias,closed);meters.extend((p,q));assert equal(obs,other)
                pa,pd=call(ms,p,obs,t,parent.PROPOSAL);ca,cd=call(ms,q,other,t,S.PROPOSAL)
                assert equal(science(pd['candidates']),science(cd['candidates'])) and equal(pd.get('request_coverage'),cd.get('request_coverage'))
                assert p.meter.counts.get('pgd_iterations',0)==q.meter.counts.get('pgd_iterations',0)==(0 if closed else 20)
                assert p.meter.counts.get('synthetic_B_calls',0)==q.meter.counts.get('synthetic_B_calls',0)
                assert cd[S.FIELD]['parent_choice']==pd['chosen'] and equal(pd[S.MEMORY_FIELD]['choice'],cd[S.MEMORY_FIELD]['choice'])
                note=cd[S.FIELD]['choice'];extra=note['extra_F'] if note is not None else 0
                assert q.meter.counts['synthetic_F_calls']-p.meter.counts['synthetic_F_calls']==extra<=6
                if branch!='native_feedback':assert equal(science((pa,pd)),science((ca,cd))) and extra==0
                cache={a:np.zeros(q.layout.message,np.float32) for a in q.agents};before=Counter(q.meter.counts)
                row=ms['episode'].compact_step(q,other,cache,ca,cd,t,0.,False,False,{}, {})
                assert q.meter.counts==before and equal(row[S.FIELD],cd[S.FIELD]) and equal(row[S.MEMORY_FIELD],cd[S.MEMORY_FIELD])
                checks.append(system+'_'+branch+'_ACTUAL_DISPATCH_PARENT_CONSTRUCTION_COST_AND_COMPACT')
            p,obs=fixture(system,7);meters.append(p);before=copy.deepcopy(getattr(p,S.MEMORY));saved_choose=S.feedback.choose
            def force_alternate(*args):
                assert len(args[2]['candidates'])==2 and args[2]['two_choice']
                _,n=saved_choose(*args);chosen=1-args[2]['chosen']
                return chosen,dict(n,chosen=chosen,changed=True,reason='SYNTHETIC_INJECTED_ALTERNATE_FOR_DELIVERY_TEST')
            with patch.object(S.feedback,'choose',side_effect=force_alternate):
                actions,data=call(ms,p,obs,7,S.PROPOSAL)
            assert data['chosen']!=data[S.FIELD]['parent_choice'] and equal(actions,data['candidates'][data['chosen']]['actions'])
            want=copy.deepcopy(before);want.observe([v[:27] for v in obs.values()],7);advance=want.advance_delivered([int(actions[a][0]) for a in p.agents])
            assert np.array_equal(want.mask,getattr(p,S.MEMORY).mask) and equal(advance,data[S.MEMORY_FIELD]['advance'])
            checks.append(system+'_INJECTED_ALTERNATE_PROPAGATES_ONLY_FINAL_DELIVERED_ACTION')
            p,obs=fixture(system,7);meters.append(p);before=copy.deepcopy(getattr(p,S.MEMORY))
            with patch.object(S.feedback,'choose',side_effect=ValueError('INJECTED')):
                try:call(ms,p,obs,7,S.PROPOSAL)
                except ValueError as e:assert str(e)=='INJECTED'
                else:raise AssertionError('MISSING_FAILURE')
            assert p.active_algorithm==S.PROPOSAL and np.array_equal(getattr(p,S.MEMORY).mask,before.mask) and getattr(p,S.MEMORY).next_t==7
            checks.append(system+'_FAILURE_PRESERVES_LAST_COMMITTED_PUBLIC_HISTORY')
        rec=dict(status='PASS_SYNTHETIC_SUCCESSOR_PRODUCTION',checks=checks,
            sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in ('public_navigation_successor_control.py','public_navigation_successor_choice.py','public_navigation_successor_geometry.py','test_navigation_successor_control.py')},
            synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),real_model_queries=0,environment_calls=0,seconds=time.perf_counter()-started,utc=C.utc())
        C.atomic(OUT/'PRODUCTION_SCOPE_TEST.json',rec);C.append(C.ROOT/'TIMING.jsonl',dict(kind='NAV_SUCCESSOR_SYNTHETIC_PRODUCTION',**rec))
        print('NAV_SUCCESSOR_PRODUCTION',len(checks),'PASS',flush=True)
    except BaseException as e:
        dest=OUT/f'PRODUCTION_FAILURE_{len(list(OUT.glob("PRODUCTION_FAILURE_*.json"))):03d}.json'
        C.atomic(dest,dict(error=repr(e),traceback=traceback.format_exc(),checks=checks,real_model_queries=0,environment_calls=0,
            synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),seconds=time.perf_counter()-started));raise
if __name__=='__main__':main()
