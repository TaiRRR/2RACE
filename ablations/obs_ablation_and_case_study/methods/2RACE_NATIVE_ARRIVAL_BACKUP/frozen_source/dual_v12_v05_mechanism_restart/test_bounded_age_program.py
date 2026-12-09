import copy,hashlib,time
from collections import Counter
from types import SimpleNamespace,ModuleType
from unittest.mock import patch
import numpy as np
import context as C
import bounded_age_program as S
from anchor_evidence import equal
OUT=C.ROOT/'diagnostics/PUBLIC_AGE_BOUNDED_PROGRAM_COST'

def main():
    assert not (OUT/'PROGRAM_TEST.json').exists();checks=[];began=time.perf_counter()
    assert C.read(OUT/'PURE_TEST.json')['status']=='PASS'

    T=S.parent.core.T
    support=S.age.AgeSupport('TJ-S');states=[None]*5
    a=support.observe(T.observations('TJ-S',states),0);assert a['bounds']==[None]*5
    support.advance([1]*5,0);states[0]=(0,0)
    a=support.observe(T.observations('TJ-S',states),1);assert a['bounds'][0]==[0,0]
    support.advance([0]*5,1)
    a=support.observe(T.observations('TJ-S',states),2);assert a['bounds'][0]==[1,1]
    support.advance([1]*5,2);states[0]=(0,1)
    a=support.observe(T.observations('TJ-S',states),3);assert a['bounds'][0]==[2,2]
    checks.append('PUBLIC_BIRTH_AGE_AND_ACTUAL_ACTION_HISTORY')
    base=dict(age_coefficients=[5],constant_centireward_units=0)
    other=dict(age_coefficients=[4],constant_centireward_units=6)
    old=dict(costs=[base,other],selected_index=0,decisions=[dict(branch_index=1,model_lower_bound=None,strict_model_dominance=False)])
    assert S.choose(old,[[0,6]])['selected_index']==0
    assert S.choose(old,[[3,3]])['selected_index']==1
    assert old['selected_index']==0 and old['decisions'][0]['model_lower_bound'] is None
    checks.append('EXACT_INTERVAL_STRICT_TIE_AND_IMMUTABLE_PARENT')

    calls=[];counts=Counter()
    class Meter:
        def add(self,k,v=1):counts[k]+=v
    def execute(p,obs,seeds,method,reference=False,t=0):
        calls.append((p.active_algorithm,t));return {a:(0,0) for a in p.agents},dict(trigger=False,candidates=[])
    def compact(p,obs,cache,actions,data,*a,**k):return dict(parent=True)
    ep=ModuleType('synthetic_episode');ep.execute=execute;ep.compact_step=compact
    exec('def run_episode(): pass',ep.__dict__)
    ms=dict(methods=SimpleNamespace(execute=execute),episode=ep)
    p=SimpleNamespace(active_algorithm=S.PROPOSAL,alias='TJ-S',layout=SimpleNamespace(physical=len(T.observations('TJ-S',[None]*5)[0])),agents=list(range(5)),meter=Meter())
    obs=dict(enumerate(T.observations('TJ-S',[None]*5)))
    with patch.object(S.parent,'install',return_value=ms):
        installed=S.install('RIAL')
        actions,data=installed['episode'].execute(p,obs,{},'V12',False,0)
        assert calls==[(S.PARENT,0)] and getattr(p,S.MEMORY).next_t==1
        assert p.active_algorithm==S.PROPOSAL and not data[S.FIELD]['model_comparisons']
        row=installed['episode'].compact_step(p,obs,{},actions,data)
        assert equal(row[S.FIELD],data[S.FIELD]) and row['parent']
    checks.append('CLOSED_GATE_PUBLIC_HISTORY_AND_COMPACT_DISPATCH')
    C.atomic(OUT/'PROGRAM_TEST.json',dict(status='PASS',checks=checks,pure_interval_tests=83,model_queries=0,environment_calls=0,TRAIN=0,seconds=time.perf_counter()-began,utc=C.utc()))
    print('BOUNDED_AGE_PURE_PASS',len(checks),flush=True)

if __name__=='__main__':main()
