import copy,hashlib,time
from collections import Counter
from types import ModuleType,SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
import context as C
import nav_native_backup_program as S
from anchor_evidence import inputs,equal,normal_signature,signature
from rial_eval.storage import read_trajectory

OUT=C.ROOT/'diagnostics/NATIVE_ARRIVAL_BACKUP'
FILES=('nav_native_backup_value.py','nav_native_backup_choice.py','nav_native_backup_program.py','test_nav_native_backup_program.py')

class Meter:
    def __init__(self):self.counts=Counter()
    def add(self,k,v=1):self.counts[k]+=v

def main():
    assert not (OUT/'PROGRAM_TEST.json').exists();start=time.perf_counter();checks=[]
    saved=C.read(OUT/'CURRENT_PARENT_SAVED_CHECK.json')
    for system,case in saved['first'].items():
        task=case['task'];r=C.read(C.RUN/system/'results'/(task['task_id']+'.json'));raw=read_trajectory(C.RUN/system,r);t=case['actual_t'];row=raw['steps'][t]
        support=S.nav.belief.Support()
        for prior in raw['steps'][:t]:
            support.observe([v[:27] for v in inputs(raw,prior)],int(prior['t']));support.advance_delivered(list(map(int,prior['actual_response']['env_actions'] if system=='RIAL' else prior['actual_actions'])))
        x=inputs(raw,row);obs=dict(zip(raw['agent_order'],x));support.observe([v[:27] for v in x],t);normal=normal_signature(system,raw,row,x)
        sigs=[signature(system,raw,row,c,normal) for c in row['candidates']];candidates=[];payload_by_actions={};norm_by_point={}
        for old,sig in zip(row['candidates'],sigs):
            actions={a:(int(sig['env_actions'][i]),0) for i,a in enumerate(raw['agent_order'])}
            point=old['legal_message'];norm_by_point[id(point)]=old['norm'];payload_by_actions[id(actions)]=sig['payloads']
            candidates.append(dict(point=point,receiver=old['receiver'],slot=old['slot'],norm=old['norm'],actions=actions))
        qcache=[]
        for e in case['Q_evidence']:
            rr=C.read(C.RUN/system/'results'/(e['task_id']+'.json'));assert rr['source']==r['source']
            rw=read_trajectory(C.RUN/system,rr);savedrow=rw['steps'][e['t']];qcache.append((inputs(rw,savedrow)[e['member']],savedrow['q'][e['member']]))
        calls=[]
        def get_q(xx):
            hits=[q for old,q in qcache if np.array_equal(xx,old)]
            assert hits and all(np.array_equal(hits[0],q) for q in hits);calls.append(xx.copy());return torch.from_numpy(hits[0].copy())
        layout=SimpleNamespace(members=3,physical=27,horizon=task['horizon'],message=raw['layout']['message'],width=len(x[0]))
        if system=='RIAL':layout.env_actions=5;layout.q_outputs=20
        else:layout.actions=5
        public=SimpleNamespace(alias='Nav',agents=raw['agent_order'],layout=layout,meter=Meter(),native=SimpleNamespace(get_action_logits=get_q))
        def recompose(p,oo,messages):
            msg=[np.asarray(z,np.float32) for z in messages]
            return [np.concatenate([oo[a][:27],*msg[i:],*msg[:i]]).astype(np.float32) for i,a in enumerate(p.agents)]
        h=SimpleNamespace(outbound=lambda p,a:payload_by_actions[id(a)],recompose=recompose)
        native=SimpleNamespace(check=lambda o,p,L,s:(norm_by_point[id(p)],None,None))
        data=dict(chosen=row['chosen'],merge=False,two_choice=True,candidates=candidates)
        with patch.object(S.choice,'helpers',return_value=h),patch.object(S.choice.importlib,'import_module',return_value=native):
            chosen,note=S.select(public,obs,data,t,support,row['q'])
            assert chosen==case['expected_choice'] and note['changed'] and 0<=note['extra_F']<=6 and len(calls)==note['extra_F']
            assert note['extra_F']==public.meter.counts['nav_backup_reference_F']
            before=len(calls)
            assert S.select(public,obs,dict(data,merge=True),t,support,row['q'])[0]==row['chosen']
            assert S.select(public,obs,data,task['horizon']-1,support,row['q'])[0]==row['chosen']
            assert len(calls)==before
        checks.extend([system+'_RECORDED_Q_STRICT_CHOICE',system+'_SIX_REFERENCE_BOUND_AND_EXACT_CACHE',system+'_MERGE_AND_LAST_STEP_ZERO_QUERY'])
    for alias in ('Nav','TJ-S'):
        for fail in (False,True):
            def execute(p,obs,seeds,method,reference=False,t=0):
                assert p.active_algorithm==S.PARENT and hasattr(p,S.SCOPE)==(alias=='Nav')
                if fail:raise RuntimeError('SYNTHETIC_FAILURE')
                return {},dict(trigger=False,candidates=[],chosen=None)
            ep=ModuleType('synthetic_episode');ep.execute=execute;ep.compact_step=lambda *a,**kw:dict(parent=True)
            exec('def run_episode(): pass',ep.__dict__);ms=dict(methods=SimpleNamespace(execute=execute),episode=ep);pair=SimpleNamespace(pair_step=lambda *a:None)
            p=SimpleNamespace(active_algorithm=S.PROPOSAL,alias=alias,layout=SimpleNamespace(horizon=20),meter=Meter())
            with patch.object(S.parent,'install',return_value=ms),patch.object(S.importlib,'import_module',return_value=pair):
                S.install('RIAL')
                try:actions,data=ep.execute(p,{}, {},'V12',False,0)
                except RuntimeError as exc:assert fail and str(exc)=='SYNTHETIC_FAILURE'
                else:
                    assert not fail and not data[S.FIELD]['changed'];assert ep.compact_step(p,{}, {},actions,data)[S.FIELD]==data[S.FIELD]
                assert p.active_algorithm==S.PROPOSAL and not hasattr(p,S.SCOPE)
            checks.append(alias+('_FAILURE_SCOPE_RESTORED' if fail else '_CLOSED_SCOPE_RESTORED'))
    assert len(saved['first'])==2,'BOTH_CURRENT_PARENT_FIXED_SOURCES_REQUIRED'
    C.atomic(OUT/'PROGRAM_TEST.json',dict(status='PASS',checks=checks,count=len(checks),sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in FILES},
        native_queries=0,synthetic_saved_Q_getter_only=True,environment_calls=0,TRAIN=0,seconds=time.perf_counter()-start,utc=C.utc()))
    print('NATIVE_BACKUP_PROGRAM_TEST_PASS',len(checks),flush=True)

if __name__=='__main__':main()
