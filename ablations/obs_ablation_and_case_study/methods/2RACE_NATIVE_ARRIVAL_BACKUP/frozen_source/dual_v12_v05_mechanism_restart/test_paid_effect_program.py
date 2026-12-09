import hashlib,time
from types import ModuleType,SimpleNamespace
from unittest.mock import patch
import context as C
import paid_effect_program as S
OUT=C.ROOT/'diagnostics/PAID_EFFECT_COST_CONSISTENCY'

def main():
    assert not (OUT/'PROGRAM_TEST.json').exists();start=time.perf_counter();checks=[]
    for n in ('PURE_TEST.json','SAVED_CHECK.json'):assert C.read(OUT/n)['status'].startswith('PASS')
    for system,alias in (('RIAL','TJ-S'),('RIAL','TJ-L'),('RIAL','Nav'),('OBS','TJ-S')):
        active=system=='RIAL' and alias in S.choice.T.P.CONFIG
        for fail in (False,True):
            class Meter:
                def add(self,k,v=1):pass
            def execute(p,obs,seeds,method,reference=False,t=0):
                assert p.active_algorithm==S.PARENT and hasattr(p,S.SCOPE)==active
                if fail:raise RuntimeError('SYNTHETIC_FAILURE')
                return {},dict(trigger=False,candidates=[],chosen=None)
            ep=ModuleType('synthetic_episode');ep.execute=execute;ep.compact_step=lambda *a,**kw:dict(parent=True)
            exec('def run_episode(): pass',ep.__dict__);ms=dict(methods=SimpleNamespace(execute=execute),episode=ep)
            pair=SimpleNamespace(pair_step=lambda *a:None)
            p=SimpleNamespace(active_algorithm=S.PROPOSAL,alias=alias,layout=SimpleNamespace(horizon=20),meter=Meter())
            with patch.object(S.parent,'install',return_value=ms),patch.object(S.importlib,'import_module',return_value=pair):
                S.install(system)
                try:actions,data=ep.execute(p,{}, {},'V12',False,0)
                except RuntimeError as e:assert fail and str(e)=='SYNTHETIC_FAILURE'
                else:
                    assert not fail and not data[S.FIELD]['changed'] and ep.compact_step(p,{}, {},actions,data)[S.FIELD]==data[S.FIELD]
                assert p.active_algorithm==S.PROPOSAL and not hasattr(p,S.SCOPE)
            checks.append(system+'/'+alias+('/EXCEPTION_RESTORED' if fail else '/CLOSED_EXACT_PARENT'))
    receipt=dict(status='PASS',checks=checks,count=len(checks),sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in
        ('paid_effect_choice.py','paid_effect_program.py','test_paid_effect_program.py','check_saved_paid_effect_choice.py')},
        model_calls=0,environment_calls=0,TRAIN=0,seconds=time.perf_counter()-start,utc=C.utc())
    C.atomic(OUT/'PROGRAM_TEST.json',receipt);print('PAID_EFFECT_SCOPE_PASS',len(checks),flush=True)
if __name__=='__main__':main()
