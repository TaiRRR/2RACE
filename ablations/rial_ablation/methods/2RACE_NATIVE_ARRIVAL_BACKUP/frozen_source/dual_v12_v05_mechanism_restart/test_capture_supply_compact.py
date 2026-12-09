import time,traceback,dataclasses
from collections import Counter
import context as C
import capture_consistency_supply as S
import test_capture_consistency_supply as T
from capture_supply_reader_header import validate_row,BINDINGS,CAPTURE_BINDINGS
from prepare_capture_request_checks import sha
OUT=C.ROOT/'diagnostics/PUBLIC_CAPTURE_REQUEST_PRIORITY/revision_001'

def main():
    began=time.perf_counter();assert not (OUT/'COMPACT_SCOPE_TEST.json').exists()
    C.inherited.initialize_cpu();checks=[];fees=Counter()
    try:
        for system in ('OBS','RIAL'):
            ms=S.install(system)
            for branch in ('priority','outside','closed','cold','no_catch_supply'):
                public,obs=T.fixture(system,branch);seeds=dict(BASE=7721,ALT=7722,SELECTION=7723)
                public.active_algorithm=S.PROPOSAL;before=Counter(public.meter.counts)
                try:
                    actions,data=ms['episode'].execute(public,obs,seeds,'V12',False,7)
                    L=public.layout
                    cache={a:obs[public.agents[0]][L.physical+i*L.message:L.physical+(i+1)*L.message].copy() for i,a in enumerate(public.agents)}
                    compact_before=Counter(public.meter.counts)
                    compact=ms['episode'].compact_step(public,obs,cache,actions,data,7,0.,False,False,{},{})
                    assert Counter(public.meter.counts)==compact_before
                    result=dict(compact=compact,costs=dict(Counter(public.meter.counts)-before))
                finally:fees.update(public.meter.counts)
                row=result['compact'];row.pop('reward',None)
                raw=dict(task=dict(system=system,environment=public.alias),layout=dataclasses.asdict(public.layout),agent_order=list(public.agents))
                counts=validate_row(raw,row,dict(search={7:seeds}))
                for a,b in BINDINGS.items():assert counts[a]==result['costs'].get('capture_supply_'+b,0),(system,branch,a)
                for a,b in CAPTURE_BINDINGS.items():assert counts[a]==result['costs'].get('capture_consistency_'+b,0),(system,branch,a)
                assert public.active_algorithm==S.PROPOSAL and S.FIELD in row and S.parent.FIELD in row
                checks.append(system+'_'+branch+'_ACTUAL_NESTED_COMPACT_AND_READER_FEES')
        C.atomic(OUT/'COMPACT_SCOPE_TEST.json',dict(status='PASS',checks=checks,synthetic_costs=dict(fees),
            sources={n:sha(C.ROOT/n) for n in ('capture_consistency_supply.py','capture_supply_reader_header.py','test_capture_supply_compact.py','active_warm_production_observer.py')},
            real_model_queries=0,environment_queries=0,seconds=time.perf_counter()-began,utc=C.utc()))
        print('CAPTURE_SUPPLY_COMPACT_SCOPE_PASS',len(checks),flush=True)
    except BaseException as error:
        C.atomic(OUT/f'COMPACT_FAILURE_{len(list(OUT.glob("COMPACT_FAILURE_*.json"))):03d}.json',dict(error=repr(error),traceback=traceback.format_exc(),checks=checks,synthetic_costs=dict(fees),real_model_queries=0,environment_queries=0,seconds=time.perf_counter()-began));raise

if __name__=='__main__':main()
