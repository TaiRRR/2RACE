import copy,hashlib,time,traceback
from collections import Counter
import numpy as np
import context as C
import first_response_retreat_diagnostic as D
from test_first_response_retreat_dispatch import fixture,SEEDS
from anchor_evidence import normal_signature,signature,inputs
from first_response_retreat_regions import programs
from staged_race_diagnostic_support import normalized

OUT=C.ROOT/'diagnostics/FIRST_RESPONSE_RETREAT_PROGRAM'

def main():
    began=time.perf_counter();assert not (OUT/'READER_TEST.json').exists();C.inherited.initialize_cpu()
    checks=[];meters=[];sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in ('first_response_retreat_program.py','first_response_retreat_core.py','first_response_retreat_regions.py','first_response_retreat_diagnostic.py','test_first_response_retreat_reader.py')}
    try:
        for system in ('OBS','RIAL'):
            ms=D.S.install(system)
            for branch in ('positive','miss','zero_gradient'):
                p,obs=fixture(system,branch);meters.append(p);p.active_algorithm=D.S.PARENT
                pa,pd=ms['episode'].execute(p,obs,SEEDS,'V12',False,0);L=p.layout
                cache={a:obs[p.agents[0]][L.physical+i*L.message:L.physical+(i+1)*L.message].copy() for i,a in enumerate(p.agents)}
                old=normalized(ms['episode'].compact_step(p,obs,cache,pa,pd,0,0.,False,False,{},{}));old['reward']=None
                meta=dict(layout=vars(L),agent_order=list(p.agents));source=dict(raw_meta=meta,parent_step=old,public_history=[])
                normal=normal_signature(system,meta,old,inputs(meta,old));first=signature(system,meta,old,old['candidates'][0],normal)
                support,_=D.observed_support(source,0);regions,facts=programs(support,old['physical_observations'],normal['env_actions'],first['env_actions'],old['q'].shape[1])
                case=dict(task=dict(system=system),actual_t=0,original_seeds=SEEDS,expected_regions=regions,expected_consequence=facts)
                packet=dict(case=case,public_source=source,child=D.production(p,obs,SEEDS,0,ms))
                valid=D.validate(packet);checks.append(system+'_'+branch+'_VALID_PRODUCTION_READER')
                if branch=='zero_gradient':assert not valid['applied'];continue
                assert valid['accepted_second']==(branch=='positive')
                variants=[]
                for mode in ('first','seed','gradient','history','chosen','group','gate'):
                    bad=copy.deepcopy(packet);c=bad['child'];note=c['data'][D.S.FIELD]
                    if mode=='first':c['compact']['candidates'][0]['seed']+=1
                    if mode=='seed':c['data']['candidates'][1]['seed']+=1
                    if mode=='gradient':c['traces'][0]['frames'][0]['gradient'][0]+=1.
                    if mode=='history':note['public_history_advance']['next_t']+=1
                    if mode=='chosen':c['data']['chosen']=1-c['data']['chosen']
                    if mode=='group':bad['case']['expected_regions'][0]['desired_joints']=[]
                    if mode=='gate':c['data']['selection']['phi']+=1.
                    try:D.validate(bad)
                    except (ValueError,AssertionError):checks.append(system+'_'+branch+'_REJECT_'+mode)
                    else:raise AssertionError('ACCEPTED_CORRUPTION_'+mode)
        C.atomic(OUT/'READER_TEST.json',dict(status='PASS',checks=checks,sources=sources,synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),
            real_model_queries=0,environment_calls=0,seconds=time.perf_counter()-began,utc=C.utc()))
        print('FIRST_RESPONSE_READER_PASS',len(checks),flush=True)
    except BaseException as e:
        n=len(list(OUT.glob('READER_FAILURE_*.json')))
        C.atomic(OUT/f'READER_FAILURE_{n:03d}.json',dict(error=repr(e),traceback=traceback.format_exc(),checks=checks,sources=sources,
            synthetic_costs=dict(sum((Counter(p.meter.counts) for p in meters),Counter())),real_model_queries=0,environment_calls=0,seconds=time.perf_counter()-began))
        for name in sources:C.atomic_bytes(OUT/f'READER_FAILURE_{n:03d}_SOURCE'/name,(C.ROOT/name).read_bytes())
        raise
if __name__=='__main__':main()
