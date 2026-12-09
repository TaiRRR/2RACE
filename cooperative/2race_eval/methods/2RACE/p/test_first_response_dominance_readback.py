import copy,hashlib,time,traceback
import context as C
import first_response_dominance_candidate as S
from first_response_dominance_readback_core import validate_row,BINDINGS
from test_first_response_dominance_candidate import fixture
from rial_eval.storage import read_trajectory
OUT=C.ROOT/'diagnostics/FIRST_RESPONSE_DOMINANCE_PROGRAM'
def load(folder,paths):return read_trajectory(folder,dict(zip(('trajectory_json','trajectory_arrays'),paths)))
def main():
    began=time.perf_counter();checks=[];assert not (OUT/'FINAL_READBACK_ADAPTER_TEST.json').exists()
    try:
        for i in (0,1):
            saved=load(OUT,C.read(OUT/f'case_{i:02d}.json')['saved_raw']);source=saved['public_source'];case=saved['case'];row=saved['child']['compact'];system=case['task']['system']
            raw=copy.deepcopy(source['raw_meta']);raw['task']=case['task'];prefix=[]
            for h in source['public_history']:
                r=dict(t=h['t'],physical_observations=h['physical_observations'])
                if system=='OBS':r['actual_actions']=h['env_actions']
                else:r['actual_response']=dict(env_actions=h['env_actions'])
                prefix.append(r)
            raw['steps']=prefix+[row];rp=dict(search={row['t']:case['original_seeds']})
            counts=validate_row(raw,row,rp)
            for k,v in BINDINGS.items():S.need(counts[k]==saved['child']['costs'].get(v,0),'PAID_COST_'+k)
            checks.append(f'PAID{i}_VALID_FULL_ADAPTER')
            for mode in ('time','first_seed','second_seed','initial','slot','group','distance','accept','PGD','phi','history'):
                bad=copy.deepcopy(row);n=bad[S.FIELD]
                if mode=='time':n['actual_t']+=1
                if mode=='first_seed':bad['candidates'][0]['seed']+=1
                if mode=='second_seed':bad['candidates'][1]['seed']+=1
                if mode=='initial':bad['candidates'][1]['initial'][0]+=.3
                if mode=='slot':bad['candidates'][1]['slot']=(bad['candidates'][1]['slot']+1)%3
                if mode=='group':n['supply']['rows'][0]['desired_joints']=[]
                if mode=='distance':n['supply']['rows'][0]['distance']+=1
                if mode=='accept':n['accepted_second']=not n['accepted_second']
                if mode=='PGD':bad['candidates'][1]['iterations']+=1
                if mode=='phi':bad['selection']['phi']=float('inf')
                if mode=='history':n['public_history_advance']['next_t']+=1
                try:validate_row(raw,bad,rp)
                except (AssertionError,ValueError,IndexError):checks.append(f'PAID{i}_REJECT_'+mode)
                else:raise AssertionError('ACCEPTED_'+mode)
        folder=OUT/'REGISTERED_SCOPE';scope=C.read(folder/'SCOPE_TEST.json');packets=load(folder,scope['saved_synthetic'])['packets']
        for entry in packets:
            system=entry['system'];branch=entry['branch'];row=copy.deepcopy(entry['child']['compact']);p,_=fixture(system,branch)


            row.pop('reward',None)
            raw=dict(task=dict(system=system,environment=p.alias),layout=vars(p.layout),agent_order=list(p.agents),steps=[row]);rp=dict(search={0:dict(BASE=7721,ALT=7722,SELECTION=7723)})
            counts=validate_row(raw,row,rp)
            for k,v in BINDINGS.items():S.need(counts[k]==entry['child']['costs'].get(v,0),'SYNTHETIC_COST_'+k)
            checks.append(system+'_'+branch+'_FULL_ADAPTER')
        C.atomic(OUT/'FINAL_READBACK_ADAPTER_TEST.json',dict(status='PASS',checks=checks,core_sha256=hashlib.sha256((C.ROOT/'first_response_dominance_readback_core.py').read_bytes()).hexdigest(),
            script_sha256=hashlib.sha256((C.ROOT/'test_first_response_dominance_readback.py').read_bytes()).hexdigest(),model_calls=0,PGD=0,environment_calls=0,seconds=time.perf_counter()-began,utc=C.utc()))
        print('FIRST_RESPONSE_FULL_ADAPTER_PASS',len(checks),flush=True)
    except BaseException as e:
        n=len(list(OUT.glob('ADAPTER_FAILURE_*.json')));C.atomic(OUT/f'ADAPTER_FAILURE_{n:03d}.json',dict(error=repr(e),traceback=traceback.format_exc(),checks=checks,model_calls=0,PGD=0,environment_calls=0,seconds=time.perf_counter()-began))
        for name in ('first_response_dominance_readback_core.py','test_first_response_dominance_readback.py'):C.atomic_bytes(OUT/f'ADAPTER_FAILURE_{n:03d}_SOURCE'/name,(C.ROOT/name).read_bytes())
        raise
if __name__=='__main__':main()
