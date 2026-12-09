import ast,copy,hashlib,time
from types import SimpleNamespace
import importlib
import numpy as np
import context as C
from check_navigation_memory import history_support,S,OUT
from honest_relay_diagnostic import restore
from anchor_evidence import equal
from rial_eval.storage import read_trajectory
def main():
    start=time.perf_counter();dest=OUT/'CHECK_PREPARATION_SAVED_TEST.json';assert not dest.exists()
    names=('prepare_navigation_memory_checks.py','check_navigation_memory.py','verify_navigation_check_preparation.py')
    sources={}
    for name in names:
        p=C.ROOT/name;ast.parse(p.read_text('utf-8-sig'));sources[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    rows=[]
    for system,case in C.read(OUT/'SAVED_CENSUS.json')['first'].items():
        source=read_trajectory(OUT,dict(trajectory_json=case['saved_source'][0],trajectory_arrays=case['saved_source'][1]))
        support,notes=history_support(source,case['t']);changed=copy.deepcopy(source)
        changed['allowed_public_history'][-1]['delivered_env_actions']=[999,999,999]
        alternate,_=history_support(changed,case['t'])
        assert np.array_equal(support.mask,alternate.mask) and notes[-1]['past_action_advance'] is None
        meta=source['raw_meta'];obs,normal,data=restore(system,meta,source['parent_step'])
        native=importlib.import_module('frozen_rial_v12.native' if system=='RIAL' else 'frozen_v12.native')
        public=SimpleNamespace(alias='Nav',agents=meta['agent_order'],layout=native.Layout(**meta['layout']))
        chosen,note=S.choose(public,obs,data,support);assert equal(note,case['expected']) and note['changed']
        rows.append(dict(system=system,t=case['t'],chosen=chosen,current_and_future_action_excluded=True,choice_equals_saved_prospective=True))
    receipt=dict(status='PASS_SAVED_HISTORY_BOUNDARY_AND_SYNTAX',rows=rows,sources=sources,real_model_queries=0,environment_queries=0,PGD=0,
        actual_fixed_checks='NOT_RUN',STATE_mutation=False,seconds=time.perf_counter()-start,utc=C.utc())
    C.atomic(dest,receipt);C.append(C.ROOT/'TIMING.jsonl',dict(kind='PUBLIC_HISTORY_PREPARED_CHECK_SAVED_VALIDATION',**receipt))
    print(receipt)
if __name__=='__main__':main()
