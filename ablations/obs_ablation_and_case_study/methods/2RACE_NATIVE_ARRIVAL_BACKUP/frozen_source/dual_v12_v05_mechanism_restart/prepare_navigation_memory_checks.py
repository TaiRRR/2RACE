import hashlib
from pathlib import Path
import context as C
import public_navigation_memory_choice as S
OUT=C.ROOT/'diagnostics/PUBLIC_NAVIGATION_BELIEF'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    with C.lock(C.ROOT/'WORKER.lock'):
        state=C.read(C.ROOT/'STATE.json')
        assert not state.get('experimental_worker_running') and not (C.ROOT/'STOP.json').exists()
        assert not (OUT/'CASE_PLAN.json').exists(),'Preserve original paid-check plan'
        close=C.read(C.ROOT/'analysis/R61_PUBLIC_RENDEZVOUS_CHOICE/COMPLETION_CLOSEOUT.json')
        assert close['status']=='PASS_COMPLETE594_WITH_PARENT_AND_COSTS' and close['valid_commits']==594
        decision=C.read(OUT/'ROOT_SELECTION.json')
        assert decision['status']=='SELECT_PUBLIC_NAVIGATION_HISTORY_FOR_FIXED2_CHECKS' and decision['direct_parent']==S.PARENT
        census=C.read(OUT/'SAVED_CENSUS.json');scope=C.read(OUT/'PRODUCTION_SCOPE_TEST.json')
        assert census['status']=='COMPLETE108_SAVED_PUBLIC_HISTORY_SUPPORT' and not census['missing']
        assert str(scope['status']).startswith('PASS')
        bindings=dict(scope['sources'])
        assert all(sha(C.ROOT/n)==h for n,h in bindings.items())
        for n in ('prepare_navigation_memory_checks.py','check_navigation_memory.py','honest_relay_diagnostic.py','scope_diagnostic.py','anchor_evidence.py'):
            bindings[n]=sha(C.ROOT/n)
        cases=[dict(census['first'][system],maximum_F=3) for system in C.SYSTEMS]
        assert all(c['task']['algorithm_id']==S.PARENT for c in cases)
        C.atomic(OUT/'CASE_PLAN.json',dict(status='FROZEN_FIXED2_PUBLIC_HISTORY_SAVED_CHOICES',cases=cases,
            selection='First source-order changed choice per system from saved R60 Nav108; not selected by G/bin/future outcome. Current delivered action excluded from choice features.',
            maximum_loads=2,maximum_F=6,new_B=0,new_PGD=0,new_environment=0,new_physical_starts=0,
            parent_reconstruction=False,old_legal_constructs_reused=True,utc=C.utc()))
        p=C.ROOT/'candidates'/S.PARENT/'FREEZE.json'
        C.atomic(OUT/'CHECK_BINDINGS.json',dict(sources=bindings,parent_freeze=dict(path=str(p),sha256=sha(p)),
            selection_receipt=dict(path=str(OUT/'ROOT_SELECTION.json'),sha256=sha(OUT/'ROOT_SELECTION.json')),utc=C.utc()))
        print('PUBLIC_HISTORY_FIXED2_PREPARED',[(c['task']['system'],c['t']) for c in cases])
if __name__=='__main__':main()
