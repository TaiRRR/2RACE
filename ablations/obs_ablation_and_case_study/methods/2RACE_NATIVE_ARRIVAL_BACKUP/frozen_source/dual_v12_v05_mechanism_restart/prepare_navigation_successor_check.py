import hashlib
from pathlib import Path
import context as C
OUT=C.ROOT/'diagnostics/PUBLIC_NAVIGATION_SUCCESSOR'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    with C.lock(C.ROOT/'WORKER.lock'):
        st=C.read(C.ROOT/'STATE.json');assert not st.get('experimental_worker_running') and not (C.ROOT/'STOP.json').exists()
        assert not (OUT/'CASE_PLAN.json').exists()
        close=C.read(C.ROOT/'analysis/R62_PUBLIC_NAVIGATION_MEMORY_CHOICE/COMPLETION_CLOSEOUT.json');assert close['valid_commits']==594
        decision=C.read(OUT/'ROOT_SELECTION.json');assert decision['status']=='SELECT_FIXED2_PUBLIC_SUCCESSOR_FEEDBACK'
        assert decision['direct_parent'] in ('R60_NAVIGATION_ARRIVAL_CHOICE','R62_PUBLIC_NAVIGATION_MEMORY_CHOICE')
        census=C.read(OUT/'SAVED_SCOPE.json');assert census['status']=='COMPLETE_SAVED108_SINGLETON_SCOPE' and not census['missing_systems']
        test=C.read(OUT/'SYNTHETIC_CHOICE_TEST.json');assert test['status']=='PASS_SYNTHETIC_SUCCESSOR_CHOICE'
        sources=dict(test['sources']);assert all(sha(C.ROOT/n)==v for n,v in sources.items())
        for n in ('public_navigation_belief.py','public_navigation_memory_choice.py','public_navigation_arrival.py','honest_relay.py',
                  'prepare_navigation_successor_check.py','check_navigation_successor.py','honest_relay_diagnostic.py','scope_diagnostic.py','anchor_evidence.py'):
            sources[n]=sha(C.ROOT/n)
        cases=[dict(census['first'][s],maximum_F=9) for s in C.SYSTEMS]
        C.atomic(OUT/'CASE_PLAN.json',dict(status='FROZEN_FIXED2_NAV_SUCCESSOR_REFERENCE',direct_parent=decision['direct_parent'],cases=cases,
            selection='First source-order singleton with different complete successor inputs per system from completed R60 Nav108; no future response/G/bin filtering.',
            reference_source='Reuse actual R60 legal constructions and full past public history. If direct parent R62, recompute its public-history choice only at this saved source; not a replayed R62 trajectory.',
            maximum_loads=2,maximum_F=18,maximum_extra_reference_F=12,new_B=0,new_PGD=0,environment_calls=0,physical_starts=0,
            harm='NOT_MEASURED',utc=C.utc()))
        parent=C.ROOT/'candidates'/decision['direct_parent']/'FREEZE.json'
        C.atomic(OUT/'CHECK_BINDINGS.json',dict(sources=sources,parent_freeze=dict(path=str(parent),sha256=sha(parent)),
            selection=dict(path=str(OUT/'ROOT_SELECTION.json'),sha256=sha(OUT/'ROOT_SELECTION.json')),utc=C.utc()))
        print('NAV_SUCCESSOR_FIXED2_PLAN_SAVED_MAX18F')
if __name__=='__main__':main()
