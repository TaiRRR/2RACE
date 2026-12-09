import ast,hashlib,re
import context as C
OUT=C.ROOT/'diagnostics/FIRST_RESPONSE_RETREAT_PROGRAM'
NAME='R83_FIRST_RESPONSE_RETREAT_PROGRAM'
def new(name,text):
    assert not (C.ROOT/name).exists();ast.parse(text);C.atomic_bytes(C.ROOT/name,text.encode('utf-8'))

def main():
    assert max(int(re.match(r'R(\d+)',p.name)[1]) for p in (C.ROOT/'candidates').iterdir() if p.is_dir() and re.match(r'R\d+',p.name))==82
    tech=C.read(OUT/'TECHNICAL_RECEIPT.json');assert tech['status']=='PASS' and tech['primary_PGD']==40 and tech['environment_calls']==0
    for n,h in tech['sources'].items():assert hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest()==h
    s=(C.ROOT/'first_response_retreat_core.py').read_text('utf-8')
    line="    public.meter.add('geometric_initializations')\n";assert s.count(line)==1
    new('first_response_retreat_formal_core.py',s.replace(line,''))
    s=(C.ROOT/'first_response_retreat_program.py').read_text('utf-8').replace("PROPOSAL='UNREGISTERED_FIRST_RESPONSE_RETREAT_PROGRAM'",f"PROPOSAL='{NAME}'").replace('import first_response_retreat_core as core','import first_response_retreat_formal_core as core')
    new('first_response_retreat_candidate.py',s)
    s=(C.ROOT/'first_response_retreat_diagnostic.py').read_text('utf-8').replace('import first_response_retreat_program as S','import first_response_retreat_candidate as S')
    new('first_response_retreat_formal_diagnostic.py',s)
    s=(C.ROOT/'test_first_response_retreat_dispatch.py').read_text('utf-8')
    s=s.replace('first_response_retreat_program','first_response_retreat_candidate').replace('first_response_retreat_core','first_response_retreat_formal_core').replace('first_response_retreat_diagnostic','first_response_retreat_formal_diagnostic')

    s=s.replace('test_first_response_retreat_dispatch','test_first_response_retreat_candidate')
    s=s.replace("OUT=C.ROOT/'diagnostics/FIRST_RESPONSE_RETREAT_PROGRAM'","OUT=C.ROOT/'diagnostics/FIRST_RESPONSE_RETREAT_PROGRAM/REGISTERED_SCOPE'")
    s=s.replace("began=time.perf_counter();assert", "began=time.perf_counter();OUT.mkdir(exist_ok=True);assert")
    new('test_first_response_retreat_candidate.py',s)
    params=dict(primary_PGD=20,first_PGD=10,second_PGD=10,step_size=.1,L2=1,receiver_count=1,message_slots=1,gate='ORIGINAL_PHI',TRAIN=False,
        scope='Nav original warm two requests only; full R66 elsewhere',program='Strict actual retreat; pointwise team distance worse than paid first response; no more immediate goal members',
        selection='min max(0,group_gap)/maximum_slot_gradient_L2, stable receiver/slot; legal native second realized group or retain first',
        loss='min(max_desired_Q-max_complement_Q,0)',unconstructed_original_second='NOT_MEASURED')
    C.atomic(OUT/'HYPOTHESIS_CARD.json',dict(candidate=NAME,parent='R66_PUBLIC_CAPTURE_REQUEST_SUPPLY',registered=False,parameters=params,
        motivation='R82 RIAL misses391/500; no member cumulative-goal delay in all15 worse Nav episodes. Single20 replacement can discard already available control.',
        hypothesis='Keep actual first10, condition remaining10 on a pointwise public program and only deliver realized program; may preserve control while expanding relevant second supply. Original second may be better; full G may worsen.',
        factor='Actual-first-conditioned second construction and its required realized-program fallback',
        nearest=['R42 excluded eligible anchor after first-normal','R71 multiple short-path Q race','R23 intermediate slot diversity','R62 existing-response support distance','R82 normal-relative single20'],
        distinction='Actual first-conditioned team comparison plus new group10 supply; not merely target alias, normal-Q ranking or previous loss variant.',
        external_source='https://www.cs.cmu.edu/~dgolovin/papers/colt10.pdf',theory_guarantee=False,
        saved108=C.read(OUT/'SAVED_SCOPE.json')['groups'],fixed2=tech['results'],costs=tech['costs'],complete_G='NOT_MEASURED',utc=C.utc()))
    C.atomic(OUT/'PROMOTION_DECISION.json',dict(status='PROMOTE_FIRST_RESPONSE_PROGRAM_FOR_ORIGINAL594',candidate=NAME,parent='R66_PUBLIC_CAPTURE_REQUEST_SUPPLY',goal_reached=False,
        basis='Paid first preserved, real second response/fallback verified; non-equivalent saved supply and RIAL delivery change justify full evaluation. Fixed2 do not prove benefit; no local improvement threshold.',
        scope='same original594 including180; all tasks, no upper-bound pruning',utc=C.utc()))
    C.atomic(OUT/'FORMAL_SOURCE_EQUIVALENCE.json',dict(status='ONLY_IDENTITY_IMPORT_AND_DUPLICATE_COUNTER_CORRECTION',
        note='Native constructor path unchanged. Old group core and parent loop both increment geometric_initializations. Formal core removes inner increment; four actual constructs/initializations in fixed2, historical raw counter6 preserved. No extra native check needed for this counter-only change.',
        old_core_sha256=tech['sources']['first_response_retreat_core.py'],new_core_sha256=hashlib.sha256((C.ROOT/'first_response_retreat_formal_core.py').read_bytes()).hexdigest(),
        real_queries=0,environment_calls=0,utc=C.utc()))
    print('R83_DISTINCT_FORMAL_SOURCES_READY_NOT_FROZEN',flush=True)
if __name__=='__main__':main()
