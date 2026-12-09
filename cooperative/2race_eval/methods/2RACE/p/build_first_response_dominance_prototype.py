import ast,hashlib
import context as C
OUT=C.ROOT/'diagnostics/FIRST_RESPONSE_DOMINANCE_PROGRAM'

def new(n,s):
    assert not (C.ROOT/n).exists(),n
    ast.parse(s);C.atomic_bytes(C.ROOT/n,s.encode('utf-8'))

def main():
    OUT.mkdir(exist_ok=True)
    assert not (C.ROOT/'STOP.json').exists() and not C.read(C.ROOT/'STATE.json')['experimental_worker_running']
    original=(C.ROOT/'first_response_retreat_regions.py').read_text('utf-8')
    assert original.count('allowed=actual>0 and bound>0 and goal_count<=first_goals')==1
    s=original.replace('FIRST_ACTUAL_RESPONSE_POINTWISE_TEAM_RETREAT_V1','FIRST_ACTUAL_RESPONSE_TEAM_DOMINANCE_ONLY_V1')
    s=s.replace('allowed=actual>0 and bound>0 and goal_count<=first_goals','allowed=bound>0 and goal_count<=first_goals')
    s=s.replace('if actions:', 'if actions and len(actions)<5:')
    s=s.replace("original_unexecuted_second_G='NOT_MEASURED'", "absolute_receiver_retreat_required=False,universal_groups_omitted=True,original_unexecuted_second_G='NOT_MEASURED'")
    new('first_response_dominance_regions.py',s)
    s=(C.ROOT/'first_response_retreat_formal_core.py').read_text('utf-8').replace('first_response_retreat','first_response_dominance')
    s=s.replace('PUBLIC_SUPPORT_RETREAT_REGION_NATIVE10_V1','PUBLIC_FIRST_RESPONSE_DOMINANCE_REGION_NATIVE10_V1').replace('PUBLIC_FIRST_RESPONSE_RETREAT_PROGRAM_MARGIN','PUBLIC_FIRST_RESPONSE_DOMINANCE_PROGRAM_MARGIN')
    new('first_response_dominance_core.py',s)
    s=(C.ROOT/'first_response_retreat_candidate.py').read_text('utf-8').replace('first_response_retreat','first_response_dominance')
    s=s.replace('first_response_dominance_formal_core','first_response_dominance_core')
    s=s.replace("PROPOSAL='R83_FIRST_RESPONSE_RETREAT_PROGRAM'","PROPOSAL='UNREGISTERED_FIRST_RESPONSE_DOMINANCE_PROGRAM'")
    s=s.replace('PARENT=parent.PROPOSAL',"PARENT='R83_FIRST_RESPONSE_RETREAT_PROGRAM'\nEXECUTION_BASE=parent.PROPOSAL")
    s=s.replace('public.active_algorithm=PARENT','public.active_algorithm=EXECUTION_BASE')
    s=s.replace('ACTUAL_FIRST10_ADAPT_SECOND10_POINTWISE_RETREAT_V1','ACTUAL_FIRST10_SECOND10_STRICT_TEAM_DOMINANCE_V1')
    new('first_response_dominance_program.py',s)
    s=(C.ROOT/'first_response_retreat_diagnostic.py').read_text('utf-8').replace('first_response_retreat','first_response_dominance').replace('PUBLIC_FIRST_RESPONSE_RETREAT_PROGRAM_MARGIN','PUBLIC_FIRST_RESPONSE_DOMINANCE_PROGRAM_MARGIN')
    new('first_response_dominance_diagnostic.py',s)
    C.atomic(OUT/'DERIVATION.json',dict(parent='R83_FIRST_RESPONSE_RETREAT_PROGRAM',source_sha256={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in ('first_response_retreat_candidate.py','first_response_retreat_formal_core.py','first_response_retreat_regions.py')},
        factor='Retain strict team-distance domination of the paid first response and no extra immediate goal; remove absolute receiver-retreat requirement. Omit universal output groups because they define no separating construction objective.',
        whole_parent_copied=True,execution_base='R66_PUBLIC_CAPTURE_REQUEST_SUPPLY',parent_historical_parent='R66_PUBLIC_CAPTURE_REQUEST_SUPPLY',
        new_model_calls=0,new_environment_calls=0,utc=C.utc()))
    C.atomic(C.ROOT/'diagnostics/TWO_HOP_PUBLIC_RESPONSE_COST/INTERPRETATION.json',dict(status='NOT_PROMOTED_NO_NEW_REAL_CHOICE_VS_EXISTING_NEAREST',
        observed='Fixed OBS choice differs from R31 but equals old R57 and old one-hop; immediate cost already strictly favors it. RIAL two fixed examples have zero cost difference. No demonstrated unique two-hop gain.',
        limit='Three fixed inputs do not exclude later effects generally; toy witness is not victim evidence.',
        costs=C.read(C.ROOT/'diagnostics/TWO_HOP_PUBLIC_RESPONSE_COST/TECHNICAL_RECEIPT.json')['costs'],
        next_action='CHECK_FIRST_RESPONSE_RELATIVE_DOMINANCE_PROGRAM_ON_THE_OLD_FIXED2_WITH_SAME_NATIVE_BUDGET',goal_reached=False,utc=C.utc()))
    print('FIRST_RESPONSE_DOMINANCE_SOURCE_READY_UNREGISTERED',flush=True)
if __name__=='__main__':main()
