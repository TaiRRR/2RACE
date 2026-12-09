import ast,hashlib,copy,shutil
import context as C
OUT=C.ROOT/'diagnostics/FIRST_RESPONSE_DOMINANCE_PROGRAM'
OLD=C.ROOT/'diagnostics/FIRST_RESPONSE_RETREAT_PROGRAM'
def new(n,s):
    assert not (C.ROOT/n).exists(),n
    ast.parse(s);C.atomic_bytes(C.ROOT/n,s.encode('utf-8'))

def main():
    s=(C.ROOT/'test_first_response_retreat_regions.py').read_text('utf-8').replace('first_response_retreat','first_response_dominance').replace('FIRST_RESPONSE_RETREAT_PROGRAM','FIRST_RESPONSE_DOMINANCE_PROGRAM')
    s=s.replace("                        assert distance[g,ap[i]]>distance[g,ps[i]]\n",'')
    s=s.replace("                    assert row['desired_joints']", "                    assert len(row['desired_joints'])<20\n                    assert row['desired_joints']")
    new('test_first_response_dominance_regions.py',s)
    s=(C.ROOT/'test_first_response_retreat_dispatch.py').read_text('utf-8').replace('first_response_retreat','first_response_dominance').replace('FIRST_RESPONSE_RETREAT_PROGRAM','FIRST_RESPONSE_DOMINANCE_PROGRAM')
    s=s.replace("            ms=S.install(system);", "            import first_response_retreat_candidate as actual_parent\n            actual_parent.install(system)\n            ms=S.install(system);")


    s=s.replace("k!=S.FIELD and 'seconds' not in k", "k not in (S.FIELD,'first_response_retreat_program') and 'seconds' not in k")
    new('test_first_response_dominance_dispatch.py',s)
    s=(C.ROOT/'test_first_response_retreat_reader.py').read_text('utf-8').replace('first_response_retreat','first_response_dominance').replace('FIRST_RESPONSE_RETREAT_PROGRAM','FIRST_RESPONSE_DOMINANCE_PROGRAM')


    s=s.replace('p.active_algorithm=D.S.PARENT','p.active_algorithm=D.S.EXECUTION_BASE')
    new('test_first_response_dominance_reader.py',s)
    s=(C.ROOT/'check_first_response_retreat.py').read_text('utf-8').replace('first_response_retreat','first_response_dominance').replace('FIRST_RESPONSE_RETREAT_PROGRAM','FIRST_RESPONSE_DOMINANCE_PROGRAM')
    a=s.index('    # The only post-scope');b=s.index('    close=',a)
    s=s[:a]+"    need(sha(C.ROOT/'first_response_dominance_core.py')==scope['sources']['first_response_dominance_core.py'],'UNCHANGED_CORE')\n"+s[b:]
    s=s.replace('R82_PUBLIC_NAVIGATION_RETREAT_REGION','R83_FIRST_RESPONSE_RETREAT_PROGRAM').replace('R82_COMPLETE_NONWINNING','R83_COMPLETE_NONWINNING')
    s=s.replace("'prepare_first_response_dominance_checks.py',",'')
    s=s.replace('metadata_fix_only=True','metadata_fix_only=False').replace('Pre-model reader correction binds diagnostic tag and checks recorded FP32 gradient norm; no case replacement or scientific change.','Exact new relative-dominance program bound before native queries; original two source identities retained.')
    new('check_first_response_dominance.py',s)
    C.atomic(OUT/'UNIVERSAL_GROUP_CLARIFICATION.json',dict(status='PRE_QUERY_REFINEMENT',original_derivation_note='universal group omitted',actual='Per-receiver universal group retains old strict-retreat subset; preserves nonempty original objectives and avoids empty complement.',model_calls=0,environment_calls=0,utc=C.utc()))
    print('DOMINANCE_CHECK_HARNESSES_READY',flush=True)
if __name__=='__main__':main()
