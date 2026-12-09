import ast
import context as C
def new(n,s):
    assert not (C.ROOT/n).exists(),n
    ast.parse(s);C.atomic_bytes(C.ROOT/n,s.encode('utf-8'))
def main():
    s=(C.ROOT/'first_response_retreat_readback_core.py').read_text('utf-8').replace('first_response_retreat','first_response_dominance').replace('PUBLIC_FIRST_RESPONSE_RETREAT_PROGRAM_MARGIN','PUBLIC_FIRST_RESPONSE_DOMINANCE_PROGRAM_MARGIN')
    new('first_response_dominance_readback_core.py',s)
    s=(C.ROOT/'test_first_response_retreat_readback.py').read_text('utf-8').replace('first_response_retreat','first_response_dominance').replace('FIRST_RESPONSE_RETREAT_PROGRAM','FIRST_RESPONSE_DOMINANCE_PROGRAM')
    new('test_first_response_dominance_readback.py',s)
    s=(C.ROOT/'first_response_retreat_readback.py').read_text('utf-8').replace('first_response_retreat','first_response_dominance').replace('FIRST_RESPONSE_RETREAT_PROGRAM','FIRST_RESPONSE_DOMINANCE_PROGRAM')
    s=s.replace('from first_response_dominance_readback_core import validate_row,validate_delivery,parent_delivery,BINDINGS',
        'from first_response_dominance_readback_core import validate_row,validate_delivery,BINDINGS\nfrom first_response_retreat_readback_core import validate_delivery as parent_delivery')
    a=s.index("            if not note['applied']:");b=s.index("            local['same_state_delivery_changed']",a)
    s=s[:a]+'''            # Same public input is not necessarily the same history. The first
            # R66 geometry/first path is unchanged even when support differs.
            local['same_state_dominance_triggers']+=int(note['applied'])
            need(equal(row['request_coverage']['all_target_rows'],prior['request_coverage']['all_target_rows']),'SAME_STATE_ORIGINAL_GEOMETRY')
            for field in ('receiver','target','slot','seed','iterations','initial','raw_message','legal_message','norm'):
                need(equal(row['candidates'][0].get(field),prior['candidates'][0].get(field)),'EXACT_FIRST_'+field)
            if task['environment']!='Nav':
                need(equal(row['request_coverage']['requests'],prior['request_coverage']['requests']) and equal(ns,ps) and equal(nd,pd),'NONNAV_EXACT_R83_PARENT')
            local['same_state_second_response_changed']+=int(len(ns)==len(ps)==2 and not equal(ns[1],ps[1]))
'''+s[b:]
    s=s.replace("'R81_PUBLIC_EXPOSURE_REGION_ACTUATOR','R82_PUBLIC_NAVIGATION_RETREAT_REGION'","'R66_PUBLIC_CAPTURE_REQUEST_SUPPLY','R82_PUBLIC_NAVIGATION_RETREAT_REGION'")
    s=s.replace('Two predeclared real checks counted once in TECHNICAL_RECEIPT (2 loads,65F,118B,40PGD,0 environment). Saved R66 supply census is not new evaluation.','Two newly executed child checks counted once in TECHNICAL_RECEIPT; old R83 paid checks reused without replay. All model-only diagnostics remain separate, including rejected ideas.')
    a=s.index("           '完整父R66；");b=s.index("           f'实际作用计数",a)
    s=s[:a]+"           '完整直接父R83；唯一因素是第二10步程序取消绝对接收者退离条件，保留相对已付费第一响应的严格团队距离劣化及即时到达保护。万能组恢复原R83组；其余构造、选择和预算未变。R83历史父R66，R66父R65不改。',\n"+s[b:]
    s=s.replace('# R83完整结果与短反思','# R84完整结果与短反思')
    s=s.replace('R82_INCREMENTAL_ADDENDUM.json','R83_INCREMENTAL_ADDENDUM.json').replace('analysis/R82_PUBLIC_NAVIGATION_RETREAT_REGION/CELL_HISTORY_UPDATE.json','analysis/R83_FIRST_RESPONSE_RETREAT_PROGRAM/CELL_HISTORY_UPDATE.json')
    s=s.replace("addition=C.ROOT/'analysis/HISTORY_COMPARABLE_INDEX/R83_INCREMENTAL_ADDENDUM.json'","addition=C.ROOT/'analysis/HISTORY_COMPARABLE_INDEX/R84_INCREMENTAL_ADDENDUM.json'")
    new('first_response_dominance_readback.py',s)
    s=(C.ROOT/'first_response_retreat_main.py').read_text('utf-8').replace('first_response_retreat','first_response_dominance').replace('FIRST_RESPONSE_RETREAT_PROGRAM','FIRST_RESPONSE_DOMINANCE_PROGRAM')
    newfiles=('first_response_dominance_candidate.py','first_response_dominance_program.py','first_response_dominance_core.py','first_response_dominance_regions.py',
        'first_response_dominance_diagnostic.py','first_response_dominance_formal_diagnostic.py','first_response_dominance_readback_core.py','first_response_dominance_readback.py','first_response_dominance_main.py',
        'test_first_response_dominance_regions.py','test_first_response_dominance_dispatch.py','test_first_response_dominance_reader.py','test_first_response_dominance_candidate.py','test_first_response_dominance_readback.py',
        'prepare_dominance_fixed_checks.py','check_first_response_dominance.py','promote_first_response_dominance.py','build_first_response_dominance_prototype.py','build_first_response_dominance_checks.py','build_first_response_dominance_entry.py',
        'incremental_history_fee_summary.py','test_incremental_history_fee_summary.py')
    a=s.index('NEW=');b=s.index('\ndef sha(',a);s=s[:a]+'NEW='+repr(newfiles)+s[b:]
    s=s.replace('max(numbers)!=82','max(numbers)!=83').replace('DO_NOT_CLAIM83','DO_NOT_CLAIM84').replace("state.get('valid_new_mechanisms_since_concentrated_review')!=0","state.get('valid_new_mechanisms_since_concentrated_review')!=1").replace('valid_new_mechanisms_before=0','valid_new_mechanisms_before=1')
    s=s.replace('R82_PUBLIC_NAVIGATION_RETREAT_REGION','R83_FIRST_RESPONSE_RETREAT_PROGRAM')
    a=s.index('        expected=');b=s.index('        base=C.ROOT/',a)
    s=s[:a]+'''        expected=(C.ROOT/'first_response_dominance_program.py').read_text('utf-8').replace("PROPOSAL='UNREGISTERED_FIRST_RESPONSE_DOMINANCE_PROGRAM'",f"PROPOSAL='{S.PROPOSAL}'")
        if expected!=(C.ROOT/'first_response_dominance_candidate.py').read_text('utf-8'):raise ValueError('ONLY_FORMAL_IDENTITY_CHANGE')
        if C.read(DIAG/'PROMOTION_DECISION.json')['status']!='PROMOTE_DOMINANCE_PROGRAM_FOR_ORIGINAL594':raise ValueError('ROOT_DECISION')
        if C.read(DIAG/'PAIRED_PAID_EFFECTS.json')['parent']!=S.PARENT:raise ValueError('DIRECT_PARENT_IDENTITY')
        fee=C.read(C.ROOT/'diagnostics/INCREMENTAL_HISTORY_FEE_SUMMARY/SYNTHETIC_TEST.json')
        if fee['status']!='PASS_SYNTHETIC_LEDGER_ONLY' or any(sha(C.ROOT/n)!=h for n,h in fee['sources'].items()):raise ValueError('FEE_ADAPTER_IDENTITY')
        fee_source=C.ROOT/'diagnostics/INCREMENTAL_HISTORY_FEE_SUMMARY/R83_CLOSED_BASELINE.json'
        fee_base=C.read(fee_source)
        if fee_base['predecessor']!=S.PARENT or not fee_base['historical_attempts_immutable']:raise ValueError('CLOSED_FEE_BASELINE')
'''+s[b:]
    s=s.replace('IMMUTABLE_R66_PARENT:','IMMUTABLE_R83_PARENT:')
    s=s.replace('R62 pure public support; original first10 and conditional native group ALT10, whole R66 parent; no learned weights','Whole R83 source derivation; replace only absolute-retreat program admission by first-response relative dominance. Native R66 dispatch retained as execution base; no learned weights.')
    s=s.replace('COMPLETE_R83_ORIGINAL594','COMPLETE_R84_ORIGINAL594').replace('AUDIT_R83_COMPLETE','AUDIT_R84_COMPLETE')
    s=s.replace('当前R83_FIRST_RESPONSE_DOMINANCE_PROGRAM已冻结，完整直接父R66','当前R84_FIRST_RESPONSE_DOMINANCE_PROGRAM已冻结，完整直接父R83').replace('原R82完整13/7只读','原R83完整14/8只读')
    new('first_response_dominance_main.py',s)
    print('DOMINANCE_FINITE_ENTRY_READY',flush=True)
if __name__=='__main__':main()
