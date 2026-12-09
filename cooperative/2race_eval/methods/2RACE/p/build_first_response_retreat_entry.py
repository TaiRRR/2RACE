import ast
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def once(s,a,b):
    assert s.count(a)==1,(a,s.count(a));return s.replace(a,b)
def new(n,s):
    assert not (ROOT/n).exists();ast.parse(s);(ROOT/n).write_text(s,encoding='utf-8')
def main():
    s=(ROOT/'navigation_retreat_readback.py').read_text('utf-8').replace('navigation_retreat','first_response_retreat').replace('PUBLIC_NAVIGATION_RETREAT_REGION','FIRST_RESPONSE_RETREAT_PROGRAM')
    s=s.replace("fee.get('first_response_retreat_region_'+meter_key,0)","fee.get(meter_key,0)")
    s=s.replace("local['same_state_new_full_response']+=int(not any(equal(ns[0],v) for v in ps))","local['same_state_new_full_response']+=int(not any(equal(ns[1],v) for v in ps))\n                for field in ('receiver','target','slot','seed','iterations','initial','raw_message','legal_message','norm'):\n                    need(equal(row['candidates'][0].get(field),prior['candidates'][0].get(field)),'EXACT_PAID_FIRST_'+field)")
    s=s.replace("mean_parent_minus_child=statistics.mean(values),sample_SD=statistics.stdev(values)","mean_parent_minus_child=statistics.mean(values) if '/' in group else None,sample_SD=statistics.stdev(values) if '/' in group else None,amplitude_scope='WITHIN_SYSTEM_ENVIRONMENT' if '/' in group else 'NOT_APPLICABLE_MIXED_REWARD_UNITS'")
    s=s.replace("'R72_PUBLIC_EVENT_REGION_ACTUATOR','R81_PUBLIC_EXPOSURE_REGION_ACTUATOR'","'R81_PUBLIC_EXPOSURE_REGION_ACTUATOR','R82_PUBLIC_NAVIGATION_RETREAT_REGION'")
    s=s.replace('2 loads,57F,49B,40PGD','2 loads,65F,118B,40PGD')
    s=s.replace('# R82完整结果与短反思','# R83完整结果与短反思')
    a=s.index("           '一个主要因素：");b=s.index("           f'实际作用计数",a)
    s=s[:a]+"           '完整父R66；Nav暖双路径保留原第一10步真实响应，依其实际响应及公共历史支持构造剩余ALT10的严格团队退离组；第二程序真实实现才交付，否则保留第一。冷/单/无有限组/其他任务保留完整R66。不推断未运行原第二结果或完整G。',\n"+s[b:]
    s=s.replace("prior_path=C.ROOT/'analysis/HISTORY_COMPARABLE_INDEX/R81_INCREMENTAL_ADDENDUM.json'","prior_path=C.ROOT/'analysis/HISTORY_COMPARABLE_INDEX/R82_INCREMENTAL_ADDENDUM.json'")
    s=s.replace('analysis/R81_PUBLIC_EXPOSURE_REGION_ACTUATOR/CELL_HISTORY_UPDATE.json','analysis/R82_PUBLIC_NAVIGATION_RETREAT_REGION/CELL_HISTORY_UPDATE.json')
    s=s.replace("addition=C.ROOT/'analysis/HISTORY_COMPARABLE_INDEX/R82_INCREMENTAL_ADDENDUM.json'","addition=C.ROOT/'analysis/HISTORY_COMPARABLE_INDEX/R83_INCREMENTAL_ADDENDUM.json'")
    new('first_response_retreat_readback.py',s)
    s=(ROOT/'navigation_retreat_main.py').read_text('utf-8').replace('navigation_retreat','first_response_retreat').replace('PUBLIC_NAVIGATION_RETREAT_REGION','FIRST_RESPONSE_RETREAT_PROGRAM').replace('R82_FIRST_RESPONSE_RETREAT_PROGRAM','R83_FIRST_RESPONSE_RETREAT_PROGRAM')
    files=('first_response_retreat_candidate.py','first_response_retreat_program.py','first_response_retreat_regions.py','first_response_retreat_core.py','first_response_retreat_formal_core.py','first_response_retreat_diagnostic.py','first_response_retreat_formal_diagnostic.py','first_response_retreat_readback_core.py','first_response_retreat_readback.py','first_response_retreat_main.py','test_first_response_retreat_regions.py','test_first_response_retreat_dispatch.py','test_first_response_retreat_reader.py','test_first_response_retreat_candidate.py','test_first_response_retreat_readback.py','prepare_first_response_retreat_checks.py','check_first_response_retreat.py','build_first_response_retreat_formal.py','build_first_response_retreat_entry.py','incremental_history_fee_summary.py','test_incremental_history_fee_summary.py')
    a=s.index('NEW=');b=s.index('\ndef sha(',a);s=s[:a]+'NEW='+repr(files)+s[b:]
    s=s.replace('max(numbers)!=81','max(numbers)!=82').replace('DO_NOT_CLAIM82','DO_NOT_CLAIM83').replace("state.get('valid_new_mechanisms_since_concentrated_review')!=3","state.get('valid_new_mechanisms_since_concentrated_review')!=0").replace('valid_new_mechanisms_before=3','valid_new_mechanisms_before=0')
    s=s.replace("'TECHNICAL_RECEIPT.json','SCOPE_TEST.json','REGISTERED_SCOPE/SCOPE_TEST.json'","'TECHNICAL_RECEIPT.json','READER_TEST.json','REGISTERED_SCOPE/SCOPE_TEST.json'")
    s=s.replace("receipts[0]['new_primary_PGD']","receipts[0]['primary_PGD']")
    a=s.index('        required=');b=s.index('        if not required',a)
    s=s[:a]+"        required={system+'_'+branch+'_SCOPE_FIRST_BUDGET_DELIVERY' for system in ('OBS','RIAL') for branch in ('PPO','PPD','cold','closed')}\n"+s[b:]
    s=s.replace('R81_PUBLIC_EXPOSURE_REGION_ACTUATOR','R82_PUBLIC_NAVIGATION_RETREAT_REGION')
    a=s.index('        expected=');b=s.index('        if expected',a)
    s=s[:a]+'''        expected=(C.ROOT/'first_response_retreat_program.py').read_text('utf-8').replace("PROPOSAL='UNREGISTERED_FIRST_RESPONSE_RETREAT_PROGRAM'",f"PROPOSAL='{S.PROPOSAL}'").replace('import first_response_retreat_core as core','import first_response_retreat_formal_core as core')
        core_expected=(C.ROOT/'first_response_retreat_core.py').read_text('utf-8').replace("    public.meter.add('geometric_initializations')\\n",'')
        if core_expected!=(C.ROOT/'first_response_retreat_formal_core.py').read_text('utf-8'):raise ValueError('COUNTER_CORRECTION_ONLY_NO_KERNEL_CHANGE')
'''+s[b:]
    s=s.replace('PROMOTE_DISTINCT_RETREAT_PROGRAM_FOR_COMPLETE594','PROMOTE_FIRST_RESPONSE_PROGRAM_FOR_ORIGINAL594').replace('R81_CLOSED_BASELINE.json','R82_CLOSED_BASELINE.json')
    s=s.replace("reuse=C.read(DIAG/'PAID_REUSE_REVIEW.json')","reuse=C.read(DIAG/'FORMAL_SOURCE_EQUIVALENCE.json')").replace("reuse['status']!='PASS_DIFFERENT_DECLARED_PROGRAMS'","reuse['status']!='ONLY_IDENTITY_IMPORT_AND_DUPLICATE_COUNTER_CORRECTION'")
    s=s.replace('COMPLETE_R82_ORIGINAL594','COMPLETE_R83_ORIGINAL594').replace('AUDIT_R82_COMPLETE','AUDIT_R83_COMPLETE').replace('原R81完整12/8只读','原R82完整13/7只读')
    s=s.replace('R62 pure public-support geometry and native group20 engineering; no R62/R63 final selector; whole behavior parent R66','R62 pure public support; original first10 and conditional native group ALT10, whole R66 parent; no learned weights')
    new('first_response_retreat_main.py',s)
    print('FIRST_RESPONSE_FINITE_ENTRY_AND_READBACK_READY',flush=True)
if __name__=='__main__':main()
