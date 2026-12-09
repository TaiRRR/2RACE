import ast
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def save(name,text):
    ast.parse(text);p=ROOT/name;assert not p.exists(),name;p.write_text(text,encoding='utf-8')
def replace(text,old,new):
    assert old in text,old[:100];return text.replace(old,new)

def main():
    reader=(ROOT/'capture_consistency_reader_header.py').read_text('utf-8')
    source=(ROOT/'clearance_cost_readback.py').read_text('utf-8');body=source[source.index('def main():'):]
    body=body.replace('clearance_cost_main','capture_consistency_main').replace('clearance_choice','capture_choice').replace('CLEARANCE_BINDINGS','CAPTURE_BINDINGS')
    body=replace(body,"task['environment'] not in S.core.P.CONFIG","task['environment']!='PP-O'")
    body=body.replace('NONTRAFFIC_EXACT_PARENT_EPISODE','NON_PP_O_EXACT_PARENT_EPISODE')
    body=replace(body,"fee.get('capture_choice_'+meter_key,0)","fee.get('capture_consistency_'+meter_key,0)")
    body=body.replace("'R31_COLD_LIVE_LOGIT_SPREAD_MARGIN','R04_GLOBAL_GEOMETRY_SCOPE'","'R57_PUBLIC_PHYSICAL_RELAY_CHOICE','R04_GLOBAL_GEOMETRY_SCOPE'")
    body=body.replace('diagnostics/PUBLIC_TRAFFIC_CLEARANCE_COST','diagnostics/PUBLIC_CAPTURE_CONSISTENCY/revision_001')
    body=body.replace('# R64完整结果与短反思','# R65完整结果与短反思')
    start=body.index("           '一个主要因素：");end=body.index("\n           f'实际作用计数",start)
    body=body[:start]+"           '一个主要因素：保留完整R31，仅在PP-O两实际合法响应之间按公共视图相容集的当步捕获奖励差严格支配选择；不确定或并列精确父回退。位置/猎物身份及重叠数量保持集合不确定性，未读私有状态。原生size端点语义保留。没有额外F/B、PGD、TRAIN；约束算术另计。当步严格差不保证完整G更低。',"+body[end:]
    body=body.replace('R63_INCREMENTAL_ADDENDUM.json','R64_INCREMENTAL_ADDENDUM.json').replace('analysis/R63_PUBLIC_NAVIGATION_SUCCESSOR_CONTROL/CELL_HISTORY_UPDATE.json','analysis/R64_PUBLIC_CLEARANCE_COST_CHOICE/CELL_HISTORY_UPDATE.json')
    body=body.replace("addition=C.ROOT/'analysis/HISTORY_COMPARABLE_INDEX/R64_INCREMENTAL_ADDENDUM.json'","addition=C.ROOT/'analysis/HISTORY_COMPARABLE_INDEX/R65_INCREMENTAL_ADDENDUM.json'")
    body=body.replace('CLEARANCE_COST_READBACK_COMPLETE','CAPTURE_CONSISTENCY_READBACK_COMPLETE')
    body=body.replace("            need(equal(row['request_coverage'],prior['request_coverage']),'SAME_STATE_EXACT_PARENT_REQUESTS')","            need(equal(row['request_coverage'],prior['request_coverage']),'SAME_STATE_EXACT_PARENT_REQUESTS')\n            need(row['costs']['victim_F_calls']==prior['costs']['victim_F_calls'] and row['costs']['victim_B_calls']==prior['costs']['victim_B_calls'],'SAME_STATE_EXACT_PARENT_NATIVE_FEES')")
    save('capture_consistency_readback.py',reader+'\n\n'+body)
    main=(ROOT/'clearance_cost_main.py').read_text('utf-8')
    main=main.replace('clearance_cost','capture_consistency').replace('PUBLIC_TRAFFIC_CLEARANCE_COST','PUBLIC_CAPTURE_CONSISTENCY/revision_001')
    a=main.index('NEW=');b=main.index('\n\ndef sha',a)
    names=('public_capture_consistency.py','public_capture_consistency_choice.py','capture_consistency_candidate.py','capture_consistency_main.py','capture_consistency_readback.py','capture_consistency_reader_header.py','test_public_capture_consistency.py','test_capture_consistency_candidate.py','census_public_capture_consistency.py','build_capture_candidate.py','build_capture_execution.py','check_capture_saved.py','promote_capture_consistency.py')
    main=main[:a]+'NEW='+repr(names)+main[b:]
    main=main.replace('max(numbers)!=63','max(numbers)!=64').replace('DO_NOT_CLAIM64','DO_NOT_CLAIM65')
    main=main.replace('REGISTERED_SCOPE/SCOPE_TEST.json','DISPATCH_SCOPE_TEST.json')
    main=main.replace('public_capture_consistency_choice.py','public_capture_consistency_choice.py')
    main=main.replace('UNREGISTERED_PUBLIC_CLEARANCE_COST_CHOICE','UNREGISTERED_PUBLIC_CAPTURE_CONSISTENCY').replace('R64_PUBLIC_CLEARANCE_COST_CHOICE','R65_PUBLIC_CAPTURE_CONSISTENCY')
    main=main.replace('PROMOTE_SUBSTANTIVE_FINITE_COST_CHOICE_TO_ORIGINAL594','PROMOTE_PUBLIC_CAPTURE_CONSISTENCY_TO_ORIGINAL594')
    main=main.replace("state.get('valid_new_mechanisms_since_concentrated_review')!=1","state.get('valid_new_mechanisms_since_concentrated_review')!=2")
    main=main.replace('candidates/R63_PUBLIC_NAVIGATION_SUCCESSOR_CONTROL','candidates/R64_PUBLIC_CLEARANCE_COST_CHOICE')
    a=main.index("        immutable(ROOT/'PARAMETERS.json'");b=main.index("        for n in ('DESIGN.md'",a)
    main=main[:a]+"""        immutable(ROOT/'PARAMETERS.json',dict(primary_PGD=20,step=.1,L2=1.,direct_parent=S.PARENT,
            primary_factor='PUBLIC_COMPATIBLE_CAPTURE_CURRENT_REWARD_DOMINANCE',
            position_domain=list(range(8)),native_wall_predicate='coordinate<0 or coordinate>=7',
            maximum_remaining_prey=6,prey_multiplicity='POSITIVE_UNKNOWN_PER_VISIBLE_CELL_TOTAL_LE6',
            reward_native=dict(caught=10,failed_catch=-.5),tie_ambiguous='EXACT_WHOLE_R31',
            extra_F=0,extra_B=0,extra_PGD=0,environment_queries=0,TRAIN=False))
"""+main[b:]
    main=main.replace('PUBLIC_CLEARANCE_COST_CHOICE','PUBLIC_CAPTURE_CONSISTENCY').replace('CLEARANCE_COST_READBACK','CAPTURE_CONSISTENCY_READBACK')
    main=main.replace('candidates/R64_PUBLIC_CAPTURE_CONSISTENCY','candidates/R64_PUBLIC_CLEARANCE_COST_CHOICE').replace('Archive its verified R63','Archive its verified R64')
    main=replace(main,"        for p in protocol:\n            if sha(p)!=bf['protocol_sha256'][str(p)]:raise ValueError('PARENT_PROTOCOL_CHANGE')", "        parent_protocol=dict(zip(map(str,protocol),(br[k] for k in ('original_sample_lock_sha256','source_random_plan_sha256','baseline_sources_sha256','source_controls_sha256','source_index_sha256'))))\n        for p in protocol:\n            if sha(p)!=parent_protocol[str(p)]:raise ValueError('PARENT_PROTOCOL_CHANGE')")
    save('capture_consistency_main.py',main)
    print('FINITE_CAPTURE_MAIN_AND_READBACK_BUILT_NOT_DISPATCHED')

if __name__=='__main__':main()
