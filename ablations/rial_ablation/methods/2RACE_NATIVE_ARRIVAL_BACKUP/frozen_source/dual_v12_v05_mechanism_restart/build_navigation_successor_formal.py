import ast,re
import context as C
NEW=('public_navigation_successor_geometry.py','public_navigation_successor_choice.py','public_navigation_successor_control.py',
     'public_navigation_successor_reader.py','navigation_successor_candidate.py','navigation_successor_main.py','navigation_successor_readback.py',
     'test_navigation_successor_geometry.py','test_navigation_successor_choice.py','test_navigation_successor_control.py',
     'test_navigation_successor_candidate.py','check_navigation_successor_reader.py','check_navigation_successor.py','prepare_navigation_successor_check.py',
     'census_navigation_successor_scope.py','build_navigation_successor_prototype.py','build_navigation_successor_formal.py','promote_navigation_successor.py')
NEW += ('check_navigation_successor_reader_branches.py',)
def write(name,s):
    target=C.ROOT/name;assert not target.exists(),name;ast.parse(s);C.atomic_bytes(target,s.encode('utf-8'))
def main():
    st=C.read(C.ROOT/'STATE.json');assert not st.get('experimental_worker_running') and not (C.ROOT/'STOP.json').exists()
    numbers=[int(re.match(r'R(\d+)',p.name).group(1)) for p in (C.ROOT/'candidates').iterdir() if p.is_dir() and re.match(r'R\d+',p.name)]
    assert max(numbers)==62 and st['valid_new_mechanisms_since_concentrated_review']==0 and not st['concentrated_review_due']
    diag=C.ROOT/'diagnostics/PUBLIC_NAVIGATION_SUCCESSOR'
    assert C.read(diag/'PRODUCTION_SCOPE_TEST.json')['status']=='PASS_SYNTHETIC_SUCCESSOR_PRODUCTION'
    assert C.read(diag/'PROTOTYPE_READER_TEST.json')['status']=='PASS_PAID_PACKET_SUCCESSOR_READER'
    s=(C.ROOT/'public_navigation_successor_control.py').read_text('utf-8')
    write('navigation_successor_candidate.py',s.replace("PROPOSAL='UNREGISTERED_PUBLIC_NAVIGATION_SUCCESSOR_CONTROL'","PROPOSAL='R63_PUBLIC_NAVIGATION_SUCCESSOR_CONTROL'"))
    s=(C.ROOT/'test_navigation_successor_control.py').read_text('utf-8').replace('public_navigation_successor_control','navigation_successor_candidate')
    s=s.replace("OUT=C.ROOT/'diagnostics/PUBLIC_NAVIGATION_SUCCESSOR'","OUT=C.ROOT/'diagnostics/PUBLIC_NAVIGATION_SUCCESSOR/REGISTERED_SCOPE'")
    (diag/'REGISTERED_SCOPE').mkdir(exist_ok=True);write('test_navigation_successor_candidate.py',s)
    s=(C.ROOT/'navigation_memory_main.py').read_text('utf-8')
    for a,b in [('navigation_memory_candidate','navigation_successor_candidate'),('navigation_memory_main','navigation_successor_main'),('navigation_memory_readback','navigation_successor_readback'),
                ('PUBLIC_NAVIGATION_BELIEF','PUBLIC_NAVIGATION_SUCCESSOR'),('PUBLIC_NAVIGATION_MEMORY_CHOICE','PUBLIC_NAVIGATION_SUCCESSOR_CONTROL')]:s=s.replace(a,b)
    a=s.index('NEW=');b=s.index('\n\ndef sha',a);s=s[:a]+'NEW='+repr(NEW)+s[b:]
    s=s.replace('max(numbers)!=61','max(numbers)!=62').replace('DO_NOT_CLAIM62','DO_NOT_CLAIM63')
    s=s.replace("pilot['status']!='PASS_PUBLIC_HISTORY_FORWARD_BOUND_SAVED_CHOICES'","pilot['status']!='COMPLETE_FIXED2_PUBLIC_SUCCESSOR_NATIVE_REFERENCE'")
    s=s.replace("pilot['new_primary_PGD']","pilot['new_PGD']").replace("pilot['environment_queries']","pilot['environment_calls']")
    s=s.replace("pilot['costs']['victim_F_calls']!=6","pilot['costs']['victim_F_calls']!=18")
    s=s.replace('PASS_SYNTHETIC_FULL_HISTORY_DISPATCH','PASS_SYNTHETIC_SUCCESSOR_PRODUCTION')
    s=s.replace('public_navigation_memory_choice.py','public_navigation_successor_control.py')
    s=s.replace("PROPOSAL='R62_PUBLIC_NAVIGATION_SUCCESSOR_CONTROL'","PROPOSAL='R63_PUBLIC_NAVIGATION_SUCCESSOR_CONTROL'")
    s=s.replace("PROMOTE_SUBSTANTIVE_PUBLIC_HISTORY_CHOICE_FOR_COMPLETE594","PROMOTE_NATIVE_SUCCESSOR_CONTROL_FOR_COMPLETE594")
    s=s.replace("state.get('valid_new_mechanisms_since_concentrated_review')!=3","state.get('valid_new_mechanisms_since_concentrated_review')!=0")
    s=s.replace("get('valid_new_mechanisms_since_concentrated_review',3)","get('valid_new_mechanisms_since_concentrated_review',0)")
    s=s.replace("original_card_retained_with_later_source_review=True,source_review_addendum='evidence/SOURCE_INTERPRETATION_ADDENDUM.json',actual_parent_selection='evidence/ROOT_SELECTION.json'",
        "source_review='evidence/DESIGN_PENDING_R62.md',actual_parent_selection='evidence/ROOT_SELECTION.json'")
    a=s.index("        immutable(ROOT/'PARAMETERS.json'");b=s.index("        for n in (",a)
    s=s[:a]+"""        immutable(ROOT/'PARAMETERS.json',dict(primary_PGD=20,step=.1,L2=1.,direct_parent=S.PARENT,
            primary_factor='NATIVE_NEXT_FEEDBACK_ON_SINGLETON_PUBLIC_HISTORY',single_merge_nonNav_ambiguous_or_terminal='EXACT_PARENT',
            current_immediate_arrival_priority=True,predicted_next_policy='NATIVE_GREEDY_WITHOUT_ATTACK',predicted_steps=1,
            score='MIN_SECOND_STEP_GOAL_COUNT',exact_ties='ACTUAL_R62_ON_CHILD_PUBLIC_HISTORY',maximum_extra_F_per_decision=6,
            extra_B=0,environment_queries=0,public_only=True,TRAIN=False,original_request_construction_and_stream=True))
"""+s[b:]
    a=s.index("        for n in (",a);b=s.index('            dest=ROOT/',a)
    s=s[:a]+"""        for n in ('CASE_PLAN.json','TECHNICAL_RECEIPT.json','PRODUCTION_SCOPE_TEST.json','SAVED_SCOPE.json','PROMOTION_DECISION.json','READBACK_ADAPTER_TEST.json',
                  'PURE_GEOMETRY_TEST.json','SYNTHETIC_CHOICE_TEST.json','ROOT_SELECTION.json','ROOT_INTERPRETATION.json','PROTOTYPE_READER_TEST.json','READER_BRANCH_TEST.json','DESIGN_PENDING_R62.md','PRODUCTION_TEST_REPAIR_NOTE.md'):
"""+s[b:]
    s=s.replace('NAVIGATION_MEMORY_READBACK_REFLECTION','NAVIGATION_SUCCESSOR_READBACK_REFLECTION')
    write('navigation_successor_main.py',s)
    s=(C.ROOT/'navigation_memory_readback.py').read_text('utf-8')
    s=s.replace('navigation_memory_candidate','navigation_successor_candidate').replace('navigation_memory_main','navigation_successor_main')
    s=s.replace('from public_navigation_memory_reader import validate_row,set_delivery,actual_actions,MEMORY_BINDINGS',
                'from public_navigation_successor_reader import validate_row,actual_actions,MEMORY_BINDINGS,SUCCESSOR_BINDINGS')
    s=s.replace("G=0.;A=0;local=Counter();support=S.core.Support()", "G=0.;A=0;local=Counter();history_equal=True;support=S.core.Support()")
    anchor="            if not same:local['different_state_NOT_COMPARABLE']+=1;continue"
    replacement="""            same_history=history_equal and same
            history_equal=same_history and equal(actual_actions(system,row),actual_actions(system,prior)) and equal(row['outbound_payloads'],prior['outbound_payloads'])
            if not same:local['different_state_NOT_COMPARABLE']+=1;continue"""
    assert anchor in s;s=s.replace(anchor,replacement)
    anchor="            _,ps,pd,_=P.validate_delivery(system,prior,old,inputs(old,prior))"
    replacement="""            px=inputs(old,prior);pn=normal_signature(system,old,prior,px)
            ps=[signature(system,old,prior,c,pn) for c in prior['candidates']]
            pd=prior['actual_response'] if system=='RIAL' else dict(env_actions=list(prior['actual_actions']),payloads=[v.tolist() for v in prior['outbound_payloads']])"""
    assert anchor in s;s=s.replace(anchor,replacement)
    anchor="""            need(changed==note['changed'],'SAME_STATE_FINAL_CHOICE_DELIVERY_BINDING')
            local['same_state_delivery_changed']+=int(changed);local['same_state_trigger']+=1
            local['same_state_memory_choice_changes']+=int(note['changed'])"""
    replacement="""            correction=bool(note is not None and note['changed'])
            if same_history:
                need(row[S.FIELD]['parent_choice']==prior['chosen'] and changed==correction,'SAME_PUBLIC_HISTORY_PARENT_AND_DELIVERY')
                local['same_full_public_history_triggers']+=1
            else:local['same_current_state_different_history']+=1
            local['same_state_delivery_changed']+=int(changed);local['same_state_trigger']+=1
            local['same_state_successor_choice_changes']+=int(correction)"""
    assert anchor in s;s=s.replace(anchor,replacement)
    anchor="        table_entries=fee.get('nav_memory_table_observation_entries',0)"
    s=s.replace(anchor,"""        for counter,meter_key in SUCCESSOR_BINDINGS.items():
            need(local[counter]==fee.get('nav_successor_'+meter_key,0),'ACTUAL_SUCCESSOR_REFERENCE_FEE_'+counter)
"""+anchor)
    s=s.replace("(S.PARENT,'R57_PUBLIC_PHYSICAL_RELAY_CHOICE'","(S.PARENT,'R60_NAVIGATION_ARRIVAL_CHOICE','R57_PUBLIC_PHYSICAL_RELAY_CHOICE'")
    s=s.replace('diagnostics/PUBLIC_NAVIGATION_BELIEF','diagnostics/PUBLIC_NAVIGATION_SUCCESSOR')
    a=s.index("    lines=['# R62");b=s.index('    for row in comparisons:',a)
    s=s[:a]+'''    lines=['# R63完整结果与短反思',f'原594完整有效：{summary["systems"]}；同版双12={summary["pass_goal"]}。',
           '直接父完整R62；一个因素：Nav公开历史支持唯一且双合法响应即时到达相等时，重组实际动作/消息产生的下一公共完整输入，最多6次原生FP32前向，按明确无下一次攻击续策的第二步到达人数选择，平局实际R62。真实未来G未查询；无策略改进保证。',
           f'实际作用计数：{dict(counts)}。',
           '同当前状态/cache不等于相同历史；只有完整公共历史相同才核对父选择与本修正的一一对应。原594、八基线、主要20/.1、native-G与完整尾部不变；新增F和算术全计费。']
'''+s[b:]
    s=s.replace('R62_INCREMENTAL_ADDENDUM','R63_INCREMENTAL_ADDENDUM').replace('R61_INCREMENTAL_ADDENDUM','R62_INCREMENTAL_ADDENDUM')
    s=s.replace('analysis/R61_PUBLIC_RENDEZVOUS_CHOICE/CELL_HISTORY_UPDATE.json','analysis/R62_PUBLIC_NAVIGATION_MEMORY_CHOICE/CELL_HISTORY_UPDATE.json')
    s=s.replace('PUBLIC_HISTORY_READBACK_COMPLETE','NAV_SUCCESSOR_READBACK_COMPLETE')
    write('navigation_successor_readback.py',s)
    print('R63_FORMAL_CODE_PREPARED_NOT_REGISTERED_OR_RUN')
if __name__=='__main__':main()
