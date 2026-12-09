import ast
import context as C
NEW=('navigation_arrival_choice.py','navigation_arrival_candidate.py','navigation_arrival_main.py','navigation_arrival_readback.py','navigation_arrival_reader_header.py',
    'test_navigation_arrival_choice.py','test_navigation_arrival_positive_dispatch.py','test_navigation_arrival_candidate.py','test_navigation_arrival_candidate_positive_dispatch.py',
    'prepare_navigation_arrival_checks.py','check_navigation_arrival_choices.py','promote_navigation_arrival_choice.py','build_navigation_arrival_formal.py',
    'build_navigation_arrival_entry.py','check_navigation_arrival_reader.py','decide_r59_next_action.py')
def write(name,source):
    p=C.ROOT/name;assert not p.exists(),'PRESERVE_PREPARED_SOURCE';ast.parse(source);C.atomic_bytes(p,source.encode('utf-8'))
def replace(s,a,b):
    assert a in s,a[:100];return s.replace(a,b)
def main():
    old=(C.ROOT/'navigation_progress_main.py').read_text('utf-8');s=old
    s=s.replace('navigation_progress_candidate','navigation_arrival_candidate').replace('navigation_progress_main','navigation_arrival_main').replace('navigation_progress_readback','navigation_arrival_readback')
    s=s.replace('PUBLIC_NAVIGATION_PROGRESS_REQUESTS','NAVIGATION_ARRIVAL_CHOICE')
    lo=s.index('NEW=');hi=s.index('\n\ndef sha',lo);s=s[:lo]+'NEW='+repr(NEW)+s[hi:]
    s=replace(s,"if max(numbers)!=58:raise ValueError('NUMBER_CHANGED_DO_NOT_CLAIM59')","if max(numbers)!=59:raise ValueError('NUMBER_CHANGED_DO_NOT_CLAIM60')")
    s=replace(s,"if pilot['status']!='PASS' or scope['status']!='PASS' or pilot['new_primary_PGD']!=40 or pilot['environment_queries']:","if pilot['status']!='PASS_FORWARD_BOUND_SAVED_LEGAL_CHOICES' or scope['status']!='PASS' or pilot['new_primary_PGD']!=0 or pilot['costs']['victim_F_calls']!=6 or pilot['environment_queries']:")
    s=s.replace("prototype=(C.ROOT/'navigation_progress_priority.py').read_text('utf-8')","prototype=(C.ROOT/'navigation_arrival_choice.py').read_text('utf-8')")
    s=s.replace("PROPOSAL='UNREGISTERED_NAVIGATION_PROGRESS_PRIORITY'","PROPOSAL='UNREGISTERED_NAVIGATION_ARRIVAL_CHOICE'").replace("PROPOSAL='R59_NAVIGATION_PROGRESS_PRIORITY'","PROPOSAL='R60_NAVIGATION_ARRIVAL_CHOICE'")
    s=s.replace('PROMOTE_SUBSTANTIVE_NAV_REQUEST_PRIORITY_FOR_COMPLETE594','PROMOTE_SUBSTANTIVE_NAV_ACTUAL_ARRIVAL_CHOICE_FOR_COMPLETE594')
    s=replace(s,"if state.get('valid_new_mechanisms_since_concentrated_review')!=0 or state.get('concentrated_review_due'):","if state.get('valid_new_mechanisms_since_concentrated_review')!=1 or state.get('concentrated_review_due'):")
    s=s.replace("primary_factor='NAV_IMMINENT_ARRIVAL_DENIAL_REQUEST_PRIORITY',cold_and_nonNav='EXACT_PARENT',original_request_count_and_membership=True,warm_count_allocation='ONE20_OR_TWO10',original_target_slot_unit_margin_stream_final_selector=True", "primary_factor='ACTUAL_NAV_ARRIVAL_MINIMUM_FINAL_CHOICE',cold_single_merge_and_nonNav='EXACT_PARENT',original_request_construction_and_stream=True,warm_count_allocation='ONE20_OR_TWO10',zero_extra_online_F_B=True,exact_ties='ACTUAL_R59_CHOICE'")
    s=replace(s,"('CASE_PLAN.json','TECHNICAL_RECEIPT.json','SCOPE_TEST.json','SUMMARY.json','FIXED_EFFECTS.json','PROMOTION_DECISION.json','READBACK_ADAPTER_TEST.json')","('CASE_PLAN.json','TECHNICAL_RECEIPT.json','SCOPE_TEST.json','POSITIVE_DISPATCH_TEST.json','PROMOTION_DECISION.json','READBACK_ADAPTER_TEST.json')")
    s=s.replace('COMPLETE_ORIGINAL594_THEN_NAV_PROGRESS_READBACK_REFLECTION','COMPLETE_ORIGINAL594_THEN_NAV_ARRIVAL_CHOICE_READBACK_REFLECTION')

    marker="        prototype=(C.ROOT/'navigation_arrival_choice.py').read_text('utf-8')"
    extra="        positive=C.read(DIAG/'REGISTERED_SCOPE/POSITIVE_DISPATCH_TEST.json')\n        if positive['status']!='PASS' or positive['sources']['navigation_arrival_candidate.py']!=sha(C.ROOT/'navigation_arrival_candidate.py'):raise ValueError('FORMAL_POSITIVE_DISPATCH_REQUIRED')\n"
    s=replace(s,marker,extra+marker)
    copy_marker="        shutil.copy2(DIAG/'REGISTERED_SCOPE/SCOPE_TEST.json',ROOT/'evidence/FORMAL_IDENTITY_SCOPE_TEST.json')"
    s=replace(s,copy_marker,copy_marker+"\n        shutil.copy2(DIAG/'REGISTERED_SCOPE/POSITIVE_DISPATCH_TEST.json',ROOT/'evidence/FORMAL_POSITIVE_DISPATCH_TEST.json')")
    write('navigation_arrival_main.py',s)
    parent=(C.ROOT/'navigation_progress_readback.py').read_text('utf-8');body=parent[parent.index('def main():'):]
    body=body.replace('navigation_progress_main','navigation_arrival_main').replace('R59','R60').replace('R58_PUBLIC_ACTIVE_BRAKING','R59_NAVIGATION_PROGRESS_PRIORITY').replace('R58_INCREMENTAL_ADDENDUM','R59_INCREMENTAL_ADDENDUM')
    body=replace(body,"        for row in raw['steps']:\n            G+=", "        for row in raw['steps']:\n            if row['t']>0:need(equal(row['cache_before'],raw['steps'][row['t']-1]['outbound_payloads']),'ACTUAL_NEXT_CACHE_FROM_DELIVERY')\n            G+=")
    lo=body.index("            note=row[S.FIELD]");hi=body.index("        if task['environment']!='Nav':",lo)
    block="""            need(equal(row['request_coverage'],prior['request_coverage']),'SAME_STATE_EXACT_PARENT_REQUESTS')
            _,ns,nd,_=validate_delivery(system,row,raw,inputs(raw,row));_,ps,pd,_=P.validate_delivery(system,prior,old,inputs(old,prior))
            need(equal(science(row['candidates']),science(prior['candidates'])) and equal(ns,ps),'SAME_STATE_EXACT_CONSTRUCTIONS_AND_FULL_RESPONSES')
            local['same_state_construction_input_changed']+=0;local['same_state_construction_response_changed']+=0
            changed=not equal(nd,pd);note=row[S.FIELD]
            need(changed==note['changed'],'SAME_STATE_FINAL_CHOICE_DELIVERY_BINDING')
            local['same_state_delivery_changed']+=int(changed);local['same_state_trigger']+=1
            local['same_state_arrival_choice_changes']+=int(note['changed'])
"""
    body=body[:lo]+block+body[hi:]
    marker="        counts.update(local);groups[system+'/'+task['environment']].update(local);meter.update(fee)"
    body=replace(body,marker,"        for counter,meter_key in ARRIVAL_BINDINGS.items():\n            need(local[counter]==fee.get('nav_arrival_choice_'+meter_key,0),'ACTUAL_ARRIVAL_CHOICE_FEE_'+counter)\n"+marker)
    body=body.replace("(S.PARENT,'R31_COLD_LIVE_LOGIT_SPREAD_MARGIN'","(S.PARENT,'R57_PUBLIC_PHYSICAL_RELAY_CHOICE','R31_COLD_LIVE_LOGIT_SPREAD_MARGIN'")
    body=body.replace('PUBLIC_NAVIGATION_PROGRESS_REQUESTS/TECHNICAL_RECEIPT.json','NAVIGATION_ARRIVAL_CHOICE/TECHNICAL_RECEIPT.json')
    body=replace(body,'一个主要因素：Nav原合格请求池按公开本步吸收到达的阻止请求稳定排序；成员资格和请求数不变。target/slot、单位方向、原margin、随机流、原总20/.1及最终R57选择器不变；其他环境和冷态继承。',
        '一个主要因素：Nav已实现的双合法响应按公开本步到达人数最小选择；精确平局回实际R59。完整R59请求、构造、随机流、20/.1和其他环境保留；无新线上F/B或TRAIN。即时到达不是完整G保证。')
    body=body.replace('NAV_PROGRESS_READBACK_COMPLETE','NAV_ARRIVAL_CHOICE_READBACK_COMPLETE')
    header=(C.ROOT/'navigation_arrival_reader_header.py').read_text('utf-8')
    write('navigation_arrival_readback.py',header+'\n\n'+body)
    print('NAV_ARRIVAL_FINITE_ENTRY_AND_READER_PREPARED_NO_REGISTRATION')
if __name__=='__main__':main()
