from pathlib import Path
import ast,hashlib
R=Path(__file__).resolve().parent
def once(s,a,b):
    assert s.count(a)==1,(a,s.count(a));return s.replace(a,b)
def put(n,s):
    p=R/n;assert not p.exists(),n;ast.parse(s);p.write_text(s,encoding='utf-8')
def main():
    original=(R/'public_physical_relay.py').read_text('utf-8')
    formal=once(original,"PROPOSAL='UNREGISTERED_PUBLIC_PHYSICAL_RELAY'","PROPOSAL='R57_PUBLIC_PHYSICAL_RELAY_CHOICE'")
    put('public_physical_relay_candidate.py',formal)
    test=(R/'test_public_physical_relay.py').read_text('utf-8').replace('import public_physical_relay as S','import public_physical_relay_candidate as S')
    test=test.replace("'public_physical_relay'","'public_physical_relay_candidate'").replace("'public_physical_relay.py'","'public_physical_relay_candidate.py'")
    test=test.replace("'test_public_physical_relay.py'","'test_public_physical_relay_candidate.py'").replace("'diagnostics/PUBLIC_PHYSICAL_RELAY'","'diagnostics/PUBLIC_PHYSICAL_RELAY/REGISTERED_SCOPE'")
    put('test_public_physical_relay_candidate.py',test)
    body=(R/'competitor_slot_readback.py').read_text('utf-8');body=body[body.index('def main():'):]
    body=body.replace('competitor_slot_main','physical_relay_main').replace('diagnostics/COMPETITOR_SLOT_NEXT','diagnostics/PUBLIC_PHYSICAL_RELAY')
    body=once(body,"            need(equal(note['original_requests'],prior['request_coverage']['requests'])\n                 and equal(row['request_coverage']['all_target_rows'],prior['request_coverage']['all_target_rows']),'SAME_STATE_ORIGINAL_SUPPLY')",
        "            need(equal(row['request_coverage'],prior['request_coverage']),'SAME_STATE_EXACT_ORIGINAL_SUPPLY')\n            need(row['costs']['victim_F_calls']-note['extra_F']==prior['costs']['victim_F_calls'] and row['costs']['victim_B_calls']==prior['costs']['victim_B_calls'],'SAME_STATE_ONLY_DECLARED_EXTRA_F')")
    body=once(body,"                if recipe:need(not changed and not response,'UNCHANGED_RECIPE_EXACT_PARENT_CONSTRUCTION')\n                if not note['changed']:need(recipe,'UNCHANGED_SUPPLY_EXACT_RECIPE')",
        "                need(recipe and not changed and not response,'EVERY_SAME_STATE_R31_CONSTRUCTION_EXACT')")
    body=body.replace("same_state_request_pair_changes","same_state_selection_changes").replace("fee.get('competitor_slot_'+meter_key,0)","fee.get('public_physical_relay_'+meter_key,0)").replace('ACTUAL_SLOT_FEE_','ACTUAL_RELAY_FEE_')
    body=body.replace("        fee=result['costs'];", "        if task['environment'] not in ('TJ-S','TJ-L'):\n            need(G==parent[key(result)]['team_return'] and not local['different_state_NOT_COMPARABLE'] and not local['same_state_delivery_changed'],'NONTRAFFIC_EXACT_R31')\n        fee=result['costs'];")
    body=body.replace('# R56完整结果与短反思','# R57完整结果与短反思').replace('一个主要因素：固定原请求接收者/目标/排序/数量，以已付费全竞争类梯度比较原式单位方向的局部margin来选消息槽。原margin/20/.1/冷链/实际选择保持；局部预测不是可达性或完整G保证。',
        '一个主要因素：完整R31构造保持，只在交通的两个合法实际响应间选择；先比较当前公开运动学碰撞数，平局且payload不同再比较固定公开物理视图重组消息后的原生预测动作碰撞数，精确平局回原版。额外前向均计费，虚拟输入不交付；该静态代理不是未来真值或完整G保证。')
    body=body.replace('R56_INCREMENTAL_ADDENDUM.json','R57_INCREMENTAL_ADDENDUM.json').replace('R55_INCREMENTAL_ADDENDUM.json','R56_INCREMENTAL_ADDENDUM.json').replace('analysis/R55_ACTIVE_WARM_REQUEST_POOL/CELL_HISTORY_UPDATE.json','analysis/R56_COMPETITOR_AWARE_SLOT/CELL_HISTORY_UPDATE.json').replace('COMPETITOR_SLOT_READBACK_COMPLETE','PHYSICAL_RELAY_READBACK_COMPLETE')
    put('physical_relay_readback.py',(R/'physical_relay_reader_header.py').read_text('utf-8')+'\n\n'+body)
    e=(R/'competitor_slot_main.py').read_text('utf-8').replace('import competitor_aware_slot_candidate as S','import public_physical_relay_candidate as S').replace('competitor_slot_readback','physical_relay_readback').replace('diagnostics/COMPETITOR_SLOT_NEXT','diagnostics/PUBLIC_PHYSICAL_RELAY')
    e=e.replace("'competitor_aware_slot_candidate'","'public_physical_relay_candidate'").replace("'competitor_aware_slot_candidate.py'","'public_physical_relay_candidate.py'")
    lo=e.index('NEW=');hi=e.index('\n',lo)
    files=('public_physical_relay.py','public_physical_relay_candidate.py','public_traffic_conflict.py','honest_relay.py','honest_relay_diagnostic.py','sources/N09_PUBLIC_RELAY_VALUE/public_relay_value.py','physical_relay_main.py','physical_relay_readback.py','physical_relay_reader_header.py','check_physical_relay_reader.py','test_public_physical_relay.py','test_public_physical_relay_candidate.py','prepare_public_physical_relay.py','check_public_physical_relay.py','build_physical_relay_entry.py')
    e=e[:lo]+'NEW='+repr(files)+e[hi:]
    e=e.replace('max(numbers)!=55','max(numbers)!=56').replace('DO_NOT_CLAIM56','DO_NOT_CLAIM57')
    lo=e.index("        pilot=C.read");hi=e.index("        base=C.ROOT",lo)
    new="""        pilot=C.read(DIAG/'TECHNICAL_RECEIPT.json');scope=C.read(DIAG/'REGISTERED_SCOPE/SCOPE_TEST.json')
        if pilot['status']!='PASS_FORWARD_ONLY' or pilot['PGD'] or pilot['environment_queries'] or scope['status']!='PASS':raise ValueError('SOURCE_BOUND_FINITE_CHECKS')
        for rec in (pilot,scope):
            for n,d in rec['sources'].items():
                if sha(C.ROOT/n)!=d:raise ValueError('SOURCE_BOUND_TECHNICAL:'+n)
        old=(C.ROOT/'public_physical_relay.py').read_text('utf-8');new=(C.ROOT/'public_physical_relay_candidate.py').read_text('utf-8')
        if old.replace("PROPOSAL='UNREGISTERED_PUBLIC_PHYSICAL_RELAY'","PROPOSAL='R57_PUBLIC_PHYSICAL_RELAY_CHOICE'")!=new:raise ValueError('ONLY_FORMAL_IDENTITY_CHANGE')
        check=C.read(DIAG/'READBACK_ADAPTER_TEST.json')
        if check['status']!='PASS' or check['reader_sha256']!=sha(C.ROOT/'physical_relay_readback.py'):raise ValueError('SOURCE_BOUND_READER')
        if state.get('valid_new_mechanisms_since_concentrated_review')!=2 or state.get('concentrated_review_due'):raise ValueError('REVIEW_COUNTER_BINDING')
        decision=C.read(DIAG/'PROMOTION_DECISION.json')
        if not decision['freeze_for_full594'] or decision['parent']!=S.PARENT:raise ValueError('ACTUAL_RESEARCH_DECISION_REQUIRED')
"""
    e=e[:lo]+new+e[hi:]
    lo=e.index("        immutable(ROOT/'PARAMETERS.json'");hi=e.index('\n',lo)
    e=e[:lo]+"        immutable(ROOT/'PARAMETERS.json',dict(primary_PGD=20,step=.1,L2=1.,direct_parent=S.PARENT,primary_factor='ONLY_REALIZED_CANDIDATE_CHOICE',construction='EXACT_R31',scoring='LEX_CURRENT_COLLISIONS_THEN_FIXED_PHYSICAL_RELAY_COLLISIONS',ties='EXACT_R31',extra_F_bound='2*members per eligible distinct payload pair',extra_B=0,TRAIN=False,virtual_inputs_delivered=False))"+e[hi:]
    e=e.replace("'METHOD_MAPPING.md'","'PROMOTION_DECISION.json'")
    line="        shutil.copy2(C.ROOT/'diagnostics/COMPETITOR_AWARE_SLOT/PURE_CHECK_RECEIPT.json',ROOT/'evidence/REUSED_PURE_CHECK_RECEIPT.json')"
    e=once(e,line,"        shutil.copy2(DIAG/'REGISTERED_SCOPE/SCOPE_TEST.json',ROOT/'evidence/FORMAL_IDENTITY_SCOPE_TEST.json')")
    e=e.replace('COMPETITOR_SLOT_READBACK_REFLECTION','PHYSICAL_RELAY_READBACK_REFLECTION').replace("name='COMPETITOR_AWARE_SLOT'","name='PUBLIC_PHYSICAL_RELAY'")
    put('physical_relay_main.py',e)
    print('R57_FORMAL_IDENTITY_ONLY_COPY_FINITE_ENTRY_READER_CREATED')
if __name__=='__main__':main()
