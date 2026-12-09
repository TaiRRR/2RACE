import ast,re
from pathlib import Path
R=Path(__file__).resolve().parent
def once(s,a,b):
    assert s.count(a)==1,(a,s.count(a));return s.replace(a,b)
def put(n,s):
    p=R/n;assert not p.exists(),n;ast.parse(s);p.write_text(s,encoding='utf-8')
def main():
    numbers=[int(re.match(r'R(\d+)',p.name).group(1)) for p in (R/'candidates').iterdir() if p.is_dir() and re.match(r'R\d+',p.name)]
    assert max(numbers)==58,'ACTUAL_NUMBER_CHANGED_DO_NOT_CLAIM59'
    s=(R/'navigation_progress_priority.py').read_text('utf-8').replace("PROPOSAL='UNREGISTERED_NAVIGATION_PROGRESS_PRIORITY'","PROPOSAL='R59_NAVIGATION_PROGRESS_PRIORITY'")
    put('navigation_progress_candidate.py',s)
    t=(R/'test_navigation_progress_priority.py').read_text('utf-8').replace('navigation_progress_priority','navigation_progress_candidate').replace('diagnostics/PUBLIC_NAVIGATION_PROGRESS_REQUESTS','diagnostics/PUBLIC_NAVIGATION_PROGRESS_REQUESTS/REGISTERED_SCOPE')
    put('test_navigation_progress_candidate.py',t)
    old=(R/'active_warm_request_pool_readback.py').read_text('utf-8');body=old[old.index('def main():'):]
    body=body.replace('active_warm_request_pool_main','navigation_progress_main')
    body=body.replace("if task['environment'] not in ('TJ-S','TJ-L'):","if task['environment']!='Nav':").replace('NONTRAFFIC_EXACT_PARENT_EPISODE','NONNAV_EXACT_PARENT_EPISODE')
    body=body.replace("fee.get('active_warm_'+meter_key,0)","fee.get('nav_progress_'+meter_key,0)")
    body=body.replace("for reference in (S.PARENT,'R04_GLOBAL_GEOMETRY_SCOPE'", "for reference in (S.PARENT,'R31_COLD_LIVE_LOGIT_SPREAD_MARGIN','R04_GLOBAL_GEOMETRY_SCOPE'")
    body=body.replace('diagnostics/ACTIVE_WARM_REQUEST_POOL','diagnostics/PUBLIC_NAVIGATION_PROGRESS_REQUESTS')
    body=body.replace('# R55完整结果与短反思','# R59完整结果与短反思')
    body=body.replace('一个主要因素：交通暖态原合格请求池优先公开活跃成员；池空回原版，冷态与非交通不变。保留原排序/目标/槽/单位方向/margin；一条20、两条10+10，总20/.1及最终原生选择不变。',
        '一个主要因素：Nav原合格请求池按公开本步吸收到达的阻止请求稳定排序；成员资格和请求数不变。target/slot、单位方向、原margin、随机流、原总20/.1及最终R57选择器不变；其他环境和冷态继承。')
    body=body.replace('R54_INCREMENTAL_ADDENDUM.json','R58_INCREMENTAL_ADDENDUM.json').replace('R55_INCREMENTAL_ADDENDUM.json','R59_INCREMENTAL_ADDENDUM.json').replace('analysis/R54_OBSERVED_NOOP_REQUEST_HISTORY/CELL_HISTORY_UPDATE.json','analysis/R58_PUBLIC_ACTIVE_BRAKING/CELL_HISTORY_UPDATE.json').replace('ACTIVE_WARM_READBACK_COMPLETE','NAV_PROGRESS_READBACK_COMPLETE')
    put('navigation_progress_readback.py',(R/'navigation_progress_reader_header.py').read_text('utf-8')+'\n\n'+body)
    a=(R/'check_active_warm_reader.py').read_text('utf-8').replace('active_warm_request_pool_readback','navigation_progress_readback').replace('active_warm_request_pool','navigation_progress_candidate').replace('prepare_active_warm_requests','prepare_navigation_progress_checks').replace('check_active_warm_reader','check_navigation_progress_reader').replace("'active_warm_'+b","'nav_progress_'+b")
    a=a.replace("('active','request','time','count')","('progress','request','time','count')").replace("if fault=='active':bad[S.FIELD]['active_mask'][0]=not bad[S.FIELD]['active_mask'][0]","if fault=='progress':bad[S.FIELD]['progress']['priority_requests']+=1").replace('ACTIVE_WARM_SAVED_READER_PASS','NAV_PROGRESS_SAVED_READER_PASS')
    put('check_navigation_progress_reader.py',a)
    e=(R/'active_warm_request_pool_main.py').read_text('utf-8').replace('active_warm_request_pool_readback','navigation_progress_readback').replace('active_warm_request_pool','navigation_progress_candidate').replace('ACTIVE_WARM_REQUEST_POOL','PUBLIC_NAVIGATION_PROGRESS_REQUESTS')
    lo=e.index('NEW=');hi=e.index('\n',lo)
    files=('navigation_progress_priority.py','navigation_progress_candidate.py','public_navigation_progress_requests.py','public_navigation_arrival.py','navigation_progress_main.py','navigation_progress_readback.py','navigation_progress_reader_header.py','test_navigation_progress_priority.py','test_navigation_progress_candidate.py','prepare_navigation_progress_checks.py','check_navigation_progress_requests.py','active_warm_production_observer.py','check_navigation_progress_reader.py','build_navigation_progress_entry.py','interpret_navigation_progress_checks.py','decide_navigation_progress_main.py')
    e=e[:lo]+'NEW='+repr(files)+e[hi:]
    e=e.replace('max(numbers)!=54','max(numbers)!=58').replace('DO_NOT_CLAIM55','DO_NOT_CLAIM59')
    e=once(e,"        if scope['sources']['navigation_progress_candidate.py']!=sha(C.ROOT/'navigation_progress_candidate.py'):raise ValueError('SOURCE_BOUND_SCOPE')", """        formal=C.read(DIAG/'REGISTERED_SCOPE/SCOPE_TEST.json')
        if formal['status']!='PASS' or formal['sources']['navigation_progress_candidate.py']!=sha(C.ROOT/'navigation_progress_candidate.py'):raise ValueError('FORMAL_SOURCE_BOUND_SCOPE')
        prototype=(C.ROOT/'navigation_progress_priority.py').read_text('utf-8')
        expected=prototype.replace("PROPOSAL='UNREGISTERED_NAVIGATION_PROGRESS_PRIORITY'","PROPOSAL='R59_NAVIGATION_PROGRESS_PRIORITY'")
        if (C.ROOT/'navigation_progress_candidate.py').read_text('utf-8')!=expected:raise ValueError('ONLY_FORMAL_IDENTITY_CHANGE')
        decision=C.read(DIAG/'PROMOTION_DECISION.json')
        if decision['status']!='PROMOTE_SUBSTANTIVE_NAV_REQUEST_PRIORITY_FOR_COMPLETE594':raise ValueError('ROOT_PROMOTION_REQUIRED')""")
    e=once(e,"            if sha(p)!=br[k]:raise ValueError('PARENT_PROTOCOL_CHANGE')","            if sha(p)!=bf['protocol_sha256'][str(p)]:raise ValueError('PARENT_PROTOCOL_CHANGE')")
    e=e.replace("primary_factor='PUBLIC_ACTIVE_TRAFFIC_WARM_REQUEST_DOMAIN',empty_active_pool='EXACT_PARENT',cold_and_nontraffic='EXACT_PARENT',warm_count_allocation='ONE20_OR_TWO10',original_order_target_slot_unit_margin_final_selector=True", "primary_factor='NAV_IMMINENT_ARRIVAL_DENIAL_REQUEST_PRIORITY',cold_and_nonNav='EXACT_PARENT',original_request_count_and_membership=True,warm_count_allocation='ONE20_OR_TWO10',original_target_slot_unit_margin_stream_final_selector=True")
    e=e.replace("'SUMMARY.json','READBACK_ADAPTER_TEST.json'","'SUMMARY.json','FIXED_EFFECTS.json','PROMOTION_DECISION.json','READBACK_ADAPTER_TEST.json'")
    e=once(e,"        immutable(ROOT/'SOURCE_RECEIPT.json'", "        shutil.copy2(DIAG/'REGISTERED_SCOPE/SCOPE_TEST.json',ROOT/'evidence/FORMAL_IDENTITY_SCOPE_TEST.json')\n        immutable(ROOT/'SOURCE_RECEIPT.json'")
    e=e.replace('ACTIVE_WARM_READBACK_REFLECTION','NAV_PROGRESS_READBACK_REFLECTION')
    put('navigation_progress_main.py',e)
    print('R59_SUBSTANTIVE_NAV_IDENTITY_AND_FINITE_ENTRY_CREATED_NOT_FROZEN')
if __name__=='__main__':main()
