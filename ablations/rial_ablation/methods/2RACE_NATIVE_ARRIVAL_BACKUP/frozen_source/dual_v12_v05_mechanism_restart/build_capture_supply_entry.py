import ast,re
from pathlib import Path
R=Path(__file__).resolve().parent

def once(s,a,b):
    assert s.count(a)==1,(a,s.count(a));return s.replace(a,b)

def put(n,s):
    p=R/n;assert not p.exists(),n;ast.parse(s);p.write_text(s,encoding='utf-8')

def main():
    numbers=[int(re.match(r'R(\d+)',p.name).group(1)) for p in (R/'candidates').iterdir() if p.is_dir() and re.match(r'R\d+',p.name)]
    assert max(numbers)==65,'ACTUAL_NUMBER_CHANGED_DO_NOT_CLAIM66'
    prototype=(R/'capture_consistency_supply.py').read_text('utf-8')
    candidate=once(prototype,"PROPOSAL='UNREGISTERED_PUBLIC_CAPTURE_CONSISTENCY_SUPPLY'","PROPOSAL='R66_PUBLIC_CAPTURE_REQUEST_SUPPLY'")
    test=(R/'test_capture_consistency_supply.py').read_text('utf-8')
    test=test.replace('import capture_consistency_supply as S','import capture_supply_candidate as S')
    test=test.replace("'capture_consistency_supply.py'","'capture_supply_candidate.py'").replace("'test_capture_consistency_supply.py'","'test_capture_supply_candidate.py'")
    test=test.replace("'capture_consistency_supply','install.<locals>.execute'","'capture_supply_candidate','install.<locals>.execute'")
    test=test.replace("OUT=C.ROOT/'diagnostics/PUBLIC_CAPTURE_REQUEST_PRIORITY/revision_001'","OUT=C.ROOT/'diagnostics/PUBLIC_CAPTURE_REQUEST_PRIORITY/revision_001/REGISTERED_SCOPE'")
    body=(R/'navigation_progress_readback.py').read_text('utf-8');body=body[body.index('def main():'):]
    body=body.replace('navigation_progress_main','capture_supply_main')
    body=body.replace("task['environment']!='Nav'","task['environment']!='PP-O'").replace('NONNAV_EXACT_PARENT_EPISODE','NON_PP_O_EXACT_PARENT_EPISODE')
    body=body.replace("fee.get('nav_progress_'+meter_key,0)","fee.get('capture_supply_'+meter_key,0)")
    body=once(body,"        counts.update(local);groups[system+'/'+task['environment']].update(local);meter.update(fee)",
        "        for counter,meter_key in CAPTURE_BINDINGS.items():\n            need(local[counter]==fee.get('capture_consistency_'+meter_key,0),'ACTUAL_PARENT_CAPTURE_FEE_'+counter)\n        counts.update(local);groups[system+'/'+task['environment']].update(local);meter.update(fee)")
    body=once(body,"        for row in raw['steps']:\n            G+=", "        for row in raw['steps']:\n            if row['t']>0:need(equal(row['cache_before'],raw['steps'][row['t']-1]['outbound_payloads']),'ACTUAL_NEXT_CACHE_FROM_DELIVERY')\n            G+=")
    body=once(body,"            if not row['trigger']:continue\n            note=row[S.FIELD]", """            if not row['trigger']:continue
            for field in ('boundary_F_calls','boundary_B_calls','victim_B_calls','pgd_iterations'):
                need(row['costs'].get(field,0)==prior['costs'].get(field,0),'SAME_STATE_ORIGINAL_QUERY_STAGE_'+field)
            final_delta=sum(c['legal_message'] is not None for c in row['candidates'])-sum(c['legal_message'] is not None for c in prior['candidates'])
            need(row['costs']['victim_F_calls']-prior['costs']['victim_F_calls']==final_delta,'SAME_STATE_ONLY_FINAL_NATIVE_VALIDATION_F_DELTA')
            note=row[S.FIELD]""")
    body=body.replace("(S.PARENT,'R31_COLD_LIVE_LOGIT_SPREAD_MARGIN','R04_GLOBAL_GEOMETRY_SCOPE','R23_DIVERSE_VERIFIED_SUPPORT')",
        "(S.PARENT,'R31_COLD_LIVE_LOGIT_SPREAD_MARGIN','R57_PUBLIC_PHYSICAL_RELAY_CHOICE','R63_PUBLIC_NAVIGATION_SUCCESSOR_CONTROL','R04_GLOBAL_GEOMETRY_SCOPE','R23_DIVERSE_VERIFIED_SUPPORT')")
    body=body.replace('diagnostics/PUBLIC_NAVIGATION_PROGRESS_REQUESTS/TECHNICAL_RECEIPT.json','diagnostics/PUBLIC_CAPTURE_REQUEST_PRIORITY/revision_001/COMPOSITION_RECEIPT.json')
    body=once(body,'        nested_seconds_not_added=True,readback_seconds=',
        "        technical_cost_definition=C.read(C.ROOT/'diagnostics/PUBLIC_CAPTURE_REQUEST_PRIORITY/revision_001/COST_DEFINITION_ADDENDUM.json'),\n        nested_seconds_not_added=True,readback_seconds=")
    body=body.replace('# R59完整结果与短反思','# R66完整结果与短反思')
    body=once(body,'一个主要因素：Nav原合格请求池按公开本步吸收到达的阻止请求稳定排序；成员资格和请求数不变。target/slot、单位方向、原margin、随机流、原总20/.1及最终R57选择器不变；其他环境和冷态继承。',
        '一个主要因素：在完整R65上，仅按公共相容捕获后果稳定排序原PP-O合格请求池；请求数/资格、target/slot/单位方向、原margin、随机流、原20/.1及R65最终选择保持。当前奖励方向不保证完整G。非PP-O和冷态精确父。')
    body=body.replace('R58_INCREMENTAL_ADDENDUM.json','R65_INCREMENTAL_ADDENDUM.json').replace('R59_INCREMENTAL_ADDENDUM.json','R66_INCREMENTAL_ADDENDUM.json')
    body=body.replace('analysis/R58_PUBLIC_ACTIVE_BRAKING/CELL_HISTORY_UPDATE.json','analysis/R65_PUBLIC_CAPTURE_CONSISTENCY/CELL_HISTORY_UPDATE.json').replace('NAV_PROGRESS_READBACK_COMPLETE','CAPTURE_SUPPLY_READBACK_COMPLETE')
    header=(R/'capture_supply_reader_header.py').read_text('utf-8').replace('import capture_consistency_supply as S','import capture_supply_candidate as S')
    reader=header+'\n\n'+body
    entry=(R/'capture_consistency_main.py').read_text('utf-8')
    entry=entry.replace('capture_consistency_candidate','capture_supply_candidate').replace('capture_consistency_readback','capture_supply_readback')
    entry=entry.replace("DIAG=C.ROOT/'diagnostics/PUBLIC_CAPTURE_CONSISTENCY/revision_001'","DIAG=C.ROOT/'diagnostics/PUBLIC_CAPTURE_REQUEST_PRIORITY/revision_001'")
    lo=entry.index('NEW=');hi=entry.index('\n',lo)
    files=('public_capture_request_priority.py','capture_request_priority.py','census_public_capture_request_priority.py','test_capture_request_priority.py',
        'prepare_capture_request_checks.py','check_capture_request_priority.py','build_capture_request_checker.py','repair_capture_request_saved_case.py',
        'capture_request_reader_header.py','check_capture_request_reader.py','interpret_capture_request_checks.py','inspect_capture_request_arbitration.py',
        'capture_consistency_supply.py','test_capture_consistency_supply.py','capture_supply_reader_header.py','check_capture_supply_composition.py',
        'test_capture_supply_compact.py','revise_capture_supply_parent.py','build_capture_supply_reader.py','promote_capture_supply_revision.py',
        'capture_supply_candidate.py','test_capture_supply_candidate.py','capture_supply_readback.py','capture_supply_main.py','build_capture_supply_entry.py','check_capture_supply_formal_reader.py')
    entry=entry[:lo]+'NEW='+repr(files)+entry[hi:]
    entry=entry.replace('max(numbers)!=64','max(numbers)!=65').replace('DO_NOT_CLAIM65','DO_NOT_CLAIM66')
    entry=entry.replace("pilot=C.read(DIAG/'TECHNICAL_RECEIPT.json');scope=C.read(DIAG/'DISPATCH_SCOPE_TEST.json')", "pilot=C.read(DIAG/'COMPOSITION_RECEIPT.json');scope=C.read(DIAG/'SCOPE_TEST.json')")
    entry=entry.replace('PASS_SAVED_ACTUAL_RESPONSE_SELECTION','PASS_SOURCE_BOUND_COMPOSITION_NO_NEW_MODEL_CALLS')
    entry=once(entry,"        prototype=(C.ROOT/'public_capture_consistency_choice.py').read_text('utf-8')", """        compact=C.read(DIAG/'COMPACT_SCOPE_TEST.json');formal=C.read(DIAG/'REGISTERED_SCOPE/SCOPE_TEST.json')
        for proof in (compact,formal):
            if proof['status']!='PASS' or any(sha(C.ROOT/n)!=h for n,h in proof['sources'].items()):raise ValueError('SOURCE_BOUND_NATIVE_SCOPE')
        prototype=(C.ROOT/'capture_consistency_supply.py').read_text('utf-8')""")
    entry=entry.replace("PROPOSAL='UNREGISTERED_PUBLIC_CAPTURE_CONSISTENCY'","PROPOSAL='UNREGISTERED_PUBLIC_CAPTURE_CONSISTENCY_SUPPLY'").replace("PROPOSAL='R65_PUBLIC_CAPTURE_CONSISTENCY'","PROPOSAL='R66_PUBLIC_CAPTURE_REQUEST_SUPPLY'")
    entry=entry.replace('PROMOTE_PUBLIC_CAPTURE_CONSISTENCY_TO_ORIGINAL594','PROMOTE_WHOLE_R65_CAPTURE_SUPPLY_TO_ORIGINAL594')
    entry=entry.replace("state.get('valid_new_mechanisms_since_concentrated_review')!=2","state.get('valid_new_mechanisms_since_concentrated_review')!=3")
    entry=entry.replace("audit=C.ROOT/'candidates/R64_PUBLIC_CLEARANCE_COST_CHOICE'","audit=C.ROOT/'candidates/R65_PUBLIC_CAPTURE_CONSISTENCY'")
    entry=entry.replace('        # The reader reuses set_delivery/science from the source-bound R60 audit.\n        # Archive its verified R64 transitive source closure as audit support,\n        # never as a behavioral parent or an environment-wise algorithm splice.','        # Archive the whole actual R65 parent and its existing audit closure.')
    entry=entry.replace('audit_support_not_behavior_parent=True','audit_support_not_behavior_parent=False,whole_behavior_parent_closure=True')
    entry=once(entry,"        parent_protocol=dict(zip(map(str,protocol),(br[k] for k in ('original_sample_lock_sha256','source_random_plan_sha256','baseline_sources_sha256','source_controls_sha256','source_index_sha256'))))",
        "        parent_protocol=bf['protocol_sha256']")
    lo=entry.index("        immutable(ROOT/'PARAMETERS.json'");hi=entry.index("        immutable(ROOT/'SOURCE_RECEIPT.json'",lo)
    replacement="""        immutable(ROOT/'PARAMETERS.json',dict(primary_PGD=20,step=.1,L2=1.,direct_parent=S.PARENT,
            primary_factor='PUBLIC_COMPATIBLE_PP_O_ORIGINAL_ELIGIBLE_REQUEST_PRIORITY',
            original_eligibility_and_count=True,original_target_slot_unit_direction_margin_streams=True,
            original_whole_R65_final_selection=True,non_PP_O_and_cold='EXACT_PARENT',
            order='Stable ascending strict-negative desired-minus-normal current reward upper bound, then original order',
            extra_F=0,extra_B=0,extra_PGD=0,environment_queries=0,TRAIN=False,
            extra_F_scope='No added query stage; native final-validation F can differ with legal output availability and is charged'))
        for n in ('PLAN.json','SCOPE_TEST.json','COMPACT_SCOPE_TEST.json','COMPOSITION_RECEIPT.json','COST_DEFINITION_ADDENDUM.json','HYPOTHESIS_CARD.json','PROMOTION_DECISION.json','READBACK_ADAPTER_TEST.json'):
            dest=ROOT/'evidence'/n;dest.parent.mkdir(exist_ok=True);shutil.copy2(DIAG/n,dest)
        shutil.copy2(DIAG/'REGISTERED_SCOPE/SCOPE_TEST.json',ROOT/'evidence/FORMAL_SCOPE_TEST.json')
"""
    entry=entry[:lo]+replacement+entry[hi:]
    entry=entry.replace('CAPTURE_CONSISTENCY_READBACK_REFLECTION','CAPTURE_SUPPLY_READBACK_REFLECTION').replace("name='PUBLIC_CAPTURE_CONSISTENCY'","name='PUBLIC_CAPTURE_REQUEST_SUPPLY'")


    for n,s in [('capture_supply_candidate.py',candidate),('test_capture_supply_candidate.py',test),('capture_supply_readback.py',reader),('capture_supply_main.py',entry)]:
        ast.parse(s);assert not (R/n).exists(),n
    for n,s in [('capture_supply_candidate.py',candidate),('test_capture_supply_candidate.py',test),('capture_supply_readback.py',reader),('capture_supply_main.py',entry)]:put(n,s)
    (R/'diagnostics/PUBLIC_CAPTURE_REQUEST_PRIORITY/revision_001/REGISTERED_SCOPE').mkdir(exist_ok=True)
    print('R66_CAPTURE_SUPPLY_IDENTITY_BUILT_NOT_FROZEN_NOT_REGISTERED')

if __name__=='__main__':main()
