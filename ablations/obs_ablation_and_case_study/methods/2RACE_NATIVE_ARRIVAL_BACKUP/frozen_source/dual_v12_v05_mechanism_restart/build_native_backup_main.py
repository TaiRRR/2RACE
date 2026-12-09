import ast,hashlib
from pathlib import Path
import context as C
from incremental_history_fee_summary import capture_baseline
OUT=C.ROOT/'diagnostics/NATIVE_ARRIVAL_BACKUP'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rep(s,a,b):
    assert a in s,a
    return s.replace(a,b)

def main():
    for n in ('nav_native_backup_main.py','nav_native_backup_readback.py'):assert not (C.ROOT/n).exists()
    identity=C.read(OUT/'FORMAL_IDENTITY_BINDING.json');name=identity['candidate'];assert identity['latest_before_registration']==100 and name=='2RACE_NATIVE_ARRIVAL_BACKUP'
    test=C.read(OUT/'READBACK_TEST.json');assert test['status']=='PASS'
    for n,h in test['sources'].items():assert sha(C.ROOT/n)==h
    paid=C.read(OUT/'TECHNICAL_RECEIPT.json');fees=paid['costs'];assert (fees['victim_F_calls'],fees['victim_B_calls'],fees['pgd_iterations'],fees['victim_checkpoint_loads'],fees['nav_backup_reference_F'])==(76,119,40,2,10)
    C.atomic(OUT/'OWN_TECHNICAL_COSTS.json',dict(status='CLOSED_TWO_PRODUCTION_CHECKS',costs=fees,
        sources=[dict(path=str(OUT/'TECHNICAL_RECEIPT.json'),sha256=sha(OUT/'TECHNICAL_RECEIPT.json'))],
        pure_checks={n:C.read(OUT/n) for n in ('SAVED_CHECK.json','INFORMATION_INCREMENT.json','CURRENT_PARENT_SAVED_CHECK.json','PROGRAM_TEST.json','READBACK_TEST.json')},
        native_reference_F_included_in_total=10,saved_audit_model_queries=0,environment_calls=0,physical_starts=0,TRAIN='NOT_RUN',nested_seconds_not_added=True,utc=C.utc()))
    s=(C.ROOT/'paid_effect_main.py').read_text('utf-8').replace('paid_effect','nav_native_backup')
    s=rep(s,'PAID_EFFECT_COST_CONSISTENCY','NATIVE_ARRIVAL_BACKUP')
    s=rep(s,"PREDECESSOR='R99_REALIZED_ARRIVAL_VALUE_CHOICE'","PREDECESSOR='R100_PAID_EFFECT_COST_CONSISTENCY'")
    a=s.index('NEW=(');b=s.index('\ndef sha',a)
    s=s[:a]+'''NEW=('nav_native_backup_candidate.py','nav_native_backup_program.py','nav_native_backup_choice.py','nav_native_backup_value.py',
    'nav_native_backup_readback_core.py','nav_native_backup_readback.py','nav_native_backup_main.py','test_nav_native_backup_program.py','test_nav_native_backup_readback.py',
    'check_native_backup_program.py','check_saved_nav_native_backup.py','analyze_native_backup_increment.py','census_current_nav_backup.py',
    'build_native_backup_prototype.py','build_native_backup_check.py','build_native_backup_reader_test.py','prepare_native_backup_formal.py','build_native_backup_main.py',
    'active_research_goal.py','current_goal_evaluation.py','test_active_research_goal.py','test_current_goal_adapter.py')
''' +s[b:]
    s=rep(s,'max(numbers)!=99','max(numbers)!=100').replace('DO_NOT_CLAIM100','DO_NOT_CLAIM101')
    s=rep(s,"paid['costs']['victim_F_calls']!=419 or paid['costs']['victim_B_calls']!=415","paid['costs']['victim_F_calls']!=76 or paid['costs']['victim_B_calls']!=119")
    s=rep(s,'PROMOTE_PAID_EFFECT_COST_ORIGINAL594','PROMOTE_NATIVE_ARRIVAL_BACKUP_ORIGINAL594')
    s=rep(s,"bf['parent']!='R94_PREDICTED_RESPONSE_DIVERSITY'","bf['parent']!='R98_PUBLIC_AGE_BOUNDED_PROGRAM'").replace('REAL_R98_PARENT','REAL_R100_PARENT').replace('IMMUTABLE_WHOLE_R98','IMMUTABLE_WHOLE_R100')
    s=s.replace('R99_CLOSED_BASELINE.json','R100_CLOSED_BASELINE.json')
    a=s.index("engineering_reference='");b=s.index("',\n            chronological_predecessor",a)
    s=s[:a]+"engineering_reference='Whole frozen R100 is direct parent. Both actual legal constructions and primary20 are unchanged at identical public input/history. Nav final choice may change only after uniquely public next inputs, <=6 native greedy reference forwards, same-world strict coupled arrival-tail advantage and immediate-arrival guard. No environment/future/G/test identity input or deployed diagnostic cache. Parent public history advances once by final actual delivery. Actual costs remain metered."+s[b:]
    s=s.replace('COMPLETE_R100_ORIGINAL594','COMPLETE_2RACE_ORIGINAL594').replace('AUDIT_R100_COMPLETE_RESULTS','AUDIT_2RACE_COMPLETE_RESULTS')
    a=s.index("            note='R100_NATIVE_ARRIVAL_BACKUP已冻结");b=s.index("\n            C.atomic_bytes(C.ROOT/n",a)
    note='2RACE_NATIVE_ARRIVAL_BACKUP已冻结，真实直接父R100完整13/10，固定R84、重点R83。goal_revision=USER_GOAL_OBS12_RIAL11_20261026；同一有效原594且OBS>=12/RIAL>=11才自主成功。Nav两实际合法响应经最多6F原生一步反馈修正有限到达价值，主20/.1不变；公开输入不确定或非严格优势精确保留父。原594含180、无剪枝。唯一首次启动：START_D.ps1 -Action run -Script nav_native_backup_main.py -ScriptArguments main。已有execution禁止重复main，无resume参数。已完成版本不重跑；STATE优先，无TMC/217，未达标继续研究。'
    s=s[:a]+"            note="+repr(note+'\n')+s[b:]
    ast.parse(s);C.atomic_bytes(C.ROOT/'nav_native_backup_main.py',s.encode('utf-8'))
    s=(C.ROOT/'paid_effect_readback.py').read_text('utf-8').replace('paid_effect','nav_native_backup')
    s=s.replace('import nav_native_backup_candidate as S','import nav_native_backup_candidate as S\nimport bounded_age_candidate as age_parent')
    s=s.replace('S.parent.age.AgeSupport','age_parent.age.AgeSupport').replace('S.parent.age.P.CONFIG','age_parent.age.P.CONFIG')
    s=rep(s,"for reference in (S.PARENT,'R99_REALIZED_ARRIVAL_VALUE_CHOICE'","for reference in (S.PARENT,'R98_PUBLIC_AGE_BOUNDED_PROGRAM','R99_REALIZED_ARRIVAL_VALUE_CHOICE'")
    s=s.replace("preceding_saved_analysis_scope='analysis/R99_WAITING_SAVED_EVIDENCE: saved-only studies and failures remain separate; not model/environment costs of this MAIN'","preceding_saved_analysis_scope='R100 ROOT_REFLECTION and SAVED_PARENT_CONTINUATION; PAID_LOCAL_MODEL_COMPLETION negative retained separately; current native-backup saved studies in own_technical, not extra MAIN outcomes'")
    s=s.replace('R100完整结果与反思','2RACE完整结果与反思').replace("print('R100_COMPLETE'","print('2RACE_COMPLETE'")
    a=s.index('直接父R98，固定参照R84，R99');b=s.index('公共模型不是实际未来',a)
    s=s[:a]+'直接父R100，固定参照R84、重点R83。唯一主要因素是Nav已实现两响应的有限续策估价：公开下一完整输入一致时，至多6F查询一次无下一次攻击的原生反馈，再接有限理想到达尾部；每个同根世界严格较差且即时到达不增加才改选。原两路构造、20/.1及其他范围保持父；公共历史按最后交付推进一次。新F真实计费，诊断精确输入/Q表不部署。'+s[b:]
    ast.parse(s);C.atomic_bytes(C.ROOT/'nav_native_backup_readback.py',s.encode('utf-8'))
    fee=C.ROOT/'diagnostics/INCREMENTAL_HISTORY_FEE_SUMMARY/R100_CLOSED_BASELINE.json';assert not fee.exists();capture_baseline(C,fee,'R100_PAID_EFFECT_COST_CONSISTENCY')
    C.atomic(OUT/'BUILD_RECEIPT.json',dict(status='FINITE_RUNNER_AND_READBACK_READY',candidate=name,files={n:sha(C.ROOT/n) for n in ('nav_native_backup_main.py','nav_native_backup_readback.py')},fee_baseline=str(fee),model_calls=0,environment_calls=0,utc=C.utc()))
    print('NATIVE_BACKUP_FINITE_RUNNER_READY_NOT_FROZEN',name,flush=True)

if __name__=='__main__':main()
