import ast,hashlib
from pathlib import Path
import context as C
from incremental_history_fee_summary import capture_baseline
OUT=C.ROOT/'diagnostics/PAID_EFFECT_COST_CONSISTENCY'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rep(s,a,b):
    assert a in s,a
    return s.replace(a,b)
def main():
    for n in ('paid_effect_main.py','paid_effect_readback.py'):assert not (C.ROOT/n).exists()
    identity=C.read(OUT/'FORMAL_IDENTITY_BINDING.json');name=identity['candidate'];latest=identity['latest_before_registration']
    assert latest==99 and name=='R100_PAID_EFFECT_COST_CONSISTENCY'
    test=C.read(OUT/'READBACK_TEST.json');assert test['status']=='PASS'
    for n,h in test['sources'].items():assert sha(C.ROOT/n)==h
    paid=C.read(OUT/'TECHNICAL_RECEIPT.json');fees=paid['costs'];assert (fees['victim_F_calls'],fees['victim_B_calls'],fees['pgd_iterations'],fees['victim_checkpoint_loads'])==(419,415,40,2)
    C.atomic(OUT/'OWN_TECHNICAL_COSTS.json',dict(status='CLOSED_TWO_PRODUCTION_CHECKS',costs=fees,
        sources=[dict(path=str(OUT/'TECHNICAL_RECEIPT.json'),sha256=sha(OUT/'TECHNICAL_RECEIPT.json'))],
        pure_checks={n:C.read(OUT/n) for n in ('PURE_TEST.json','SAVED_CHECK.json','PROGRAM_TEST.json','READBACK_TEST.json')},
        failed_pure_entries='PURE_TEST_FAILURE_000.md and TECHNICAL_BUILDER_FAILURE_000.md retained; internal failed CPU seconds NOT_RECORDED, native queries zero.',
        saved_audit_model_queries=0,environment_calls=0,physical_starts=0,TRAIN='NOT_RUN',nested_seconds_not_added=True,utc=C.utc()))
    s=(C.ROOT/'arrival_value_main.py').read_text('utf-8').replace('arrival_value','paid_effect')
    s=rep(s,'REALIZED_ARRIVAL_VALUE_CHOICE','PAID_EFFECT_COST_CONSISTENCY')
    s=rep(s,"PREDECESSOR='R98_PUBLIC_AGE_BOUNDED_PROGRAM'","PREDECESSOR='R99_REALIZED_ARRIVAL_VALUE_CHOICE'")
    a=s.index('NEW=(');b=s.index('\ndef sha',a)
    s=s[:a]+'''NEW=('paid_effect_candidate.py','paid_effect_program.py','paid_effect_choice.py',
    'paid_effect_readback_core.py','paid_effect_readback.py','paid_effect_main.py','test_paid_effect_choice.py','test_paid_effect_program.py','test_paid_effect_readback.py',
    'check_paid_effect_program.py','check_saved_paid_effect_choice.py','build_paid_effect_technical.py','prepare_paid_effect_formal.py','build_paid_effect_main.py',
    'active_research_goal.py','current_goal_evaluation.py','test_active_research_goal.py','test_current_goal_adapter.py')
''' +s[b:]
    s=rep(s,'max(numbers)!=98','max(numbers)!=99').replace('DO_NOT_CLAIM99','DO_NOT_CLAIM100')
    s=rep(s,"paid['costs']['victim_F_calls']!=62 or paid['costs']['victim_B_calls']!=115","paid['costs']['victim_F_calls']!=419 or paid['costs']['victim_B_calls']!=415")
    s=rep(s,'PROMOTE_REALIZED_ARRIVAL_VALUE_ORIGINAL594','PROMOTE_PAID_EFFECT_COST_ORIGINAL594')
    s=s.replace('R98_CLOSED_BASELINE.json','R99_CLOSED_BASELINE.json')
    a=s.index("engineering_reference='");b=s.index("',\n            chronological_predecessor",a)
    s=s[:a]+"engineering_reference='Frozen R98 is whole direct parent. Both actual constructions, queries and program supply are unchanged at the same public input/history. Only final RIAL traffic choice can switch when both actual complete public effects match already evaluated programs and the same-age affine cost difference is strictly positive. Incomplete support/ties retain parent. The hook precedes the once-only actual public-age advance. No new model query operator, but whole-policy costs may differ."+s[b:]
    s=s.replace('COMPLETE_R99_ORIGINAL594','COMPLETE_R100_ORIGINAL594').replace('AUDIT_R99_COMPLETE_RESULTS','AUDIT_R100_COMPLETE_RESULTS')
    a=s.index("            note='R99_PAID_EFFECT_COST_CONSISTENCY已冻结");b=s.index("\n            C.atomic_bytes(C.ROOT/n",a)
    s=s[:a]+"            note='R100_PAID_EFFECT_COST_CONSISTENCY已冻结，真实直接父R98完整13/10，固定R84、重点R83；R99完整有效13/10是时间前序而非直接父。goal_revision=USER_GOAL_OBS12_RIAL11_20261026，同一有效原594且OBS>=12/RIAL>=11才自主成功。只在两实际效果均有同根已付费程序支持且严格代价占优时改选，构造保持；原594含180、无剪枝。唯一首次启动：START_D.ps1 -Action run -Script paid_effect_main.py -ScriptArguments main。已有execution禁止重复main，无resume参数。全部已完成版本不重跑；STATE优先，无TMC/217；未达标继续研究。\\n'"+s[b:]
    ast.parse(s);C.atomic_bytes(C.ROOT/'paid_effect_main.py',s.encode('utf-8'))
    s=(C.ROOT/'arrival_value_readback.py').read_text('utf-8').replace('arrival_value','paid_effect')
    s=rep(s,"for reference in (S.PARENT,'R84_FIRST_RESPONSE_DOMINANCE_PROGRAM'","for reference in (S.PARENT,'R99_REALIZED_ARRIVAL_VALUE_CHOICE','R84_FIRST_RESPONSE_DOMINANCE_PROGRAM'")
    s=rep(s,"prior_unpromoted={n:C.read(C.ROOT/'diagnostics'/n/'DECISION.json') for n in ('RELAXED_ARRIVAL_REWARD_PROGRAM','FIRST_POINT_MESSAGE_NEIGHBORHOOD')}",
        "preceding_saved_analysis_scope='analysis/R99_WAITING_SAVED_EVIDENCE: saved-only studies and failures remain separate; not model/environment costs of this MAIN'")
    s=s.replace('R99完整结果与反思','R100完整结果与反思').replace("print('R99_COMPLETE'","print('R100_COMPLETE'")
    a=s.index('直接父R98，固定参照R84。单一因素');b=s.index('公共模型不是实际未来',a)
    s=s[:a]+'直接父R98，固定参照R84，R99是时间前序参照。单一因素为最终实际响应与同根已付费程序代价保持一致：两响应都精确匹配完整公共效果且其他减原选择的同年龄成本下界严格为正才改选，否则原选择。原R98两条构造、程序供给、所有查询算子与20/.1保持；因果公共年龄历史按最后实际动作推进一次。新算术零模型调用，但后续轨迹改变原有调用数，实际费用分账。'+s[b:]
    ast.parse(s);C.atomic_bytes(C.ROOT/'paid_effect_readback.py',s.encode('utf-8'))
    fee=C.ROOT/'diagnostics/INCREMENTAL_HISTORY_FEE_SUMMARY/R99_CLOSED_BASELINE.json';assert not fee.exists();capture_baseline(C,fee,'R99_REALIZED_ARRIVAL_VALUE_CHOICE')
    C.atomic(OUT/'BUILD_RECEIPT.json',dict(status='FINITE_RUNNER_AND_READBACK_READY',candidate=name,
        files={n:sha(C.ROOT/n) for n in ('paid_effect_main.py','paid_effect_readback.py')},fee_baseline=str(fee),model_calls=0,environment_calls=0,utc=C.utc()))
    print('PAID_EFFECT_FINITE_RUNNER_READY_NOT_FROZEN',name,flush=True)
if __name__=='__main__':main()
