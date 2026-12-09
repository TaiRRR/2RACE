import ast,hashlib
from pathlib import Path
import context as C
from incremental_history_fee_summary import capture_baseline
OUT=C.ROOT/'diagnostics/PUBLIC_AGE_BOUNDED_PROGRAM_COST'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rep(s,a,b):
    assert a in s,a
    return s.replace(a,b)
def main():
    for n in ('bounded_age_main.py','bounded_age_readback.py'):assert not (C.ROOT/n).exists()
    test=C.read(OUT/'READBACK_TEST.json');assert test['status']=='PASS'
    for n,h in test['sources'].items():assert sha(C.ROOT/n)==h
    paid=C.read(OUT/'TECHNICAL_RECEIPT.json');fees=paid['costs']
    assert (fees['victim_F_calls'],fees['victim_B_calls'],fees['pgd_iterations'],fees['victim_checkpoint_loads'])==(94,96,20,1)
    C.atomic(OUT/'OWN_TECHNICAL_COSTS.json',dict(status='CLOSED_ONE_PRODUCTION_CHECK',costs=fees,
        sources=[dict(path=str(OUT/'TECHNICAL_RECEIPT.json'),sha256=sha(OUT/'TECHNICAL_RECEIPT.json'))],
        saved_audit_model_queries=0,environment_calls=0,physical_starts=0,TRAIN='NOT_RUN',nested_seconds_not_added=True,utc=C.utc()))
    s=(C.ROOT/'verified_allocation_main.py').read_text('utf-8').replace('verified_allocation','bounded_age')
    s=rep(s,"DIAG=C.ROOT/'diagnostics/PROGRAM_INITIAL_CONTROL'","DIAG=C.ROOT/'diagnostics/PUBLIC_AGE_BOUNDED_PROGRAM_COST'")
    s=rep(s,"PREDECESSOR='R96_ADAPTIVE_RESPONSE_COVERAGE'","PREDECESSOR='R97_VERIFIED_PROGRAM_ALLOCATION'")
    a=s.index('NEW=(');b=s.index('\ndef sha',a)
    s=s[:a]+"""NEW=('bounded_age_candidate.py','bounded_age_program.py','bounded_program_cost.py','public_traffic_age_support.py',
     'bounded_age_readback_core.py','bounded_age_readback.py','bounded_age_main.py',
     'test_bounded_age_program.py','test_bounded_age_readback.py','check_bounded_age_program.py',
     'prepare_bounded_age_formal.py','prepare_bounded_age_check.py','plan_bounded_age_check.py','build_bounded_age_main.py',
     'check_saved_bounded_program_cost.py','active_research_goal.py','current_goal_evaluation.py','test_active_research_goal.py','test_current_goal_adapter.py')
"""+s[b:]
    s=rep(s,'max(numbers)!=96','max(numbers)!=97').replace('DO_NOT_CLAIM97','DO_NOT_CLAIM98')
    s=rep(s,"for name in ('PROGRAM_TEST.json','READBACK_TEST.json'):","for name in ('READBACK_TEST.json',):")
    s=rep(s,"paid['status']!='PASS_TWO_FIXED_PRODUCTION_CALLS' or paid['costs']['victim_F_calls']!=501 or paid['costs']['victim_B_calls']!=642 or paid['costs']['pgd_iterations']!=40",
        "paid['status']!='PASS_ONE_FIXED_PRODUCTION_CALL' or paid['costs']['victim_F_calls']!=94 or paid['costs']['victim_B_calls']!=96 or paid['costs']['pgd_iterations']!=20")
    s=rep(s,"        for n,h in C.read(DIAG/'PRODUCTION_PLAN.json')['sources'].items():\n            if sha(C.ROOT/n)!=h:raise ValueError('PAID_SOURCE_BOUND:'+n)",
        """        for n,h in C.read(DIAG/'CASE_PLAN.json')['sources'].items():
            archived=DIAG/'PRODUCTION_CHECK_PROGRAM_ORIGINAL.py' if n=='bounded_age_program.py' else C.ROOT/n
            if sha(archived)!=h:raise ValueError('PAID_SOURCE_BOUND:'+n)
        fix=C.read(DIAG/'EPISODE_RESET_ENGINEERING.json')
        if sha(C.ROOT/'bounded_age_program.py')!=fix['new_sha256'] or sha(DIAG/'PRODUCTION_CHECK_PROGRAM_ORIGINAL.py')!=fix['old_sha256']:raise ValueError('EXPLICIT_PREFREEZE_ENGINEERING_REVISION')
        old=(DIAG/'PRODUCTION_CHECK_PROGRAM_ORIGINAL.py').read_text('utf-8')
        removed=\"                    need(not hasattr(public,MEMORY),'FRESH_EPISODE_PUBLIC_MEMORY')\\n\"
        if old.replace(removed,'')!=(C.ROOT/'bounded_age_program.py').read_text('utf-8') or removed not in old:raise ValueError('ONLY_EPISODE_RESET_FIX')""")
    s=s.replace('UNREGISTERED_VERIFIED_PROGRAM_ALLOCATION','UNREGISTERED_PUBLIC_AGE_BOUNDED_PROGRAM').replace('PROMOTE_VERIFIED_ALLOCATION_ORIGINAL594','PROMOTE_BOUNDED_AGE_ORIGINAL594')
    s=s.replace('R96_CLOSED_BASELINE.json','R97_CLOSED_BASELINE.json')
    s=rep(s,'Frozen R94 is direct behavior parent; one actual current legal initialization certificate gates allocating ALT10 to its selected modeled program. Certificate miss restores whole R84 original second. R84 execution base, original model, first10 and total20 retained. R95/R96 behavior not inherited.',
        'Frozen R94 is direct behavior parent. Only its finite affine-cost comparison uses causal public age support instead of unbounded nonnegative ages. Original program supply, feedback model, first10/ALT10 and actual acceptance retained. No new model queries; public-history arithmetic is metered. R95/R96/R97 behavior not inherited.')
    s=s.replace('COMPLETE_R97_ORIGINAL594','COMPLETE_R98_ORIGINAL594').replace('AUDIT_R97_COMPLETE_RESULTS','AUDIT_R98_COMPLETE_RESULTS')
    s=s.replace("name='VERIFIED_PROGRAM_ALLOCATION'","name='PUBLIC_AGE_BOUNDED_PROGRAM'")
    s=s.replace('R97_VERIFIED_PROGRAM_ALLOCATION已冻结','R98_PUBLIC_AGE_BOUNDED_PROGRAM已冻结')
    s=s.replace('R95和R96完整13/8均不重跑。','R95、R96、R97完整13/8均不重跑。')
    ast.parse(s);C.atomic_bytes(C.ROOT/'bounded_age_main.py',s.encode('utf-8'))
    s=(C.ROOT/'verified_allocation_readback.py').read_text('utf-8').replace('verified_allocation','bounded_age')
    s=rep(s,"prior={r['t']:r for r in old['steps']};G=0.;A=0;local=Counter();history=True", "prior={r['t']:r for r in old['steps']};G=0.;A=0;local=Counter();history=True\n        support=S.age.AgeSupport(task['environment']) if system=='RIAL' and task['environment'] in S.age.P.CONFIG else None")
    s=rep(s,"G+=float(row['reward']);A+=int(row['trigger']);local.update(R.validate_row(raw,row,rp))", """G+=float(row['reward']);A+=int(row['trigger'])
            observation=propagations=None
            if support is not None:
                observation=support.observe([x[:raw['layout']['physical']] for x in inputs(raw,row)],t)
                propagations=support.advance(list(map(int,row['actual_response']['env_actions'])),t)
            local.update(R.validate_row(raw,row,rp,observation,propagations))""")
    s=rep(s,"if not row[S.FIELD]['applied'] and not p['response_diverse_message_program']['applied']:",
        "if before_history and not any(d['choice_changed'] for d in row[S.FIELD]['model_comparisons']):")
    s=rep(s,"prior_unpromoted={n:C.read(C.ROOT/'diagnostics'/n/'TECHNICAL_RECEIPT.json') for n in ('PERMISSIVE_MODELED_PROGRAM_SET','CURRENT_RESPONSE_WITNESS_PROGRAM','EPISODIC_REALIZED_PROGRAM_SUPPLY')}",
        "prior_unpromoted={n:C.read(C.ROOT/'diagnostics'/n/'DECISION.json') for n in ('ARRIVAL_NATIVE_FEEDBACK','REALIZED_ACTIVE_CONTROL_RETENTION')}")
    s=s.replace('R97完整结果与反思','R98完整结果与反思').replace("print('R97_COMPLETE'","print('R98_COMPLETE'")
    s=rep(s,'单一因素为以真实合法初值响应核验决定是否替换原第二路；未通过时执行原R84第二路。原R94有限模型和成本函数保持，每个选中程序最多额外1次原生前向。12个旧初始未命中而优化成功的例子构成明确反例风险。',
        '单一因素为用因果公共历史车龄区间替代原有限程序成本比较中的无上界未知车龄。原R94程序集合、模型续策、第一10/ALT10、实际命中接受保持；新增公共支持算术单列，没有新增模型查询。保存数据仅TJ-S有10个选择变化，不能据此预先宣称完整G或TJ-L改善。')
    ast.parse(s);C.atomic_bytes(C.ROOT/'bounded_age_readback.py',s.encode('utf-8'))
    fee=C.ROOT/'diagnostics/INCREMENTAL_HISTORY_FEE_SUMMARY/R97_CLOSED_BASELINE.json'
    capture_baseline(C,fee,'R97_VERIFIED_PROGRAM_ALLOCATION')
    C.atomic(OUT/'BUILD_RECEIPT.json',dict(status='FINITE_RUNNER_AND_READBACK_READY',candidate='R98_PUBLIC_AGE_BOUNDED_PROGRAM',
        files={n:sha(C.ROOT/n) for n in ('bounded_age_main.py','bounded_age_readback.py')},fee_baseline=str(fee),model_calls=0,environment_calls=0,utc=C.utc()))
    print('R98_FINITE_RUNNER_READY_NOT_FROZEN',flush=True)
if __name__=='__main__':main()
