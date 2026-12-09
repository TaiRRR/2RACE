import ast
from pathlib import Path
import context as C
from incremental_history_fee_summary import capture_baseline
ROOT=C.ROOT
source=(ROOT/'broadcast_adjoint_main.py').read_text('utf-8')
s=source.replace('broadcast_adjoint','response_diverse').replace('BROADCAST_ADJOINT','RESPONSE_DIVERSE')
s=s.replace("PREDECESSOR='R92_PERSISTENT_JOINT_PUBLIC_HISTORY'","PREDECESSOR='R93_PUBLIC_BROADCAST_ADJOINT_SUPPLY'")
s=s.replace("diagnostics/RESPONSE_DIVERSE_PROGRAM","diagnostics/PUBLIC_RESPONSE_DIVERSE_PROGRAM")
a=s.index('NEW=(');b=s.index('\ndef sha',a)
s=s[:a]+'''NEW=('response_diverse_core.py','response_diverse_frontier.py','response_diverse_candidate.py','response_diverse_program.py',
     'response_diverse_saved_model.py','response_diverse_readback_core.py','response_diverse_readback.py','response_diverse_main.py',
     'test_response_diverse.py','test_response_diverse_readback.py','check_response_diverse.py',
     'prepare_response_diverse_formal.py','build_response_diverse_main.py','prepare_response_diverse.py',
     'build_response_diverse_tests.py','build_response_diverse_check.py',
     'active_research_goal.py','current_goal_evaluation.py','test_active_research_goal.py','test_current_goal_adapter.py')
'''+s[b:]
s=s.replace('max(numbers)!=92','max(numbers)!=93').replace('DO_NOT_CLAIM93','DO_NOT_CLAIM94')
s=s.replace("paid['costs']['victim_F_calls']!=171 or paid['costs']['victim_B_calls']!=267", "paid['costs']['victim_F_calls']!=347 or paid['costs']['victim_B_calls']!=416")
s=s.replace('R92_CLOSED_BASELINE.json','R93_CLOSED_BASELINE.json')
s=s.replace('Whole frozen R84, only traffic same-env broadcast program supply via shared public one-step adjoint.', 'Whole frozen R84, predicted full-response diversity allocates at most3 public native-feedback programs; R89 finite3/terminal arithmetic reused, no whole R89 policy inheritance.')
s=s.replace('COMPLETE_R93_ORIGINAL594','COMPLETE_R94_ORIGINAL594').replace('AUDIT_R93_COMPLETE_RESULTS','AUDIT_R94_COMPLETE_RESULTS')
s=s.replace('R93_PUBLIC_RESPONSE_DIVERSE_SUPPLY','R94_PREDICTED_RESPONSE_DIVERSITY')
s=s.replace("name='PUBLIC_RESPONSE_DIVERSE_SUPPLY'", "name='PUBLIC_RESPONSE_DIVERSE_PROGRAM'")
s=s.replace('R92完整14/8不重跑。','R92完整14/8、R93完整13/9均不重跑。')
ast.parse(s);p=ROOT/'response_diverse_main.py';assert not p.exists();p.write_text(s,encoding='utf-8')
s=(ROOT/'broadcast_adjoint_readback.py').read_text('utf-8').replace('broadcast_adjoint','response_diverse').replace('R93','R94')
s=s.replace("prior_unpromoted=C.read(C.ROOT/'diagnostics/PAID_FIRST_TRAFFIC_CONTINUATION/SAVED_PATH_REFLECTION.json')", "prior_unpromoted={n:C.read(C.ROOT/'diagnostics'/n/'TECHNICAL_RECEIPT.json') for n in ('PUBLIC_DECISION_CROSSING_PROGRAM','PUBLIC_PHYSICAL_DECISION_PROGRAM')}")
s=s.replace('单一因素为下一次接收决策的广播梯度供给；一次公共无新到达模型不是实际未来，不保证完整G。', '单一因素为按预测完整响应差异分配有限程序覆盖，沿用最多三步原生反馈和明确近似尾部；公共模型不是实际未来，不保证完整G。')
s=s.replace("analysis_receipt=str(out/'COMPLETION_CLOSEOUT.json')", "evaluation_status='COMPLETE_VALID',current_evaluation_result=dict(candidate=S.PROPOSAL,completed=594,systems=summary['systems'],goal_reached=summary['pass_goal'],goal_revision=summary['goal_revision']),analysis_receipt=str(out/'COMPLETION_CLOSEOUT.json')")
ast.parse(s);p=ROOT/'response_diverse_readback.py';assert not p.exists();p.write_text(s,encoding='utf-8')
fee=ROOT/'diagnostics/INCREMENTAL_HISTORY_FEE_SUMMARY/R93_CLOSED_BASELINE.json'
capture_baseline(C,fee,'R93_PUBLIC_BROADCAST_ADJOINT_SUPPLY')
print('R94_FINITE_RUNNER_READY_WITH_R93_CLOSED_FEE_BASELINE',flush=True)
