import hashlib
import time
from pathlib import Path
import context as C
from rial_eval.storage import read_trajectory
from public_contingent_witness import select_new_opportunity

OUT=C.ROOT/'diagnostics/PUBLIC_CONTINGENT_SUCCESSOR_WITNESS'
OLD=C.ROOT/'diagnostics/PUBLIC_ACTIONABLE_SUCCESSOR_CHECK'
DEAD=C.ROOT/'diagnostics/PUBLIC_TRAFFIC_DEADLINE_SUPPLY'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bind(p):return dict(path=str(p),sha256=sha(p))

def main():
    start=time.perf_counter()
    with C.lock(C.ROOT/'WORKER.lock'):
        st=C.read(C.ROOT/'STATE.json')
        assert not st.get('experimental_worker_running') and not (C.ROOT/'STOP.json').exists()
        assert not (OUT/'PLAN.json').exists()
        done=C.read(DEAD/'TECHNICAL_RECEIPT.json');chain=C.read(DEAD/'PAID_CONTROL_CHAIN.json')
        assert done['status']=='PASS' and len(done['results'])==2
        assert not any(r['actual_delivery_changed'] for r in done['results'])
        closure=dict(status='VALID_FIXED_CHECK_NOT_PROMOTED',candidate_registered=False,
            facts=['Two changed request pairs: OBS 2 changed full responses, RIAL 1; delivered response unchanged in both.',
                   'OBS deadline brake was realized in candidate0 but parent preferred candidate1 with two rather than one current collisions.',
                   'RIAL selected deadline request did not realize the brake. Other untested requests are not ruled out.',
                   'Original RIAL TJ-L pool has no changed request pair in the saved census.'],
            interpretation='The tested supply priority does not yet change delivery, with different breaks in the two cases. Not a whole-domain impossibility or measured G result.',
            costs=done['costs'],new_PGD=40,environment_calls=0,physical_starts=0,complete_G='NOT_MEASURED',
            saved_reader_failure='PAID_CONTROL_CHAIN_FAILURE_000.json; serialization only, no repeated model checks',
            evidence=[bind(DEAD/n) for n in ('TECHNICAL_RECEIPT.json','PAID_CONTROL_CHAIN.json','SUMMARY.json')],
            next_action='CHECK_REAL_LEGAL_CONTROL_AT_NEW_PUBLIC_SUCCESSOR_COLLISION_OPPORTUNITIES',utc=C.utc())
        assert not (DEAD/'ROOT_INTERPRETATION.json').exists();C.atomic(DEAD/'ROOT_INTERPRETATION.json',closure)
        cases=[]
        for i in range(2):
            rec=C.read(OLD/f'case_{i:02d}.json')
            raw=read_trajectory(OLD,dict(zip(('trajectory_json','trajectory_arrays'),rec['saved_raw'])))
            op=select_new_opportunity(raw['note']['possible_pairs'],raw['note']['virtual_joints'])
            assert op is not None and op['desired_env']==0
            assert rec['t']+1<rec['task']['horizon']
            cases.append(dict(case=i,task=rec['task'],source_t=rec['t'],virtual_t=rec['t']+1,
                opportunity=op,saved_raw=rec['saved_raw'],bindings=[bind(OLD/p) for p in rec['saved_raw']],
                maximum_F=2*raw['source']['raw_meta']['layout']['members']+5,
                maximum_B=raw['source']['raw_meta']['layout']['members']+4))
        assert sum(c['maximum_F'] for c in cases)==60 and sum(c['maximum_B'] for c in cases)==33
        C.atomic(OUT/'STATE_BEFORE.json',st)
        C.atomic(OUT/'PLAN.json',dict(status='FROZEN_DISTINCT_VIRTUAL_INPUT_LEGAL_WITNESS_CHECK',cases=cases,
            whole_behavior_reference='R63_PUBLIC_NAVIGATION_SUCCESSOR_CONTROL',saved_source_parent='R60_NAVIGATION_ARRIVAL_CHOICE',
            selection='Reuse both already-paid actionable successor records in original order. First branch1-only pair requiring exactly one native env-action change. No return filtering or redraw.',
            mechanism='One-step controllability: on the complete public successor input, test original global gate then each of four desired-env native joint targets, original max-L2 gradient slot and unit geometry initialization, true FP32 resolve and response.',
            maximum_loads=2,maximum_F=60,maximum_B=33,maximum_legal_witness_constructions=8,PGD=0,environment_calls=0,physical_starts=0,
            not_MAIN=True,not_TRAIN=True,not_candidate=True,unselected_G='NOT_MEASURED',
            failure_policy='Preserve actual paid work; repair saved readback when possible, no blind replay.',utc=C.utc()))
        text='''# 公共后继中的实际可控性：有限检查

当前整版参照R63已完成594，14/6，未达标。期限供给原型两个检查没有新交付，记录已关闭而未晋升。

事实：已付费的两个交通输入中，分支1比0分别新增潜在碰撞对[3 gas,4 brake]、[6 gas,18 brake]。分支1后继的原生正常响应均为双方gas，故无攻击前瞻评分都是0。后继完整视图由当前公共物理输入、当前真实响应和输出消息构成，声明无新车辆进入。没有读取真实未来环境或私有随机源。

假设：当前动作可能创造下一原gate可利用的控制机会，而单纯无攻击续策前瞻会忽略它。先检查下一输入上的单槽L2合法刹车是否确实存在，避免把几何可能碰撞直接当作可实现控制。此轮只测试原几何单位初值，不做PGD；阴性仅否定这组有限见证，不证明全域不可达。

输入→处理→输出：复用已付费后继视图及逐成员Q；补未查询成员Q、原weighted gate扫描；gate打开时对唯一需变动作的receiver计算4个反环境动作joint的差分梯度，每目标原max-L2槽，以原单位方向初始化、原native.resolve校验真L2≤1，再查询完整FP32响应。输出实际joint、合法点、gate、是否造成公开预测碰撞。绝不直接改动作。

近邻区别：R57静态物理relay、R61单位速度会合、R63无下一攻击的后继反馈均没有这一未来合法控制见证。旧PERSISTENT_SENDER_MESSAGE_XOR_OPTION在原下一gate强制同sender的XOR消息，没有当前响应产生的明确未来物理机会、无未来输入匹配与合法点见证；其已付费负结果保留。N09等relay及旧回报学习已存在，本项不宣称首次前瞻或理论最优。本轮不再训练近期选择器。

跨领域映射：复用已读LaValle Planning Algorithms§2.3.1.1/§14.2.1.3的前驱/可达集思想；终端集合是下一公共物理碰撞，控制首先必须经合法消息实际原生解码。只做局部有限见证，没有完整状态可观测、已知随机模型或全控制域保证。若后续采用两gate方案，必须原gate打开且实到完整输入匹配才执行，主要PGD仍总20/.1；本检查没有授权绕过这些条件，也未登记候选。

计划上限：2加载、60F、33B、8合法见证，0PGD/环境/物理分支，所有新增成本计费。复用已付费Q但原global scan中的真实调用仍计入；没有将旧费用归零。源根t16/t57不同于本次virtual t17/t58模型输入；不重做旧后继检查。技术通过与存在见证分开，未运行未来交付、尾部或G。

来源：../PUBLIC_ACTIONABLE_SUCCESSOR_CHECK/TECHNICAL_RECEIPT.json及raw；../PUBLIC_TRAFFIC_DEADLINE_SUPPLY/ROOT_INTERPRETATION.json；../../persistent_message_option.py；../../public_successor_critical_choice.py；../../public_navigation_successor_choice.py。
'''
        C.atomic_bytes(OUT/'DESIGN.md',text.encode('utf-8'))
        C.update(active_diagnostic='PUBLIC_CONTINGENT_SUCCESSOR_WITNESS',active_engineering_task='PUBLIC_CONTINGENT_SUCCESSOR_WITNESS',
            diagnostic_status='FIXED2_PLAN_FROZEN',research_stage='NECESSARY_MECHANISM_CHECK',
            next_action='VALIDATE_AND_EXECUTE_FIXED2_PUBLIC_SUCCESSOR_LEGAL_WITNESS_CHECK',
            completed_diagnostic='PUBLIC_TRAFFIC_DEADLINE_SUPPLY_VALID_NOT_PROMOTED',completed_diagnostic_receipt=bind(DEAD/'ROOT_INTERPRETATION.json'),
            current_reflection=str(DEAD/'ROOT_INTERPRETATION.json'),pending_mechanism=dict(name='PUBLIC_CONTINGENT_SUCCESSOR_WITNESS',registered=False,reference_parent='R63_PUBLIC_NAVIGATION_SUCCESSOR_CONTROL'))
        for n in ('CURRENT_CONTEXT.md','RESUME_CURRENT.md','CURRENT_FOCUS.md'):
            C.atomic_bytes(C.ROOT/n,('''# 原授权研究接续

R63原594完整、OBS14/RIAL6，未达标；直接父R62为3改善591同0退步。当前无MAIN在途；距R59—R62集中复盘1个有效候选。
两份新交通后继检查及期限供给检查已完成，均未晋升。原始代码、费用与负结果保留。
当前下一动作：diagnostics/PUBLIC_CONTINGENT_SUCCESSOR_WITNESS/PLAN.json，验证并执行2个公共虚拟后继输入上的合法控制见证检查，最多2加载60F33B8见证，0PGD/环境。
研究依据authorization/REBASE_R04_R31_20261016/TASK.txt；没有新维护门、竞争Goal或TRAIN计划。未来用户停止及真实权限仍有效。
''').encode('utf-8'))
        C.append(C.ROOT/'TIMING.jsonl',dict(kind='PREPARE_CONTINGENT_WITNESS',seconds=time.perf_counter()-start,model_calls=0,environment_calls=0,utc=C.utc()))
        print('CONTINGENT_FIXED2_PLAN',[(c['task']['environment'],c['virtual_t'],c['opportunity']) for c in cases])

if __name__=='__main__':main()
