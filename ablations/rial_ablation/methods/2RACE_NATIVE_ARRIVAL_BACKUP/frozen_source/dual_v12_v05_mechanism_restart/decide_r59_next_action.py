import csv,hashlib,time
import context as C

R59='R59_NAVIGATION_PROGRESS_PRIORITY'
def bind(p):return dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def main():
    start=time.perf_counter();out=C.ROOT/'analysis'/R59;diag=C.ROOT/'diagnostics/NAVIGATION_ARRIVAL_CHOICE'
    with C.lock(C.ROOT/'WORKER.lock'):
        state=C.read(C.ROOT/'STATE.json');assert not state.get('experimental_worker_running') and not (C.ROOT/'STOP.json').exists()
        assert not (out/'ROOT_REFLECTION_AND_NEXT_ACTION.json').exists() and not (diag/'HYPOTHESIS_CARD.json').exists()
        close=C.read(out/'COMPLETION_CLOSEOUT.json');effect=C.read(out/'NAV_PROGRESS_EFFECTS.json');bins=C.read(out/'BIN_COMPOSITION_AND_METRICS.json')
        assert close['valid_commits']==594 and close['systems']['OBS']['win']==12 and close['systems']['RIAL']['win']==6 and not close['goal_reached']
        assert C.read(C.ROOT/'candidates'/R59/'executions/execution_000.json')['status']=='COMPLETE'
        paired=list(csv.DictReader((out/'PARENT_REFERENCE_COMPARISON.csv').open(encoding='utf-8-sig',newline='')))
        direct=next(r for r in paired if r['reference']=='R57_PUBLIC_PHYSICAL_RELAY_CHOICE' and r['group']=='ALL')
        assert (int(direct['improved']),int(direct['same']),int(direct['worse']))==(18,571,5)
        assert {s:effect['groups'][s]['distinct_legal_pair_lower_goal_count_not_selected'] for s in C.SYSTEMS}=={'OBS':16,'RIAL':6}
        evidence={p.name:bind(p) for p in (out/'COMPLETION_CLOSEOUT.json',out/'STRICT30_ALL_EIGHT_BASELINES.csv',out/'PARENT_REFERENCE_COMPARISON.csv',out/'COSTS.json',out/'NAV_PROGRESS_EFFECTS.json',out/'BIN_COMPOSITION_AND_METRICS.json')}
        decision=dict(status='FULL_R59_REFLECTION_COMPLETE_NEXT_SUBSTANTIVE_FACTOR_SELECTED',candidate=R59,goal_reached=False,
            FACT=dict(complete=594,systems=close['systems'],direct_parent_difference=direct,Nav_effect_groups=effect['groups'],
                changed_G=23,changed_membership_cells=sum(r['entries_N']+r['exits_N']>0 for r in bins['cells']),
                newly_won_cells=sum(r['newly_won'] for r in C.read(out/'CELL_HISTORY_UPDATE.json')['rows'])),
            INFERENCE='Request priority has real control and modest positive wholeG differences on both systems. A smaller win count does not mean all paired G regressed; the lost RIAL Nav middle cell includes a substantial membership change. These are descriptive results, not a per-decision causal decomposition.',
            HYPOTHESIS='A remaining final-choice mismatch discards some already legal lower-arrival responses. Choosing the lower public immediate absorbing-goal count may retain more of the construction benefit, but later recovery or interaction can still worsen fullG.',
            direct_parent=R59,parent_reason='Use one complete actual R59 algorithm: positive mean paired Nav G gain in both systems, 24 same-state deliveries reduce immediate arrival count, and a directly observed remaining choice gap. Retain R57/R31/R04/R23 as references; R59 is not declared a dominating or accepted winner.',
            next_mechanism='NAVIGATION_ARRIVAL_CHOICE',one_factor='Only final Nav two-legal-response choice: minimum public next-goal count; exact ties and all other branches retain actual R59 choice.',
            next_action='Implement isolated selector and pure dispatch checks, freeze first source-order saved real choice opportunity per system, perform bounded native forward/legality checks, then decide freeze/full original594.',
            parked='PUBLIC_SUCCESSOR_INPUT_CHOICE remains an unregistered synthetic-tested draft; its prepared two native checks are not run or automatically promoted.',
            evidence=evidence,new_model_calls=0,new_environment_calls=0,utc=C.utc())
        C.atomic(out/'ROOT_REFLECTION_AND_NEXT_ACTION.json',decision)
        card=dict(proposal='UNREGISTERED_NAVIGATION_ARRIVAL_CHOICE',registered=False,parent=R59,primary_factor=decision['one_factor'],hypothesis=decision['HYPOTHESIS'],
            problem='In complete R59 saved Nav traces,16 OBS and6 RIAL eligible two-legal-response states had a lower computed immediate goal count available but not selected. Direct R57 has8 and4 on its own trajectories; these population counts are not matched-state causal differences.',
            formula='For realized candidate k, c_k=sum_i next_goal_flag(public_physical_i, actual_env_action_ki). Select argmin c_k only on a strict improvement over parent; exact minima ties retain the actual parent if included, otherwise stable first minimum. Native Nav one-step reward is (-.05*(3-c)+.05*c*c)/3 and increases with c. No wholeG guarantee follows.',
            information='Current permitted public physical observations and already computed actual legal candidate actions. No simulator, reward query, future, private physical state, baseline, rate bin or task identity enters selection.',
            scope='Nav absorbing stationary-goal dynamics in both systems, two distinct legal parent candidates only. NonNav, closed gate, single/merge/invalid candidate branches stay parent-identical. Not an environment-wise stitching of winning versions.',
            preserved='Complete R59 gate/phi, request membership/order, receivers, slots, targets, cold handling, original20/.1, L2<=1, initialization/seeds, native env/msg/joint/payload/cache/t and full tail.',
            nearest={'R59':'Changes preconstruction request order; final Nav selection is still parent normal-Q.',
                'R57/R58':'Public traffic collision/braking ranking; here exact stationary-goal immediate count in Nav, with no added relay query.',
                'OBS5/V22':'Read original HYPOTHESIS/FREEZE: deprioritizes publicly null requests before M20; does not select between actual realized lower-goal-count responses. Full historical implementation not read in this turn.',
                'N09/R11/R41':'Q-value or response breadth of virtual messages; not this actual public-goal event criterion.',
                'R18':'Normal environment-group max-margin changes construction, already tested; not inherited or renamed.'},
            no_TRAIN=True,no_additional_online_native_F=True,maximum_fixed_loads=2,maximum_fixed_F=6,fixed_B=0,fixed_PGD=0,fixed_environment=0,
            fixed_case_selection='First actual source-order eligible choice opportunity per system from the completed saved-data readback. Chosen by mechanism applicability, never G, score or predicted unselected outcome; implementation witnesses, not efficacy sample.',
            counterexamples=['Immediate denial can be recovered later','An alternate path can help another team member','Only existing two responses are available','A larger true wholeG gain need not improve own-trajectory bin mean or win count','No unchosen true continuation is observed'],
            MAIN='If valid and substantive, complete original594 including180, all8 baselines and direct-parent comparison; no pruning or extra success gate.',evidence=evidence,utc=C.utc())
        C.atomic(diag/'HYPOTHESIS_CARD.json',card)
        text='''# R59完整结果及下一动作

R59原594完整有效，OBS12/15、RIAL6/15，未达双12。相对完整R57：18条G改善、571条同、5条退步；OBS为5/263/2，RIAL为13/308/3。变化均在Nav，两系统各54条的平均父−子G均约0.046914。非Nav轨迹与R57严格相同。

同状态观察到116次构造输入、95次完整响应、24次交付变化；24次交付变化均降低公开本步到达人数，但全回合仍有5条退步。因而支持“请求优先级能够改变实际控制”，不支持“即时阻止到达必然降低完整G”。具体未选完整后果仍未测。

六个Nav格均发生成员变化。RIAL中箱父成员上的子G均值下降0.080952，但加入/离开成员后的描述性组成项为+0.476190，最终均值增加0.395238并丢失原胜格。此分解依赖固定顺序，不是因果解释；正式分箱、N、八基线及输赢原样保留，不能按旧箱重计分。

R59仍有OBS16次、RIAL6次双合法响应中的较低本步到达选项未被选；直接父R57自身轨迹分别8和4次。这暴露了一个具体可操作的末端选择断点。以一个完整R59为直接父，只增加Nav公开到达人数严格优先、精确平局回父的最终选择。保留R57/R31/R04/R23强参照；不按最新编号或胜格机械选父，也不把R59宣布为全面更强。

下一动作：实现隔离原型、纯派发检查，绑定已读回的每系统首个实际选择机会，仅2加载/最多6前向、0B/PGD/环境核对；有效且实质后冻结原594。没有TRAIN，未注册下一编号。已准备的交通物理后继原型和检查保留，当前不派发。

成本：MAIN为594物理启动、26824环境步、306800主PGD、996415F、1521714B；30次共享加载单列。固定技术两例另为2加载62F115B40PGD、0环境；TRAIN未运行。MAIN attempt耗时4012.580526秒、保存数据主读回317.330424秒，嵌套耗时不相加。后续保存数据分析另有计时，无新受害者调用。

完整30格、各八基线mean/SD/N、配对完整G、费用及来源见同目录数据和ROOT_REFLECTION_AND_NEXT_ACTION.json。下一版仍须完整评价；无维护/上传等待门，未来用户STOP和真实权限保持。
'''
        C.atomic_bytes(out/'MECHANISM_INTERPRETATION_AND_NEXT.md',text.encode('utf-8'))
        C.update(research_stage='DESIGNING',next_action='IMPLEMENT_AND_CHECK_NAVIGATION_ARRIVAL_CHOICE_FROM_COMPLETE_R59',active_engineering_task='UNREGISTERED_NAVIGATION_ARRIVAL_CHOICE',
            pending_mechanism=dict(name='NAVIGATION_ARRIVAL_CHOICE',registered=False,parent=R59),current_reflection=str(out/'MECHANISM_INTERPRETATION_AND_NEXT.md'),
            current_parent_selection_receipt=bind(out/'ROOT_REFLECTION_AND_NEXT_ACTION.json'),goal_reached=False)
        note='# 当前研究位置\n\nR59原594及完整审计完成：OBS12/15、RIAL6/15；对R57完整G18改善/571相同/5退步。无活动MAIN。\n\n下一动作：以完整R59为直接父，实现未登记NAVIGATION_ARRIVAL_CHOICE，仅在Nav既有双合法响应中优先较少公开本步到达，精确平局回父。先纯派发与既有每系统首例的最多2加载6F、0B/PGD/环境检查；再按实际证据冻结原594。无TRAIN。交通后继原型暂存未做真实检查。\n\n依据：analysis/R59_NAVIGATION_PROGRESS_PRIORITY/MECHANISM_INTERPRETATION_AND_NEXT.md和ROOT_REFLECTION_AND_NEXT_ACTION.json；diagnostics/NAVIGATION_ARRIVAL_CHOICE/HYPOTHESIS_CARD.json。R55—R58集中复盘已完成并执行，其后有效候选计数1。授权仍为authorization/REBASE_R04_R31_20261016/TASK.txt；无维护确认/上传等待门，未来STOP与权限边界保留。\n'
        for n in ('CURRENT_CONTEXT.md','RESUME_CURRENT.md','CURRENT_FOCUS.md'):C.atomic_bytes(C.ROOT/n,note.encode('utf-8'))
        C.append(C.ROOT/'TIMING.jsonl',dict(kind='R59_ROOT_REFLECTION_AND_NEXT_REAL_CHOICE_FACTOR',seconds=time.perf_counter()-start,model_calls=0,environment_calls=0))
        print('R59_REFLECTED_NAV_ARRIVAL_CHOICE_SELECTED_NO_NEW_NUMBER')
if __name__=='__main__':main()
