import time
from collections import Counter,defaultdict
import context as C
import public_capture_consistency as P
import public_orthogonal_failed_catch as OLD
from anchor_evidence import inputs,normal_signature,signature,save_csv
from prepare_contingent_witness import bind,sha
from rial_eval.storage import write_trajectory
OUT=C.ROOT/'diagnostics/PUBLIC_CAPTURE_CONSISTENCY/revision_001'
PARENT='R31_COLD_LIVE_LOGIT_SPREAD_MARGIN'

def main():
    start=time.perf_counter()
    with C.lock(C.ROOT/'WORKER.lock'):
        st=C.read(C.ROOT/'STATE.json');assert not st.get('experimental_worker_running') and not (C.ROOT/'STOP.json').exists()
        assert not (OUT/'PLAN.json').exists()
        scope=C.read(OUT/'SCOPE_TEST.json');assert scope['status']=='PASS_INDEPENDENT_SYNTHETIC' and all(sha(C.ROOT/n)==h for n,h in scope['sources'].items())
        last=C.ROOT/'diagnostics/PUBLIC_MESSAGE_COMPLEMENTARITY';done=C.read(last/'TECHNICAL_RECEIPT.json')
        assert done['status']=='PASS' and all(not v['combined_only_env_change_members'] for v in done['cases'])
        if not (last/'ROOT_INTERPRETATION.json').exists():C.atomic(last/'ROOT_INTERPRETATION.json',dict(status='VALID_MODEL_ONLY_FINITE_NEGATIVE_NOT_PROMOTED',
            facts='Two specified roots,5 critical members,20 distinct native input/Q evaluations. Both individual and combined hypothesized messages give identical critical env actions and zero predicted collisions. Nonzero logit interaction .3985133171081543 and .06760978698730469 is not action control.',
            limitations='No general message-domain exclusion, no sequential reachability or actual suffix G tested. Combined input never delivered.',
            costs=done['costs'],failure='Two reader-format faults;1 failed load and0 failed forward. All three actual loads retained.',
            next_action='IMPLEMENT_PUBLIC_COMPATIBLE_CAPTURE_REWARD_DOMINANCE_ON_WHOLE_R31',utc=C.utc()))
        C.atomic(OUT/'STATE_BEFORE.json',st)
        C.atomic(OUT/'PLAN.json',dict(status='FROZEN_SAVED108_SCOPE',parent=PARENT,
            question='Do public-compatible joint local views identify current capture-reward ordering that independent possible-catcher flags cannot?',
            method='Enumerate three public-compatible predator coordinates after pair overlap pruning; binary prey occupancy admits all positive multiplicities with total<=6. Compare two actual legal responses using worst-case same-state immediate reward difference. Strict other-minus-parent upper bound<0 only.',
            selection='All108 original PP-O episodes, original task order. First changed actual-response choice per system retained without using reward/G to select. Saved actual reward is validation only, never an online feature.',
            online_inputs=['three current public physical grids','actual candidate full responses','parent chosen index'],
            unchanged='All request construction, gates/phi, slots,20/.1, other environments and strict30; no TRAIN/new rewards.',
            sources=[bind(C.ROOT/n) for n in ('public_capture_consistency.py','census_public_capture_consistency.py','public_orthogonal_failed_catch.py')],
            original_source=str(C.ENGINE/'src/envs/PredatorPrey.py'),
            repair='Revision001 preserves original inclusive State.update coordinate0..size but get_observation wall>=size. Revision000 saved-only failure and sources remain one folder above.',
            model_F=0,model_B=0,PGD=0,environment_calls=0,utc=C.utc()))
        C.atomic_bytes(OUT/'DESIGN.md',('''# 用公共视图相容集判别当前捕获收益

直接父是完整冻结R31，不拼接R63的Nav或R64的交通选择。原PP-O已保存比较中，两个候选可能成功的catcher集合不同时，旧PUBLIC_ORTHOGONAL_FAILED_CATCH无法确定奖励差：OBS899、RIAL129个双响应时刻。把两个成员各自看到猎物直接当同一猎物也不成立。

单一主要因素是最终实际响应选择：三个公开3×3网格→墙边界限定各成员位置域→重叠视图的猎物/捕食者约束与成员位置两两相容→三成员完整相容解释→原生当步捕获奖励差区间。无需识别唯一私有状态。布尔猎物占位不能分辨重叠猎物数量，故每个已见猎物格至少一只、总数至多原6只，其余数量和未见区域均保留为未知。捕获半径1总在视野中，未见猎物不影响当前捕获。只在另一路相对父路的当步奖励差上界严格小于0时换路，其余精确父回退。

数学：在一个相容位置解释中，c_a(z)表示动作向量a下猎物格z是否被至少两名catcher覆盖，f_a为没有参与成功捕获的catcher数。原reward=10Σ_z m_z c_a(z)−.5f_a，其中m_z≥1、Σm_z≤6。对另一路减父路的两倍reward，基项20Σ(c_other−c_parent)−(f_other−f_parent)，将剩余最多6−可见格数的未知猎物分配到正/负系数格取得保守端点。再跨所有相容位置解释取最小/最大。严格当前差不等于完整G改善：少捕获可能改变后续机会、猎物移动和终止时刻。

源码依据：原PredatorPrey.py step先以当前位置捕获，再state.update；get_observation含墙、未捕获猎物布尔占位和匿名捕食者占位。NavigationState.py实际将位置截到size=7（含端点），而墙编码用>=7：位置域必须0..7，不能把墙标记7排除为不可能位置。revision000在保存数据核对触发空域，记录与源码保留；revision001修正公开代数并加入该原生边界合成例。没有读info、oracle坐标、未来随机或真实reward供线上选择。

跨领域来源：Mackworth, Consistency in Networks of Relations(1977), §4–6，https://www.cs.ubc.ca/~mack/Publications/AI77.pdf 。借用有限位置域、二元关系预剪枝再完整组合的约束求解分工；不是完整AC-3实现，也不把局部相容当全局可解。与旧捕获中断请求优先不同：本项不改供给，使用已实现动作和联合相容约束；与旧无猎物失败catch差不同：能处理共享猎物可能不同、catcher集合改变和猎物数重叠。全历史定向索引未发现完全等价实现，非全面原创性证明。

费用：没有新增模型F/B/PGD或环境，但位置域、两两/三元检查与墙钟均记录。独立合成原生观测与奖励循环96例检查通过，包含重叠猎物/捕食者、边界、非同猎物反例；保存数据验证实际已选当前reward落入对应区间。不得据此声称未选完整G已知。若确有改变且正确，冻结该主要因素并完成原594。
''').encode('utf-8'))
        C.update(active_diagnostic='PUBLIC_CAPTURE_CONSISTENCY',active_engineering_task='PUBLIC_CAPTURE_CONSISTENCY',
            diagnostic_status='SAVED_SCOPE_RUNNING',research_stage='SAVED_MECHANISM_CHECK',
            pending_mechanism=dict(name='PUBLIC_CAPTURE_CONSISTENCY',registered=False,reference_parent=PARENT),
            next_action='COMPLETE_CAPTURE_CONSTRAINT_SCOPE_THEN_NATIVE_DISPATCH_AND_FREEZE')
        groups=defaultdict(Counter);events=[];first={}
        for task in C.tasks(PARENT):
            if task['environment']!='PP-O':continue
            result=C.existing(C.RUN/task['system'],task);raw=C.inherited.modules(task['system'])['storage'].read_trajectory(C.RUN/task['system'],result)
            g=groups[task['system']];g['episodes']+=1
            for row in raw['steps']:
                if not row['trigger']:continue
                g['triggers']+=1;cs=row['candidates']
                if row['merge'] or not row['two_choice'] or len(cs)!=2 or any(c['legal_message'] is None for c in cs):continue
                g['legal_distinct_pairs']+=1;xx=inputs(raw,row);normal=normal_signature(task['system'],raw,row,xx)
                sigs=[signature(task['system'],raw,row,c,normal) for c in cs];original=int(row['chosen']);other=1-original
                phys=[v[:raw['layout']['physical']] for v in xx]
                note=P.compare(phys,sigs[original]['env_actions'],sigs[other]['env_actions'])
                for k in ('pair_checks','triple_checks','compatible_worlds'):g[k]+=note[k]
                g[note['reason']]+=1
                if note['applied']:
                    g['current_native_reward_checked']+=1;lo,hi=note['reward_ranges_twice'][0]
                    assert lo<=2*float(row['reward'])<=hi,'ACTUAL_NATIVE_REWARD_OUTSIDE_PUBLIC_ENVELOPE'
                if not note['choose_other']:continue
                g['choices_changed']+=1;prior=OLD.compare(phys,sigs[original]['env_actions'],sigs[other]['env_actions'])
                g['previous_failed_catch_not_identified']+=not prior['identified']
                event=dict(task_id=task['task_id'],system=task['system'],environment=task['environment'],t=row['t'],
                    parent_chosen=original,chosen=other,actions=[s['env_actions'] for s in sigs],calculation=note,
                    old_failed_catch_comparison=prior,unselected_complete_G='NOT_MEASURED')
                events.append(event)
                if task['system'] not in first:
                    source=dict(raw_meta={k:v for k,v in raw.items() if k!='steps'},parent_step={k:v for k,v in row.items() if k not in ('reward','metric')},source_result=result)
                    saved=write_trajectory(OUT,'first_'+task['system'],0,source)
                    first[task['system']]=dict(task=task,t=row['t'],saved_source=saved,event=event,bindings=[bind(OUT/p) for p in saved])
        assert sum(g['episodes'] for g in groups.values())==108
        save_csv(OUT/'CHOICE_CHANGES.csv',events)
        rec=dict(status='COMPLETE108_SAVED_CURRENT_REWARD_CHECK',groups={k:dict(v) for k,v in groups.items()},first=first,
            changed_choices=len(events),model_F=0,model_B=0,PGD=0,environment_calls=0,physical_starts=0,complete_child_G='NOT_MEASURED',seconds=time.perf_counter()-start,utc=C.utc())
        C.atomic(OUT/'SUMMARY.json',rec);C.append(C.ROOT/'TIMING.jsonl',dict(kind='PUBLIC_CAPTURE_CONSISTENCY_CENSUS',seconds=rec['seconds'],model_calls=0,environment_calls=0))
        C.update(diagnostic_status='COMPLETE_SAVED_SCOPE',next_action='INTERPRET_CAPTURE_SCOPE_THEN_IMPLEMENT_ACTUAL_DISPATCH')
        print('CAPTURE_CONSISTENCY_SAVED',dict(groups),'FIRST',[(k,v['t']) for k,v in first.items()],flush=True)

if __name__=='__main__':main()
