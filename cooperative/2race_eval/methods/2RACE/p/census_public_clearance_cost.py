import time
from collections import Counter,defaultdict
import context as C
import public_traffic_clearance_cost as S
import public_rendezvous_requests as R
from anchor_evidence import inputs,normal_signature,signature,save_csv
from rial_eval.storage import write_trajectory
from prepare_contingent_witness import bind
PARENT='R57_PUBLIC_PHYSICAL_RELAY_CHOICE'
OUT=C.ROOT/'diagnostics/PUBLIC_TRAFFIC_CLEARANCE_COST'
PREV=C.ROOT/'diagnostics/PUBLIC_CONTINGENT_SUCCESSOR_WITNESS'

def main():
    start=time.perf_counter()
    with C.lock(C.ROOT/'WORKER.lock'):
        st=C.read(C.ROOT/'STATE.json');assert not st.get('experimental_worker_running') and not (C.ROOT/'STOP.json').exists()
        assert not (OUT/'PLAN.json').exists()
        paid=C.read(PREV/'TECHNICAL_RECEIPT.json');assert paid['status']=='PASS' and not any(r['any_witness'] for r in paid['cases'])
        C.atomic(PREV/'ROOT_INTERPRETATION.json',dict(status='VALID_FINITE_NEGATIVE_NOT_PROMOTED',
            result='Both original global gates open. Eight legal unit initializations retain joint5/gas; no future collision witness.',
            limitations='Only four targets at original max-gradient slots on each of two virtual inputs. Not a nonlinear-domain impossibility; actual future delivery and G not run.',
            costs=paid['costs'],model_loads=2,PGD=0,environment_calls=0,physical_starts=0,
            next_action='SAVED_PUBLIC_FINITE_CLEARANCE_COST_SCOPE_FROM_WHOLE_R57',evidence=bind(PREV/'TECHNICAL_RECEIPT.json'),utc=C.utc()))
        design='''# 有限排空代价：真实响应的后果排序

选择完整R57(12/7)作直接行为参照：R31原构造与已验证当前碰撞/消息relay链；它保留不同于R63(14/6)的两系统取舍。新候选不会拼接R63的Nav与R57的RIAL。主要因素仅为原两合法响应的交通最终选择；保留原global gate、请求、槽、初始化、PGD20/.1及当前严格碰撞偏好。

已观察断点：若当前碰撞平局，R57的固定物理relay遗漏有限时域内车辆离开与停留时长；R58只数刹车，不能区分来不及退出的无效延迟；R61只比较一个会合对。新的公共近似模型在当前实际响应之后声明所有存量车持续gas、无新到达，计算剩余时域的全部碰撞及停留代价。它不是实际攻击续策或真实G，也没有对线上未来的访问。

原生reward为每仍活跃车−.01*age、每对碰撞−10，车辆gas离开后当步不再收停留费；到达发生在reward之后。公共进度p与绝对时刻t给出p≤age≤t。给定当前真实动作a∈{0,1}、路线剩余距离d与剩余步r，未来all-gas时收费步数m=min(r,d−a)。以百分之一为整数单位，代价C=Σ[m*age+m(m+1)/2]+1000*碰撞数。对另一路减父路的C差，在同一各车年龄变量上取精确区间端点；只有整个区间严格正才换路，平局/不确定精确父回退。年龄区间不冒充真实年龄，常数来自原reward而非调参。

与已测近邻：R58当前active brake count没有截尾完成时刻或年龄/碰撞积分；R61关注最早会合对时差，不积分所有存量车；R63使用原生下一步响应但仅Nav，未来续策不同。期限供给原型改构造前请求，本方案改真实构造后选择。历史V/N/R索引中按duration/sojourn/驻留/排空关键词未找到等价机制，这不是全面原创性证明。

借鉴已读LaValle Planning Algorithms有限时域成本到达/动态规划的思想，使用最简单的声明续策评分，不声称复制原算法或最优性。真实团队可能恢复，未来新到达/消息行为可能反转排序，模型误差必须由完整MAIN检验。本次先保存数据判别是否改变实际交付、是否区别R58/R61；不以代理收益宣称G改善。

本次范围：R57交通270条既有完整轨迹，0加载/模型F/B/PGD/环境；前缀公共输入、已付费真实候选响应和实际t用于评分。所有全G字段不参与选根；首次改交付按任务原序、每系统保存一个输入供必要生产检查。没有MAIN抽样或回放。

源码依据：TrafficJunction.py:117–158和reset初始化；public_active_braking.py；public_rendezvous_choice.py；public_traffic_conflict.py。前项55F/33B负检查及期限供给40PGD费用保留；不是每次换题归零。
'''
        C.atomic_bytes(OUT/'DESIGN.md',design.encode('utf-8'))
        C.atomic(OUT/'PLAN.json',dict(status='FROZEN_SAVED_ONLY_SCOPE',parent=PARENT,episodes=270,
            selection='All saved traffic steps in original task order; first changed actual response per system; no future outcome selection.',
            model_loads=0,model_F=0,model_B=0,PGD=0,environment_queries=0,
            sources=[bind(C.ROOT/n) for n in ('public_traffic_clearance_cost.py','census_public_clearance_cost.py')],utc=C.utc()))
        C.update(active_diagnostic='PUBLIC_TRAFFIC_CLEARANCE_COST',active_engineering_task='PUBLIC_TRAFFIC_CLEARANCE_COST',
            next_action='COMPLETE_SAVED_CLEARANCE_COST_SCOPE_THEN_IMPLEMENT_OR_REVISE',research_stage='SAVED_MECHANISM_CHECK',diagnostic_status='SAVED_CENSUS_RUNNING')
        groups=defaultdict(Counter);events=[];first={}
        for task in C.tasks(PARENT):
            if task['environment'] not in S.P.CONFIG:continue
            result=C.existing(C.RUN/task['system'],task);storage=C.inherited.modules(task['system'])['storage'];raw=storage.read_trajectory(C.RUN/task['system'],result)
            group=groups[task['system']+'/'+task['environment']];group['episodes']+=1
            for row in raw['steps']:
                if not row['trigger']:continue
                group['trigger']+=1
                if row['merge'] or not row['two_choice'] or len(row['candidates'])!=2 or any(c['legal_message'] is None for c in row['candidates']):continue
                x=inputs(raw,row);normal=normal_signature(task['system'],raw,row,x)
                sig=[signature(task['system'],raw,row,c,normal) for c in row['candidates']];actions=[s['env_actions'] for s in sig]
                choice,note=S.choose(task['environment'],[v[:raw['layout']['physical']] for v in x],actions,int(row['chosen']),row['t'],raw['layout']['horizon'])
                group['eligible_pairs']+=1;group[note['reason']]+=1
                group['public_member_updates']+=sum(c['public_member_updates'] for c in note['costs'] or [])
                if not note['changed']:continue
                assert actions[choice]!=actions[row['chosen']]
                states,_=S.P.decode(task['environment'],[v[:raw['layout']['physical']] for v in x])
                brakes=[sum(s is not None and int(a[i])==0 for i,s in enumerate(states)) for a in actions]
                r58=0 if brakes[0]>brakes[1] else 1 if brakes[1]>brakes[0] else row['chosen']
                pair,checks=R.meeting_pair(task['environment'],states,raw['layout']['horizon']-row['t'])
                keys=[R.score(pair,a)[0] for a in actions] if pair is not None else None
                r61=row['chosen'] if keys is None or keys[row['chosen']]==max(keys) else 1-row['chosen']
                group['different_from_R58_rule_on_same_input']+=choice!=r58;group['different_from_R61_rule_on_same_input']+=choice!=r61
                event=dict(task_id=task['task_id'],system=task['system'],environment=task['environment'],t=row['t'],original=row['chosen'],chosen=choice,
                    interval=note['other_minus_parent_cost_interval_hundredths'],costs=note['costs'],actions=actions,
                    active_brakes=brakes,R58_same_input_rule_choice=r58,R61_same_input_rule_choice=r61,complete_child_G='NOT_MEASURED')
                events.append(event)
                if task['system'] not in first:
                    source=dict(raw_meta={k:v for k,v in raw.items() if k!='steps'},parent_step={k:v for k,v in row.items() if k not in ('reward','metric')},source_result=result)
                    saved=write_trajectory(OUT,'first_'+task['system'],0,source)
                    first[task['system']]=dict(task=task,t=row['t'],saved_source=saved,note=note,
                        source_bindings=[bind(C.RUN/task['system']/result[k]) for k in ('trajectory_json','trajectory_arrays')],saved_bindings=[bind(OUT/p) for p in saved])
        save_csv(OUT/'CHOICE_CHANGES.csv',events)
        rec=dict(status='COMPLETE_SAVED_ONLY',groups={k:dict(v) for k,v in groups.items()},first=first,changes=len(events),
            actual_new_trajectory='NOT_RUN',complete_child_G='NOT_MEASURED',model_loads=0,model_F=0,model_B=0,PGD=0,environment_queries=0,
            seconds=time.perf_counter()-start,utc=C.utc())
        assert sum(g['episodes'] for g in groups.values())==270
        C.atomic(OUT/'SUMMARY.json',rec);C.append(C.ROOT/'TIMING.jsonl',dict(kind='SAVED_CLEARANCE_COST_CENSUS',seconds=rec['seconds'],model_calls=0,environment_calls=0))
        C.update(diagnostic_status='SAVED_SCOPE_COMPLETE',next_action='INTERPRET_SAVED_CLEARANCE_COST_SCOPE_AND_IMPLEMENT_DISTINCT_CHILD')
        print('CLEARANCE_COST_SAVED',dict(groups),'first',[(s,c['task']['environment'],c['t']) for s,c in first.items()],flush=True)

if __name__=='__main__':main()
