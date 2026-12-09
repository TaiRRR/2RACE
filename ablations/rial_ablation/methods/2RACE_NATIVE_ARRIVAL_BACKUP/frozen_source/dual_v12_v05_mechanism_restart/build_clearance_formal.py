import ast,re
from pathlib import Path
R=Path(__file__).resolve().parent

def save(name,text):
    ast.parse(text);p=R/name
    assert not p.exists(),name
    p.write_text(text,encoding='utf-8')

def main():
    nums=[int(re.match(r'R(\d+)',p.name)[1]) for p in (R/'candidates').iterdir() if p.is_dir() and re.match(r'R\d+',p.name)]
    assert max(nums)==63,'Actual numbering changed; do not claim R64'
    s=(R/'public_clearance_cost_choice.py').read_text('utf-8').replace("PROPOSAL='UNREGISTERED_PUBLIC_CLEARANCE_COST_CHOICE'","PROPOSAL='R64_PUBLIC_CLEARANCE_COST_CHOICE'")
    save('clearance_cost_candidate.py',s)
    test=(R/'test_public_clearance_cost.py').read_text('utf-8').replace('import public_clearance_cost_choice as S','import clearance_cost_candidate as S')
    test=test.replace("OUT=C.ROOT/'diagnostics/PUBLIC_TRAFFIC_CLEARANCE_COST'","OUT=C.ROOT/'diagnostics/PUBLIC_TRAFFIC_CLEARANCE_COST/REGISTERED_SCOPE'")
    test=test.replace("'public_clearance_cost_choice.py'","'clearance_cost_candidate.py'").replace("'test_public_clearance_cost.py'","'test_clearance_cost_candidate.py'")
    test=test.replace("verify(ms,'public_clearance_cost_choice'","verify(ms,'clearance_cost_candidate'")
    save('test_clearance_cost_candidate.py',test)
    body=(R/'rendezvous_choice_readback.py').read_text('utf-8');body=body[body.index('def main():'):]
    body=body.replace('rendezvous_choice_main','clearance_cost_main').replace('PUBLIC_RENDEZVOUS_CHOICE','PUBLIC_TRAFFIC_CLEARANCE_COST')
    body=body.replace("fee.get('nav_progress_'+meter_key,0)","fee.get('public_physical_relay_'+meter_key,0)")
    a=body.index('        for counter,meter_key in ARRIVAL_BINDINGS.items():');b=body.index('        for counter,meter_key in TIMING_BINDINGS.items():',a)
    body=body[:a]+body[b:]
    body=body.replace('TIMING_BINDINGS','CLEARANCE_BINDINGS').replace("fee.get('rendezvous_choice_'+meter_key,0)","fee.get('clearance_choice_'+meter_key,0)")
    body=body.replace('same_state_timing_choice_changes','same_state_clearance_choice_changes')
    body=body.replace("(S.PARENT,'R57_PUBLIC_PHYSICAL_RELAY_CHOICE',", "(S.PARENT,'R63_PUBLIC_NAVIGATION_SUCCESSOR_CONTROL',")
    body=body.replace('R61完整结果与短反思','R64完整结果与短反思')
    old='一个主要因素：即时碰撞数相同的两条实际合法交通响应，按公共共同路点的假设到达间隔排序；精确平局恢复实际R60。请求、构造、原PGD20/.1、继承查询及非交通行为不变；无新增线上F/B或TRAIN。单位速度不是实际未来或完整G保证。'
    new='一个主要因素：当前碰撞平局时，按无新到达、随后全gas的有限排空代价区间严格优势选择实际合法响应，区间不确定或平局保留完整R57。年龄只用公共progress≤age≤t；这是声明续策代理，不是真实后果界。请求、构造、20/.1、继承查询及非交通行为不变；没有额外模型F/B、PGD或TRAIN，公共算术另计。'
    assert old in body;body=body.replace(old,new)
    body=body.replace('R60_INCREMENTAL_ADDENDUM','R63_INCREMENTAL_ADDENDUM').replace('R60_NAVIGATION_ARRIVAL_CHOICE/CELL_HISTORY_UPDATE','R63_PUBLIC_NAVIGATION_SUCCESSOR_CONTROL/CELL_HISTORY_UPDATE')
    body=body.replace('R61_INCREMENTAL_ADDENDUM','R64_INCREMENTAL_ADDENDUM').replace('RENDEZVOUS_CHOICE_READBACK_COMPLETE','CLEARANCE_COST_READBACK_COMPLETE')
    save('clearance_cost_readback.py',(R/'clearance_reader_header.py').read_text('utf-8')+'\n\n'+body)
    print('CLEARANCE_FORMAL_SOURCE_AND_READER_GENERATED_NOT_FROZEN')

if __name__=='__main__':main()
