import ast,re
import context as C
NEW=('public_navigation_belief.py','public_navigation_memory_choice.py','navigation_memory_candidate.py','navigation_memory_main.py','navigation_memory_readback.py',
     'public_navigation_memory_reader.py','test_public_navigation_belief.py','test_public_navigation_memory_choice.py','test_navigation_memory_candidate.py',
     'prepare_navigation_memory_checks.py','check_navigation_memory.py','verify_navigation_check_preparation.py','check_public_navigation_memory_reader.py',
     'check_public_navigation_reader_branches.py','check_navigation_memory_reader.py','build_navigation_memory_formal.py','promote_navigation_memory.py',
     'census_public_navigation_belief.py','record_navigation_belief_neighbors.py')
def write(name,s):
    p=C.ROOT/name;assert not p.exists(),name;ast.parse(s);C.atomic_bytes(p,s.encode('utf-8'))
def main():
    state=C.read(C.ROOT/'STATE.json');assert not state.get('experimental_worker_running') and not (C.ROOT/'STOP.json').exists()
    assert C.read(C.ROOT/'diagnostics/PUBLIC_NAVIGATION_BELIEF/TECHNICAL_RECEIPT.json')['status']=='PASS_PUBLIC_HISTORY_FORWARD_BOUND_SAVED_CHOICES'
    numbers=[int(re.match(r'R(\d+)',p.name).group(1)) for p in (C.ROOT/'candidates').iterdir() if p.is_dir() and re.match(r'R\d+',p.name)]
    assert max(numbers)==61,'Use actual next identity without competition'
    s=(C.ROOT/'public_navigation_memory_choice.py').read_text('utf-8')
    write('navigation_memory_candidate.py',s.replace("PROPOSAL='UNREGISTERED_PUBLIC_NAVIGATION_MEMORY_CHOICE'","PROPOSAL='R62_PUBLIC_NAVIGATION_MEMORY_CHOICE'"))
    s=(C.ROOT/'test_public_navigation_memory_choice.py').read_text('utf-8').replace('public_navigation_memory_choice','navigation_memory_candidate')
    s=s.replace("OUT=C.ROOT/'diagnostics/PUBLIC_NAVIGATION_BELIEF'","OUT=C.ROOT/'diagnostics/PUBLIC_NAVIGATION_BELIEF/REGISTERED_SCOPE'")
    (C.ROOT/'diagnostics/PUBLIC_NAVIGATION_BELIEF/REGISTERED_SCOPE').mkdir(exist_ok=True)
    write('test_navigation_memory_candidate.py',s)
    s=(C.ROOT/'rendezvous_choice_main.py').read_text('utf-8')
    s=s.replace('rendezvous_choice_candidate','navigation_memory_candidate').replace('rendezvous_choice_main','navigation_memory_main').replace('rendezvous_choice_readback','navigation_memory_readback')
    s=s.replace('PUBLIC_RENDEZVOUS_CHOICE','PUBLIC_NAVIGATION_MEMORY_CHOICE').replace("DIAG=C.ROOT/'diagnostics/PUBLIC_NAVIGATION_MEMORY_CHOICE'","DIAG=C.ROOT/'diagnostics/PUBLIC_NAVIGATION_BELIEF'")
    a=s.index('NEW=');b=s.index('\n\ndef sha',a);s=s[:a]+'NEW='+repr(NEW)+s[b:]
    s=s.replace('max(numbers)!=60','max(numbers)!=61').replace('DO_NOT_CLAIM61','DO_NOT_CLAIM62')
    s=s.replace('PASS_FORWARD_BOUND_SAVED_LEGAL_CHOICES','PASS_PUBLIC_HISTORY_FORWARD_BOUND_SAVED_CHOICES').replace("pilot['costs']['victim_F_calls']!=10","pilot['costs']['victim_F_calls']!=6")
    s=s.replace("scope['status']!='PASS'","scope['status']!='PASS_SYNTHETIC_FULL_HISTORY_DISPATCH'").replace("formal['status']!='PASS'","formal['status']!='PASS_SYNTHETIC_FULL_HISTORY_DISPATCH'")
    s=s.replace('SCOPE_TEST.json','PRODUCTION_SCOPE_TEST.json')
    s=s.replace('public_rendezvous_choice.py','public_navigation_memory_choice.py')
    s=s.replace("PROPOSAL='R61_PUBLIC_NAVIGATION_MEMORY_CHOICE'","PROPOSAL='R62_PUBLIC_NAVIGATION_MEMORY_CHOICE'")
    s=s.replace('PROMOTE_SUBSTANTIVE_REAL_RESPONSE_TIMING_CHOICE_FOR_COMPLETE594','PROMOTE_SUBSTANTIVE_PUBLIC_HISTORY_CHOICE_FOR_COMPLETE594')
    s=s.replace("state.get('valid_new_mechanisms_since_concentrated_review')!=2","state.get('valid_new_mechanisms_since_concentrated_review')!=3")
    s=s.replace("primary_factor='PUBLIC_ACTUAL_TRAFFIC_MEETING_GAP_CHOICE_AFTER_CURRENT_COLLISION_TIE',cold_single_merge_and_nontraffic='EXACT_PARENT'",
                "primary_factor='PUBLIC_OBSERVATION_HISTORY_SUPPORT_MAXIMIN_DISTANCE_AFTER_IMMEDIATE_ARRIVAL_TIE',single_merge_and_nonNav='EXACT_PARENT',support_prior='ALL25_GOALS_BY3_MEMBERS_BY36_POSITIONS',online_private_state=False,environment_queries=0")
    s=s.replace("get('valid_new_mechanisms_since_concentrated_review',2)","get('valid_new_mechanisms_since_concentrated_review',3)")
    s=s.replace('RENDEZVOUS_CHOICE_READBACK_REFLECTION','NAVIGATION_MEMORY_READBACK_REFLECTION')
    write('navigation_memory_main.py',s)
    old=(C.ROOT/'rendezvous_choice_readback.py').read_text('utf-8');body=old[old.index('def main():'):]
    body=body.replace('rendezvous_choice_main','navigation_memory_main')
    body=body.replace('G=0.;A=0;local=Counter()',"G=0.;A=0;local=Counter();support=S.core.Support() if task['environment']=='Nav' else None")
    body=body.replace('local.update(validate_row(raw,row,rp))','local.update(validate_row(raw,row,rp,support))')
    oldline="            _,ns,nd,_=validate_delivery(system,row,raw,inputs(raw,row));_,ps,pd,_=P.validate_delivery(system,prior,old,inputs(old,prior))"
    newline="""            x=inputs(raw,row);normal=normal_signature(system,raw,row,x)
            ns=[signature(system,raw,row,c,normal) for c in row['candidates']]
            nd=row['actual_response'] if system=='RIAL' else dict(env_actions=list(row['actual_actions']),payloads=[v.tolist() for v in row['outbound_payloads']])
            _,ps,pd,_=P.validate_delivery(system,prior,old,inputs(old,prior))"""
    assert oldline in body;body=body.replace(oldline,newline)
    body=body.replace('note=row[S.FIELD]',"note=row[S.FIELD]['choice']")
    body=body.replace('same_state_timing_choice_changes','same_state_memory_choice_changes')
    body=body.replace("task['environment'] not in S.core.P.CONFIG","task['environment']!='Nav'").replace('NONTRAFFIC_EXACT_PARENT_EPISODE','NONNAV_EXACT_PARENT_EPISODE')
    body=body.replace('TIMING_BINDINGS.items()','MEMORY_BINDINGS.items()').replace("fee.get('rendezvous_choice_'+meter_key,0)","fee.get('nav_memory_'+meter_key,0)").replace('ACTUAL_TIMING_CHOICE_FEE','ACTUAL_PUBLIC_HISTORY_FEE')
    body=body.replace('diagnostics/PUBLIC_RENDEZVOUS_CHOICE','diagnostics/PUBLIC_NAVIGATION_BELIEF')
    a=body.index("    lines=['# R61");b=body.index('    for row in comparisons:',a)
    body=body[:a]+'''    lines=['# R62完整结果与短反思',f'原594完整有效：{summary["systems"]}；同版双12={summary["pass_goal"]}。',
           '一个主要因素：公共Nav墙/目标历史支持，过去交付动作递推；实际双合法响应即时到达数相同时，最大化单步团队曼哈顿距离下界，平局实际R60。保守支持不是私有状态或精确后验；距离代理没有完整G保证。原请求/构造/20/.1与非Nav父行为不变，无TRAIN和新增在线F/B。',
           f'实际作用计数：{dict(counts)}。',
           '同当前公共状态/cache只用于比较原构造与交付；历史可能不同，未将它冒充同信息状态因果试验。未选后果NOT_MEASURED；自身分箱另作描述。']
'''+body[b:]
    body=body.replace('R61_INCREMENTAL_ADDENDUM','R62_INCREMENTAL_ADDENDUM').replace('R60_INCREMENTAL_ADDENDUM','R61_INCREMENTAL_ADDENDUM')
    body=body.replace('analysis/R60_NAVIGATION_ARRIVAL_CHOICE/CELL_HISTORY_UPDATE.json','analysis/R61_PUBLIC_RENDEZVOUS_CHOICE/CELL_HISTORY_UPDATE.json')
    body=body.replace('RENDEZVOUS_CHOICE_READBACK_COMPLETE','PUBLIC_HISTORY_READBACK_COMPLETE')
    header='''"""Complete saved native audit including chronological public support."""
import hashlib,json,statistics,time
from collections import Counter,defaultdict
from decimal import Decimal
import numpy as np
import context as C
import navigation_memory_candidate as S
import navigation_arrival_readback as P
from public_navigation_memory_reader import validate_row,set_delivery,MEMORY_BINDINGS
from anchor_evidence import inputs,equal,normal_signature,signature
from reflection import write_csv
from evaluation import evaluate
from research_continuity import after_evaluation
need=S.need
key=P.key
science=P.science
BINDINGS=dict(P.BINDINGS)
ARRIVAL_BINDINGS=dict(P.ARRIVAL_BINDINGS)
'''
    write('navigation_memory_readback.py',header+'\n'+body)
    print('R62_FORMAL_SOURCES_PREPARED_NO_REGISTRATION_OR_MAIN')
if __name__=='__main__':main()
