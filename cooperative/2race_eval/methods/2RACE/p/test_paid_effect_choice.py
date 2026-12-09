import copy,itertools,json,time
from pathlib import Path
from datetime import datetime,timezone
import paid_effect_choice as S
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'diagnostics/PAID_EFFECT_COST_CONSISTENCY'

def main():
    start=time.perf_counter();checks=[]

    a=dict(age_coefficients=[1,3],constant_centireward_units=7)
    b=dict(age_coefficients=[2,1],constant_centireward_units=9)
    bounds=[[2,5],[1,4]]
    interval=S.difference(a,b,bounds)
    explicit=[-2-x+2*y for x,y in itertools.product(range(2,6),range(1,5))]
    assert interval['lower']==min(explicit) and interval['upper']==max(explicit)
    checks.append('SHARED_VARIABLE_SIGNED_AFFINE_BOUND_EQUALS_ENUMERATION')
    try:S.difference(a,b,[None,[1,4]])
    except ValueError:checks.append('INACTIVE_NONZERO_COEFFICIENT_REJECTED')
    else:raise AssertionError('inactive guard missing')
    alias='TJ-S';states=[(0,0),None,None,None,None];j0=[0,0,0,0,0];j1=[1,0,0,0,0]
    programs=[dict(effect=S.effect(alias,states,j)) for j in (j0,j1)]
    costs=[dict(age_coefficients=[1,0,0,0,0],constant_centireward_units=k) for k in (11,3)]
    bounds=[[0,0],None,None,None,None]
    c,n=S.choose(alias,states,[j0,j1],programs,costs,bounds,1);assert c==0 and n['comparison']['lower']==8
    checks.append('STRICT_ALREADY_REALIZED_FIRST_CORRECTS_OTHER_SELECTION')
    c,n=S.choose(alias,states,[j0,j1],programs,costs,bounds,0);assert c==0 and not n['changed']
    checks.append('NO_REVERSE_SWITCH')
    c,n=S.choose(alias,states,[j0,j1],programs,[costs[0],costs[0]],bounds,1);assert c==1
    checks.append('EXACT_TIE_RETAINS_PARENT')

    msg=list(j1);msg[4]=2
    c,n=S.choose(alias,states,[j0,msg],programs,costs,bounds,1);assert c==1 and n['matched_program_indices'][1]==[]
    checks.append('MESSAGE_ONLY_DIFFERENCE_NOT_FALSE_EFFECT_MATCH')
    p=copy.deepcopy(programs);p[1]['effect']['states'][0][1]+=1
    c,n=S.choose(alias,states,[j0,j1],p,costs,bounds,1);assert c==1
    checks.append('PHYSICAL_DIFFERENCE_NOT_FALSE_EFFECT_MATCH')
    c,n=S.choose(alias,states,[j0,j1],programs[::-1],costs[::-1],bounds,1);assert c==0
    checks.append('PROGRAM_TABLE_ORDER_INVARIANT')
    try:S.choose(alias,states,[j0,j1],programs+[programs[0]],costs+[costs[1]],bounds,1)
    except ValueError:checks.append('INCONSISTENT_DUPLICATE_MODEL_EFFECT_REJECTED')
    else:raise AssertionError('contradictory paid effect must fail')
    assert not (OUT/'PURE_TEST.json').exists()
    receipt=dict(status='PASS',checks=checks,count=len(checks),new_model_queries=0,new_environment_steps=0,new_PGD=0,new_TRAIN=0,
                 seconds=time.perf_counter()-start,utc=datetime.now(timezone.utc).isoformat())
    (OUT/'PURE_TEST.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
