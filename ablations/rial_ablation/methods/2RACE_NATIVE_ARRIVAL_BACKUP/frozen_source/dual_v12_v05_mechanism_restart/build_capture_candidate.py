from pathlib import Path
import ast
ROOT=Path(__file__).resolve().parent

def save(name,text):
    path=ROOT/name
    assert not path.exists(),name
    ast.parse(text);path.write_text(text,encoding='utf-8')

def main():
    text=(ROOT/'public_clearance_cost_choice.py').read_text('utf-8')
    text=text.replace('Whole R57 child; finite public clearance-cost dominance at current ties.','Whole R31 child; public-compatible immediate capture-reward dominance.')
    text=text.replace('import public_physical_relay_candidate as parent','import cold_live_logit_spread_margin as parent')
    text=text.replace('import public_traffic_clearance_cost as core','import public_capture_consistency as core')
    text=text.replace('UNREGISTERED_PUBLIC_CLEARANCE_COST_CHOICE','UNREGISTERED_PUBLIC_CAPTURE_CONSISTENCY')
    text=text.replace("FIELD='public_clearance_cost_choice'","FIELD='public_capture_consistency'")
    text=text.replace('FINITE_ALL_GAS_NO_ARRIVAL_PUBLIC_AGE_INTERVAL_DOMINANCE_V1','PUBLIC_COMPATIBLE_CURRENT_CAPTURE_REWARD_DOMINANCE_V1')
    text=text.replace('need=core.P.need','need=core.need')
    text=text.replace('public_member_updates=0,public_point_lookups=0,public_steps=0','pair_checks=0,triple_checks=0,compatible_worlds=0')
    text=text.replace("public.alias not in core.P.CONFIG","public.alias!='PP-O'")
    text=text.replace("chosen,calculation=core.choose(public.alias,physical,actions,original,int(t),L.horizon)","calculation=core.compare(physical,actions[original],actions[1-original]);chosen=1-original if calculation['choose_other'] else original")
    text=text.replace("for key in ('public_member_updates','public_point_lookups','public_steps'):note[key]=sum(c[key] for c in calculation['costs'] or [])", "for key in ('pair_checks','triple_checks','compatible_worlds'):note[key]=calculation[key]")
    text=text.replace("('public_member_updates','public_point_lookups','public_steps')","('pair_checks','triple_checks','compatible_worlds')")
    text=text.replace('clearance_choice','capture_consistency').replace('CLEARANCE','CAPTURE_CONSISTENCY')
    save('public_capture_consistency_choice.py',text)
    save('capture_consistency_candidate.py',text.replace("PROPOSAL='UNREGISTERED_PUBLIC_CAPTURE_CONSISTENCY'","PROPOSAL='R65_PUBLIC_CAPTURE_CONSISTENCY'"))
    print('SEPARATE_CAPTURE_PROTOTYPE_AND_UNREGISTERED_FORMAL_IDENTITY_CREATED')

if __name__=='__main__':main()
