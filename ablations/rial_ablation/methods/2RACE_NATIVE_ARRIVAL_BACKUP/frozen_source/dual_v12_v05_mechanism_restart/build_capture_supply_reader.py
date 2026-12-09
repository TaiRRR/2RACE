from pathlib import Path
import ast
R=Path(__file__).resolve().parent

def once(s,a,b):
    assert s.count(a)==1,(a,s.count(a));return s.replace(a,b)

def main():
    p=R/'capture_supply_reader_header.py';assert not p.exists()
    s=(R/'capture_request_reader_header.py').read_text('utf-8')
    s=s.replace('import capture_request_priority as S','import capture_consistency_supply as S\nimport capture_consistency_candidate as A')
    s=once(s,'from cold_live_logit_spread_margin_reflection import validate_endpoint,validate_cold,validate_delivery as parent_delivery',
             'from cold_live_logit_spread_margin_reflection import validate_endpoint,validate_cold\nfrom capture_consistency_readback import validate_delivery as parent_delivery')
    s=once(s,'def validate_delivery(system,row,raw,x):',
             "CAPTURE_BINDINGS={'triggers':'decisions','capture_choice_changes':'changes','capture_pair_checks':'pair_checks','capture_triple_checks':'triple_checks','capture_worlds':'compatible_worlds'}\n\ndef validate_delivery(system,row,raw,x):")
    s=once(s,"    if not row['trigger']:\n", "    if not row['trigger']:\n        need(equal(row[A.FIELD],dict(A.note_base(row.get('chosen'),'CLOSED_EXACT_PARENT'),actual_t=t)),'CLOSED_WHOLE_R65_NOTE')\n")
    old="    x=inputs(raw,row);normal,_,_,_=validate_delivery(system,row,raw,x)"
    new="""    x=inputs(raw,row);normal,_,_,_=validate_delivery(system,row,raw,x)
    cap=row[A.FIELD]
    counts.update(capture_choice_changes=int(cap['changed']),capture_pair_checks=cap['pair_checks'],
        capture_triple_checks=cap['triple_checks'],capture_worlds=cap['compatible_worlds'],capture_applied=int(cap['applied']))
    if cap['applied'] and 'reward' in row:
        lo,hi=cap['calculation']['reward_ranges_twice'][int(cap['changed'])]
        need(lo<=2*float(row['reward'])<=hi,'ACTUAL_NATIVE_CURRENT_REWARD_IN_PUBLIC_RANGE')
        counts['current_native_reward_in_public_range']+=1"""
    s=once(s,old,new);ast.parse(s);p.write_text(s,encoding='utf-8')
    print('CAPTURE_SUPPLY_R65_READER_HEADER_BUILT')

if __name__=='__main__':main()
