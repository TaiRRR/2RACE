import ast
import context as C
def write(name,s):
    p=C.ROOT/name;assert not p.exists(),'Preserve existing formal source';ast.parse(s);C.atomic_bytes(p,s.encode('utf-8'))
def main():
    proto=(C.ROOT/'navigation_arrival_choice.py').read_text('utf-8')
    write('navigation_arrival_candidate.py',proto.replace("PROPOSAL='UNREGISTERED_NAVIGATION_ARRIVAL_CHOICE'","PROPOSAL='R60_NAVIGATION_ARRIVAL_CHOICE'"))
    for old,new in (('test_navigation_arrival_choice.py','test_navigation_arrival_candidate.py'),('test_navigation_arrival_positive_dispatch.py','test_navigation_arrival_candidate_positive_dispatch.py')):
        text=(C.ROOT/old).read_text('utf-8').replace('navigation_arrival_choice','navigation_arrival_candidate').replace(old,new)
        text=text.replace("OUT=C.ROOT/'diagnostics/NAVIGATION_ARRIVAL_CHOICE'","OUT=C.ROOT/'diagnostics/NAVIGATION_ARRIVAL_CHOICE/REGISTERED_SCOPE'")

        (C.ROOT/'diagnostics/NAVIGATION_ARRIVAL_CHOICE/REGISTERED_SCOPE').mkdir(exist_ok=True)
        write(new,text)
    print('FORMAL_NAV_ARRIVAL_SOURCE_ONLY_PREPARED')
if __name__=='__main__':main()
