import ast
import context as C

def main():
    target=C.ROOT/'check_native_backup_program.py';assert not target.exists()
    s=(C.ROOT/'check_arrival_value_program.py').read_text('utf-8')
    s=s.replace('import arrival_value_program as S','import nav_native_backup_program as S')
    s=s.replace('REALIZED_ARRIVAL_VALUE_CHOICE','NATIVE_ARRIVAL_BACKUP')
    start=s.index('FILES=');end=s.index('\ndef sha(',start)
    s=s[:start]+"FILES=('nav_native_backup_program.py','nav_native_backup_choice.py','nav_native_backup_value.py','test_nav_native_backup_program.py','check_native_backup_program.py')\n"+s[end:]
    s=s.replace("saved=C.read(OUT/'SAVED_CHECK.json')","saved=C.read(OUT/'CURRENT_PARENT_SAVED_CHECK.json')")
    s=s.replace("inherited=('bounded_age_candidate.py'","inherited=('paid_effect_candidate.py','paid_effect_choice.py','bounded_age_candidate.py'")
    s=s.replace("saved=bind(OUT/'SAVED_CHECK.json')","saved=bind(OUT/'CURRENT_PARENT_SAVED_CHECK.json')")
    s=s.replace("verify(ms,'arrival_value_program','install.<locals>.execute',C.ROOT/'arrival_value_program.py')","verify(ms,'nav_native_backup_program','install.<locals>.execute',C.ROOT/'nav_native_backup_program.py')")
    old="""                for k in ('victim_F_calls','victim_B_calls','pgd_iterations'):
                    assert fees[k]==old['costs'].get(k,0),'NO_NEW_QUERY_OPERATOR_OR_CONSTRUCTION_'+k"""
    new="""                assert 0<=note['extra_F']<=6 and fees['nav_backup_reference_F']==note['extra_F']
                assert fees['victim_F_calls']==old['costs'].get('victim_F_calls',0)+note['extra_F'],'EXACT_DECLARED_REFERENCE_F'
                for k in ('victim_B_calls','pgd_iterations'):
                    assert fees[k]==old['costs'].get(k,0),'UNCHANGED_CONSTRUCTION_'+k"""
    assert old in s;s=s.replace(old,new)
    s=s.replace("'ARRIVAL_VALUE_","'NATIVE_BACKUP_")
    s=s.replace('AUDIT_PAID_ACTUAL_SELECTION_PACKETS_THEN_FORMAL_CANDIDATE','AUDIT_NATIVE_BACKUP_PACKETS_THEN_DECIDE_FORMAL_CANDIDATE')
    s=s.replace('First original task/time changed selection of two saved actual responses per system, declared before native outcomes; no G/WIN/root expansion.','First original task/time strict feedback-only choice per system from same-source exact saved-Q inputs; actual R100 constructions unchanged; no G/WIN/root expansion; offline Q lookup never deployed.')
    ast.parse(s);C.atomic_bytes(target,s.encode('utf-8'))
    print('NATIVE_BACKUP_FIXED2_CHECKER_WRITTEN',flush=True)

if __name__=='__main__':main()
