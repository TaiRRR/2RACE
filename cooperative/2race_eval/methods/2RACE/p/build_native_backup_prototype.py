import ast,hashlib
import context as C

def main():
    target=C.ROOT/'nav_native_backup_program.py';assert not target.exists()
    source=(C.ROOT/'arrival_value_program.py').read_text('utf-8')
    source=source.replace('Whole R98 construction, actual-response value correction before history advances.','Whole R100 construction; finite native-feedback value before actual history advance.')
    source=source.replace('import bounded_age_candidate as parent','import paid_effect_candidate as parent')
    source=source.replace('import arrival_value_choice as choice','import nav_native_backup_choice as choice')
    source=source.replace('UNREGISTERED_REALIZED_ARRIVAL_VALUE_CHOICE','UNREGISTERED_NATIVE_ARRIVAL_BACKUP')
    source=source.replace('realized_arrival_value','native_arrival_backup').replace('_arrival_value_','_nav_backup_').replace('arrival_value_','nav_backup_')
    source=source.replace("SCHEMA='ACTUAL_RESPONSE_SAME_WORLD_FINITE_ARRIVAL_VALUE_V1'","SCHEMA=choice.value.SCHEMA")
    start=source.index('def select(');end=source.index('\ndef install(',start)
    source=source[:start]+'''def select(public,obs,data,t,support,q):
    chosen,note=choice.choose(public,obs,data,int(t),support,q)
    return chosen,dict(note,parent=PARENT,actual_t=int(t),parent_final=None,extra_random_draws=0)
'''+source[end:]
    source=source.replace('chosen,note=select(public,obs,result,t,support)','chosen,note=select(public,obs,result,t,support,q)')
    source=source.replace("public.meter.add('nav_backup_worlds',note['calculation']['paired_value_worlds']);public.meter.add('nav_backup_member_states',note['calculation']['member_states'])","public.meter.add('nav_backup_scored_worlds',note['calculation']['worlds'])")
    needle="                public.meter.add('nav_backup_inclusive_seconds',time.perf_counter()-began)"
    assert needle in source
    source=source.replace(needle,"                if note.get('world_summary') is not None:\n                    for k,v in note['world_summary'].items():\n                        if isinstance(v,int):public.meter.add('nav_backup_'+k,v)\n"+needle)
    assert 'paired_value_worlds' not in source and 'import paid_effect_candidate as parent' in source
    ast.parse(source);C.atomic_bytes(target,source.encode('utf-8'))
    C.atomic(C.ROOT/'diagnostics/NATIVE_ARRIVAL_BACKUP/PROTOTYPE_SOURCE.json',dict(
        status='UNREGISTERED_PROTOTYPE',parent='R100_PAID_EFFECT_COST_CONSISTENCY',
        hook_source='arrival_value_program.py: pre-history-advance actual pair wrapper only',
        estimator_sources=['nav_native_backup_value.py','nav_native_backup_choice.py'],
        sha256=hashlib.sha256(target.read_bytes()).hexdigest(),model_calls=0,environment_calls=0,utc=C.utc()))
    print('NATIVE_BACKUP_PROTOTYPE_WRITTEN',flush=True)

if __name__=='__main__':main()
