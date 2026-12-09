import ast
import context as C
def main():
    st=C.read(C.ROOT/'STATE.json');assert not st.get('experimental_worker_running') and not (C.ROOT/'STOP.json').exists()
    assert C.read(C.ROOT/'diagnostics/PUBLIC_NAVIGATION_SUCCESSOR/TECHNICAL_RECEIPT.json')['changed_choices']==1
    target=C.ROOT/'public_navigation_successor_control.py';assert not target.exists()
    s=(C.ROOT/'navigation_memory_candidate.py').read_text('utf-8')
    s=s.replace("PROPOSAL='R62_PUBLIC_NAVIGATION_MEMORY_CHOICE'","PROPOSAL='UNREGISTERED_PUBLIC_NAVIGATION_SUCCESSOR_CONTROL'")
    s=s.replace('import public_navigation_belief as core','import public_navigation_belief as core\nimport public_navigation_successor_choice as feedback')
    s=s.replace('PARENT=parent.PROPOSAL',"BASE_PARENT=parent.PROPOSAL\nPARENT='R62_PUBLIC_NAVIGATION_MEMORY_CHOICE'")
    s=s.replace("FIELD='public_navigation_memory_choice'","MEMORY_FIELD='public_navigation_memory_choice'\nFIELD='public_navigation_successor_control'")
    s=s.replace('_nav_memory_previous_execute','_nav_successor_previous_execute').replace('_nav_memory_previous_compact','_nav_successor_previous_compact')
    s=s.replace('public.active_algorithm=PARENT','public.active_algorithm=BASE_PARENT')
    before="""                if nav:
                    if data['trigger']:
                        chosen,note=choose(public,obs,data,support)
                        if note['changed']:"""
    after="""                successor=None
                if nav:
                    if data['trigger']:
                        chosen,note=choose(public,obs,data,support)
                        # R62 score remains a reference on this actual child history.
                        # Only the final selected response advances the history.
                        reference=dict(data,chosen=chosen)
                        chosen,successor=feedback.choose(public,obs,reference,support,int(t))
                        public.meter.add('nav_successor_decisions')
                        public.meter.add('nav_successor_choice_changes',int(successor['changed']))
                        if chosen!=data['chosen']:"""
    assert before in s;s=s.replace(before,after)
    s=s.replace('data[FIELD]=dict(schema=SCHEMA,parent=PARENT', 'data[MEMORY_FIELD]=dict(schema=SCHEMA,parent=BASE_PARENT')
    before="""                public.meter.add('nav_memory_postparent_seconds',time.perf_counter()-tick)"""
    after="""                data[FIELD]=dict(schema=feedback.SCHEMA,parent=PARENT,actual_t=int(t),navigation=nav,choice=successor,
                    parent_choice=note['chosen'],final_choice=data.get('chosen'),environment_queries=0,virtual_inputs_delivered=False)
                public.meter.add('nav_memory_postparent_seconds',time.perf_counter()-tick)"""
    assert before in s;s=s.replace(before,after)
    s=s.replace('row[FIELD]=data[FIELD];return row','row[MEMORY_FIELD]=data[MEMORY_FIELD];row[FIELD]=data[FIELD];return row')
    s=s.replace('"""Unregistered R60 child using only a conservative public-history support.\n\nPrepared while R61\'s frozen MAIN runs; this module is not installed in that\nworker. No candidate number or additional experimental execution is created.\n"""',
        '"""Unregistered whole-R62 child: native no-attack next feedback on public singleton support. No simulator/future/private state; exact parent fallback outside this scope."""')
    ast.parse(s);C.atomic_bytes(target,s.encode('utf-8'))
    print('PUBLIC_NAV_SUCCESSOR_PRODUCTION_PROTOTYPE_WRITTEN_NO_REGISTRATION')
if __name__=='__main__':main()
