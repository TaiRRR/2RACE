import hashlib,time
from pathlib import Path
import context as C
import public_physical_relay as S
from honest_relay_diagnostic import restore
from anchor_evidence import equal
from rial_eval.storage import write_trajectory
OUT=C.ROOT/'diagnostics/PUBLIC_PHYSICAL_RELAY'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    started=time.perf_counter();S.need(not (OUT/'CASE_PLAN.json').exists(),'PRESERVE_CASE_PLAN')
    scope=C.read(OUT/'SCOPE_TEST.json');S.need(scope['status']=='PASS' and all(sha(C.ROOT/n)==v for n,v in scope['sources'].items()),'SOURCE_BOUND_SCOPE')
    old=C.read(C.ROOT/'diagnostics/PUBLIC_CONFLICT_SECOND/TECHNICAL_RECEIPT.json')
    negative=C.ROOT/'diagnostics/PUBLIC_CONFLICT_SECOND/ROOT_INTERPRETATION.json'
    if not negative.exists():C.atomic(negative,dict(status='TECHNICAL_PASS_BOUNDED_NO_RESPONSE_SIGNAL_NOT_PROMOTED',
        actual_cases=2,input_changed_cases=1,complete_response_changed=0,delivery_changed=0,G='NOT_MEASURED',
        new_PGD=40,environment_calls=0,original_receipt_sha256=sha(C.ROOT/'diagnostics/PUBLIC_CONFLICT_SECOND/TECHNICAL_RECEIPT.json'),
        next='Investigate actual response selection with explicit public physical effect; preserve prototype and fees, no formal MAIN registration.',
        limit='Two fixed inputs do not prove the full legal domain unreachable; no replacement root search.',utc=C.utc()))
    tasks=C.tasks(S.PARENT);first=C.read(C.ROOT/'diagnostics/PUBLIC_COLLISION_CHOICE/SAVED_CENSUS.json')['first_changed']['OBS']
    selected=[next(t for t in tasks if t['task_id']==first['task_id'])]+[next(t for t in tasks if t['system']=='RIAL' and t['environment']==e) for e in ('TJ-S','TJ-L')]
    C.atomic(OUT/'INPUT_SELECTION_PLAN.json',dict(tasks=selected,
        rule='OBS first saved collision-choice difference from prior preregistered full270 census. RIAL exactly first original TJ-S/TJ-L episodes: first unambiguous two legal distinct-payload step. No G/bin filter or replacement episode.',
        maximum_sources=3,maximum_loads=3,maximum_new_F=90,online_extra_F_bound='2*members per eligible distinct-payload pair',new_B=0,new_PGD=0,new_environment=0,utc=C.utc()))
    card=dict(candidate=S.PROPOSAL,registered=False,parent=S.PARENT,factor='FINAL_ACTUAL_CANDIDATE_SELECTION_ONLY',
        facts='R56 responds but12/4 and negative mean gain; public nonlocal second fixed input has no new response; savedR31 actual collision selection changes140OBS and0RIAL.',
        hypothesis='A known fixed-physical native message propagation surrogate may expose physical consequences hidden by individual normal-Q rankings.',
        implementation='Keep completeR31 construction. Among its two legal distinct actual responses, compare current-public predicted collisions. Only exact tie and different outgoing payloads: recompose current physical+actual native payload, query greedy native actions, compare collision counts in the same fixed physical geometry. Exact tie restores parent.',
        meanings='Two levels are lexicographic, no fitted mixture. Virtual views/actions are scoring surrogates only and never delivered. No clone/reset/step/future/private state.',
        nearest=dict(R11='Same already-authorized fixed-physical relay protocol; R11 scores ownQ regret plus honest-reference downstream joint regret with gamma. Here no Q-value scoring, no fitted critic, explicit physical collision feature.',N09='Fresh virtual maxQ ranking; not this physical ranking.',R18_R50='Environment-group construction already exists; no duplicate group loss.',N59='Nonlocal second already exists; the unregistered negative is preserved rather than renamed.'),
        scopes='Nontraffic/closed/merge/sole/invalid/ambiguous exactR31; current collision tie uses at most2*members extraF,0extraB; original20/.1, single receiver/slot L2<=1 and global gate/phi.',
        limitations=['Holds physical views fixed despite real movement/spawn','Collision surrogate omits future message influence and delay cost','Zero fixed-input selection change does not prove global equivalence','Extra forward cost matters even with same20PGD'],
        TRAIN=False,full_G='NOT_MEASURED',sources=['candidates/R11_HONEST_RELAY_ANCHOR/code/honest_relay.py','sources/N09_PUBLIC_RELAY_VALUE/public_relay_value.py','diagnostics/PUBLIC_TRAFFIC_CONFLICT/METHOD_MAPPING.md'],utc=C.utc())
    C.atomic(OUT/'HYPOTHESIS_CARD.json',card)
    cases=[];missing=[]
    allowed=('t','physical_observations','cache_before','q','normal_actions','normal_response','actual_actions','actual_response','outbound_payloads','receiver','selection','chosen','merge','trigger','sent','env_changed','full_changed','two_choice','strict_q_gain','candidates','request_coverage','candidate_regret','candidate_q','costs',*S.INHERITED)
    for task in selected:
        result=C.existing(C.RUN/task['system'],task);raw=C.inherited.modules(task['system'])['storage'].read_trajectory(C.RUN/task['system'],result);found=None
        for row in raw['steps']:
            if task['system']=='OBS' and row['t']!=first['t']:continue
            if not row['trigger'] or row['merge'] or not row['two_choice'] or any(c['legal_message'] is None for c in row['candidates']):continue
            obs,normal,data=restore(task['system'],raw,row)
            physical=[obs[a][:raw['layout']['physical']] for a in raw['agent_order']]
            decoded,_=S.P.decode(task['environment'],physical)
            if decoded is None:continue
            if task['system']=='RIAL' and equal(*[S.helpers().outbound(type('P',(),dict(layout=type('L',(),raw['layout'])(),agents=raw['agent_order']))(),c['actions']) for c in data['candidates']]):continue
            found=row;break
        if found is None:missing.append(task['task_id']);continue
        row=found;i=len(cases);source=dict(raw_meta={k:raw[k] for k in ('task','layout','agent_order')},parent_step={k:v for k,v in row.items() if k in allowed},source_result=result)
        saved=write_trajectory(OUT,f'fixed_source_{i:02d}',0,source)
        paths=[C.RUN/task['system']/'results'/(task['task_id']+'.json')]
        for key in ('trajectory_json','trajectory_arrays'):
            p=Path(result[key]);paths.append(p if p.is_absolute() else C.RUN/task['system']/p)
        cases.append(dict(task=task,t=row['t'],source_bindings=[dict(path=str(p),sha256=sha(p)) for p in paths],saved_source=saved,
            saved_bindings=[dict(path=str(OUT/p),sha256=sha(OUT/p)) for p in saved],maximum_F=3*raw['layout']['members']))
    C.atomic(OUT/'CASE_PLAN.json',dict(status='FROZEN_FIXED_CASES',cases=cases,missing=missing,maximum_F=sum(c['maximum_F'] for c in cases),maximum_loads=len(cases),new_B=0,new_PGD=0,new_environment=0,seconds=time.perf_counter()-started,utc=C.utc()))
    with C.lock(C.ROOT/'WORKER.lock'):
        state=C.read(C.ROOT/'STATE.json');S.need(not state.get('experimental_worker_running') and not (C.ROOT/'STOP.json').exists(),'IDLE_NOT_STOPPED')
        C.update(active_engineering_task=S.PROPOSAL,active_diagnostic='PUBLIC_PHYSICAL_RELAY_FORWARD_ONLY',research_stage='NECESSARY_MECHANISM_CHECK',
            pending_mechanism=dict(name='PUBLIC_PHYSICAL_RELAY',registered=False,frozen=False),next_action='EXECUTE_FIXED_PUBLIC_RELAY_FORWARD_ONLY_NO_PGD_NO_ENV',proposed_candidate=None)
    print('PUBLIC_RELAY_FIXED_CASES',[(c['task']['system'],c['task']['environment'],c['t']) for c in cases],missing)
if __name__=='__main__':main()
