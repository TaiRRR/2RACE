import time,hashlib
from pathlib import Path
import context as C
import active_warm_request_pool as S
from anchor_evidence import inputs,equal
from rial_eval.storage import write_trajectory

OUT=C.ROOT/'diagnostics/ACTIVE_WARM_REQUEST_POOL'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    started=time.perf_counter()
    S.need(not (OUT/'CASE_PLAN.json').exists(),'PRESERVE_FIXED_CASES')
    census=C.read(OUT/'SUMMARY.json');scope=C.read(OUT/'SCOPE_TEST.json')
    S.need(census['status']=='PASS_SAVED_TRAFFIC_CENSUS' and scope['status']=='PASS','SAVED_CENSUS_AND_SCOPE')
    S.need(C.read(C.ROOT/'analysis/R51_R54_CONCENTRATED_REVIEW/DECISION_RECEIPT.json')['next_mechanism']=='ACTIVE_WARM_REQUEST_POOL','ACTUAL_REVIEW_SELECTION')
    S.need(C.read(C.ROOT/'candidates/R54_OBSERVED_NOOP_REQUEST_HISTORY/executions/execution_000.json')['status']=='COMPLETE','PRIOR_COMPLETE')
    allowed=('t','physical_observations','cache_before','q','normal_actions','normal_response','actual_actions','actual_response',
        'outbound_payloads','receiver','selection','chosen','merge','trigger','sent','env_changed','full_changed','two_choice','strict_q_gain',
        'candidates','request_coverage','candidate_regret','candidate_q','costs')
    cases=[]
    tasks={t['task_id']:t for t in C.tasks(S.PARENT)}
    for system in ('OBS','RIAL'):
        selected=census['first_cases'][system];task=tasks[selected['task_id']];result=C.existing(C.RUN/system,task)
        raw=C.inherited.modules(system)['storage'].read_trajectory(C.RUN/system,result)
        row=next(r for r in raw['steps'] if r['t']==selected['t'])
        pool=S.ordered(row['request_coverage']['all_target_rows'])
        requests,reason=S.core.choose(pool,selected['active_mask'],True)
        S.need([list(S.identity(r)) for r in requests]==selected['proposed'],'EXACT_FIRST_CENSUS_CASE')
        source=dict(raw_meta={k:raw[k] for k in ('task','layout','agent_order')},parent_step={k:v for k,v in row.items() if k in allowed},
                    seeds=raw['random_plan']['search'][row['t']],G='NOT_MEASURED')
        i=len(cases);saved=write_trajectory(OUT,f'fixed_public_source_{i:02d}',0,source)
        result_path=C.RUN/system/'results'/f'{task["task_id"]}.json'
        bindings=[dict(path=str(result_path),sha256=sha(result_path))]
        for field in ('trajectory_json','trajectory_arrays'):
            p=Path(result[field]);p=p if p.is_absolute() else C.RUN/system/p;bindings.append(dict(path=str(p),sha256=sha(p)))
        cases.append(dict(task=task,actual_t=row['t'],layout=raw['layout'],agent_order=raw['agent_order'],source_result=str(result_path),
            source_bindings=bindings,saved_public_source=saved,saved_public_source_bindings=[dict(path=str(OUT/p),sha256=sha(OUT/p)) for p in saved],
            original_seeds=source['seeds'],census_selection=selected))
    card=dict(candidate=S.PROPOSAL,registered=False,direct_parent=S.PARENT,primary_factor='PUBLIC_ACTIVE_MEMBER_DOMAIN_OF_ORIGINAL_TRAFFIC_WARM_REQUEST_POOL',
        problem='R54 changed five same-state traffic environment actions, all on inactive members ignored by current TrafficJunction.step. This does not prove all inactive messages useless or active changes harmful.',
        hypothesis='Prioritize original locally eligible requests whose member has current physical traffic activity, so limited native construction can change a currently executable action; evaluate real delivery and complete G, not activity alone.',
        implementation='Original global gate/phi and full geometry scan; traffic warm active subpool retains original ranking/target/best slot/unit initializer. If active eligible pool empty preserve parent. One request receives20, two receive10+10. Cold and nontraffic remain R31; final native Q selector unchanged.',
        formula='E={original eligible requests}; A={r in E: any(public physical view of receiver(r)!=0)}; choose first min(2,|A|) of A in original order if A nonempty, otherwise first min(2,|E|) of E. Steps=20/number of chosen warm requests.',
        online_inputs=['existing original eligibility rows','current public physical observation','original q/phi and permitted messages'],
        excluded=['G or MAIN bins/baseline results','private state or future RNG','unconstructed response','training labels or policy model'],
        census=dict(traffic_episodes=270,changed_requests=1546,two_to_one=384,discarded_parent_nonnormal_constructs=1690),
        risks=['inactive messages can influence future','active changes may improve team','fewer requests may reduce useful diversity','normal-Q ranking may still choose irrelevant response'],
        neighbors='R48 active other-environment-action program used extra gradients, nearest distance, random20 live-spread objective and learned p0/pE selector; R51 plurality-action program; R07 active derivative refers to joint classes. Here only R31 original warm request domain changes.',
        evidence=['analysis/R54_OBSERVED_NOOP_REQUEST_HISTORY/CHANGED_MEMBER_ACTIVITY.json','diagnostics/ACTIVE_WARM_REQUEST_POOL/SUMMARY.json','analysis/R51_R54_CONCENTRATED_REVIEW/REFLECTION_AND_ACTION.md'],
        technical=dict(new_steps=2,max_PGD=40,max_loads=2,environment_calls=0,parent_replay=False),TRAIN=False,utc=C.utc())
    C.atomic(OUT/'HYPOTHESIS_CARD.json',card)
    C.atomic(OUT/'CASE_PLAN.json',dict(status='FROZEN_TECHNICAL_CASES',candidate=S.PROPOSAL,parent=S.PARENT,cases=cases,
        selection='Exactly census first changed task/step per system in original manifest order. No G or new response selection; not a representative performance estimate.',
        maximum_new_production_steps=2,maximum_primary_PGD=40,maximum_victim_loads=2,physical_starts=0,environment_calls=0,parent_replay=False,TRAIN=False,
        census_sha256=sha(OUT/'SUMMARY.json'),prepare_seconds=time.perf_counter()-started,utc=C.utc()))
    print('ACTIVE_WARM_FIXED_TWO_INPUT_PLAN_SAVED',flush=True)

if __name__=='__main__':main()
