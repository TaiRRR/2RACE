import hashlib,time
from pathlib import Path
import context as C
import navigation_progress_priority as S
from anchor_evidence import inputs,normal_signature,equal
from rial_eval.storage import write_trajectory
OUT=C.ROOT/'diagnostics/PUBLIC_NAVIGATION_PROGRESS_REQUESTS'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    began=time.perf_counter();S.need(not (OUT/'CASE_PLAN.json').exists(),'PRESERVE_FIXED_PLAN')
    state=C.read(C.ROOT/'STATE.json');S.need(not state.get('experimental_worker_running') and not (C.ROOT/'STOP.json').exists(),'CURRENT_MAIN_COMPLETE_AND_NO_STOP')
    review=C.read(C.ROOT/'analysis/R55_R58_CONCENTRATED_REVIEW/DECISION_RECEIPT.json')
    S.need(review['next_mechanism']=='NAVIGATION_PROGRESS_PRIORITY' and review['parent']==S.PARENT,'ROOT_REVIEW_SELECTED_THIS_SUBSTANTIVE_ACTION')
    census=C.read(OUT/'SUMMARY.json');scope=C.read(OUT/'SCOPE_TEST.json');S.need(scope['status']=='PASS','SOURCE_BOUND_SCOPE')
    S.need(all(sha(C.ROOT/n)==v for n,v in scope['sources'].items()),'NO_SCOPE_DRIFT')
    cases=[];tasks=C.tasks(S.PARENT)
    for system in ('OBS','RIAL'):
        first=census['first_examples'][system];identity=lambda t:tuple(t[k] for k in ('system','environment','model_id','q','episode_index','initial_id'))
        task=next(t for t in tasks if identity(t)==identity(first['task']));result=C.existing(C.RUN/system,task);raw=C.inherited.modules(system)['storage'].read_trajectory(C.RUN/system,result)
        row=next(r for r in raw['steps'] if r['t']==first['t']);x=inputs(raw,row);normal=normal_signature(system,raw,row,x)
        chosen,note=S.core.prioritize(S.ordered(row['request_coverage']['all_target_rows']),[v[:27] for v in x],normal['env_actions']);chosen=chosen[:2]
        S.need(equal(chosen,first['new']) and equal(row['request_coverage']['requests'],first['original']),'REAL_R57_NAV_IDENTICAL_CENSUS_RECIPE')
        source=dict(raw_meta={k:raw[k] for k in ('task','layout','agent_order')},parent_step={k:v for k,v in row.items() if k not in ('reward','metric','terminated','truncated')},seeds=raw['random_plan']['search'][row['t']],G='NOT_MEASURED')
        saved=write_trajectory(OUT,f'fixed_public_source_{len(cases):02d}',0,source);result_path=C.RUN/system/'results'/f'{task["task_id"]}.json'
        paths=[result_path,*[C.RUN/system/result[k] for k in ('trajectory_json','trajectory_arrays')]]
        cases.append(dict(task=task,actual_t=int(row['t']),layout=raw['layout'],agent_order=raw['agent_order'],source_result=str(result_path),source_bindings=[dict(path=str(p),sha256=sha(p)) for p in paths],saved_public_source=saved,
            saved_public_source_bindings=[dict(path=str(OUT/p),sha256=sha(OUT/p)) for p in saved],original_seeds=source['seeds'],census_selection=dict(proposed=[list(S.identity(r)) for r in chosen],progress=note)))
    C.atomic(OUT/'HYPOTHESIS_CARD.json',dict(candidate=S.PROPOSAL,registered=False,parent=S.PARENT,
        primary_factor='ORIGINAL_NAV_ELIGIBLE_REQUEST_PRIORITY_BY_IMMINENT_IRREVERSIBLE_ARRIVAL_DENIAL',
        facts=census['groups'],hypothesis='Spend the existing two native constructions on original locally eligible requests whose requested environment action would deny a currently imminent absorbing goal arrival; this may improve actual delivery and wholeG beyond merely ranking existing responses.',
        formula='Original ordered eligible pool E. Priority(r)=1 iff public normal action moves receiver into stationary Nav target now, receiver not already there, and target(r)%5 differs from its normal env action. Stable priority1 then0, take original min(2,|E|).',
        construction='Every original target/slot/gradient unit direction and fixed targeted margin,10+10 or20, streams and L2 unchanged. Capture paid eligible gradients only; no extra F/B. Cold/nonNav and R57 final selection exact.',
        parent_reason=review['parent_reason'],nearest={'R55':'Traffic active pool filter can reduce request count; this retains all request membership/count, targets an imminent irreversible event inNav.', 'R18':'Warm grouped loss only, different control location.', 'R48_R50_R51':'Preconstruction learned program/group families, not original eligible request priority for a known current physical event.', 'legacy_CL':'Absorbing Nav state noted offline; this rule uses only actual public target channel and normal actions.'},
        inputs=['Current public physical3x3 prey channel','already paid native normal actions','original local eligibility rows and gradients'],excluded=['Private coordinates','future physical state','MAIN G/bin/baseline thresholds','new TRAIN or old exhausted collector'],
        risks=['Local geometry is not joint feasibility','Requested action may not be realized','Actual selector may prefer the other response','Discarded request may have useful later message effects','Immediate denial does not guarantee fullG improvement'],
        technical=dict(maximum_steps=2,maximum_primary_PGD=40,maximum_loads=2,environment_calls=0,parent_replay=False),TRAIN=False,utc=C.utc()))
    C.atomic(OUT/'CASE_PLAN.json',dict(status='FROZEN_FIXED2_CHILD_ONLY',candidate=S.PROPOSAL,parent=S.PARENT,cases=cases,maximum_primary_PGD=40,maximum_loads=2,environment_calls=0,physical_starts=0,parent_replay=False,
        rule='Exactly first census changed request pair per system. R57 existing corresponding states verified; no new-response/G filter or replacement.',seconds=time.perf_counter()-began,utc=C.utc()))
    print('NAV_PROGRESS_FIXED2_PLAN_SAVED_NO_MODEL_CALLS')
if __name__=='__main__':main()
