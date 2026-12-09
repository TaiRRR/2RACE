import hashlib,time
from pathlib import Path
import context as C
import capture_request_priority as S
from anchor_evidence import inputs,normal_signature,equal
from rial_eval.storage import write_trajectory
OUT=C.ROOT/'diagnostics/PUBLIC_CAPTURE_REQUEST_PRIORITY'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    began=time.perf_counter();S.need(not (OUT/'CASE_PLAN.json').exists(),'PRESERVE_FIXED_PLAN')
    state=C.read(C.ROOT/'STATE.json')
    S.need(not state.get('experimental_worker_running') and not (C.ROOT/'STOP.json').exists(),'CURRENT_MAIN_COMPLETE_AND_NO_STOP')
    review=C.read(C.ROOT/'analysis/R65_PUBLIC_CAPTURE_CONSISTENCY/ROOT_REFLECTION_AND_NEXT_ACTION.json')
    S.need(review['next_mechanism']=='PUBLIC_CAPTURE_REQUEST_PRIORITY' and review['parent']==S.PARENT,'ROOT_SELECTED_THIS_MECHANISM')
    close=C.read(C.ROOT/'analysis/R65_PUBLIC_CAPTURE_CONSISTENCY/COMPLETION_CLOSEOUT.json')
    S.need(close['status']=='PASS_COMPLETE594_WITH_PARENT_AND_COSTS' and close['valid_commits']==594,'R65_FULL_READBACK')
    census=C.read(OUT/'SUMMARY.json');scope=C.read(OUT/'SCOPE_TEST.json')
    S.need(scope['status']=='PASS','SOURCE_BOUND_SCOPE')
    for r in (scope,census):S.need(all(sha(C.ROOT/n)==v for n,v in r['sources'].items()),'SOURCE_IDENTITY')
    cases=[];tasks=C.tasks(S.PARENT)
    for system in ('OBS','RIAL'):
        first=census['first'][system+'_new_request']
        identity=lambda t:tuple(t[k] for k in ('system','environment','model_id','q','episode_index','initial_id'))
        task=next(t for t in tasks if identity(t)==identity(first['task']))
        result=C.existing(C.RUN/system,task);raw=C.inherited.modules(system)['storage'].read_trajectory(C.RUN/system,result)
        row=next(r for r in raw['steps'] if r['t']==first['t']);x=inputs(raw,row)
        normal=normal_signature(system,raw,row,x)
        ranked,note=S.core.prioritize(S.ordered(row['request_coverage']['all_target_rows']),[v[:27] for v in x],normal['env_actions'])
        chosen=ranked[:2]
        S.need(equal(chosen,first['hypothetical']) and equal(row['request_coverage']['requests'],first['original']) and equal(note,first['note']),'SAME_SOURCE_ORDER_CENSUS_CASE')
        source=dict(raw_meta={k:raw[k] for k in ('task','layout','agent_order')},
            parent_step={k:v for k,v in row.items() if k not in ('reward','metric','terminated','truncated')},
            seeds=raw['random_plan']['search'][row['t']],G='NOT_MEASURED')
        saved=write_trajectory(OUT,f'fixed_public_source_{len(cases):02d}',0,source)
        path=C.RUN/system/'results'/f'{task["task_id"]}.json'
        paths=[path,*[C.RUN/system/result[k] for k in ('trajectory_json','trajectory_arrays')]]
        cases.append(dict(task=task,actual_t=int(row['t']),layout=raw['layout'],agent_order=raw['agent_order'],
            source_result=str(path),source_bindings=[dict(path=str(p),sha256=sha(p)) for p in paths],saved_public_source=saved,
            saved_public_source_bindings=[dict(path=str(OUT/p),sha256=sha(OUT/p)) for p in saved],
            original_seeds=source['seeds'],census_selection=dict(proposed=[list(S.identity(r)) for r in chosen],calculation=note)))
    C.atomic(OUT/'HYPOTHESIS_CARD.json',dict(candidate=S.PROPOSAL,registered=False,parent=S.PARENT,
        primary_factor='ORIGINAL_ELIGIBLE_REQUEST_PRIORITY_BY_PUBLIC_COMPATIBLE_CURRENT_CAPTURE_REWARD',
        facts=census['groups'],hypothesis='Allocate the same native constructions to existing eligible targets with strictly lower desired current capture reward under every public-compatible world. This may expose actual harmful responses absent from the original top2; realization and completeG remain empirical.',
        formula='For each eligible request r, replace only its receiver normal environment action by target(r)%6; compute upper bound U_r of twice (desired-normal currentreward). Stable ascending U_r for U_r<0, then unchanged original order. Take the original min(2,|E|).',
        construction='Exact original target/slot/gradient, geometric unit initializer, native TARGET_MARGIN,10+10 or20,.1, seeds, L2 resolution and final selector; all nonPP-O and cold behavior exact whole R31.',
        parent_reason=review['parent_reason'],
        nearest={'R65':'Same public compatibility core, but R65 changes final selection of actual constructed responses. This candidate changes original request priority and preserves the R31 final selector.',
                 'CAPTURE_INTERRUPTION_SUPPLY':'Existing coarse two locally possible catchers do not establish a common prey; no actual construction in that census.',
                 'FAILED_CATCH_REQUEST_SUPPLY':'Existing no-visible-prey receiver condition is narrower than jointly compatible current capture consequences.',
                 'R50':'Arbitrary closest other-env group and learned program selection; this retains original eligible recipes and uses an explicit current physical outcome.',
                 'R59':'Same gradient-capture engineering used for Nav imminent-arrival requests, different native consequence and public-ambiguity problem.'},
        inputs=['Original public three local occupancy grids','native normal actions','original eligible request rows and paid gradients'],
        excluded=['Private coordinates/prey identities','future dynamics','MAIN bins/G or baseline scores','additional TRAIN or old collector'],
        risks=['Target may fail or realize an unhelpful third action','Final parent selector may discard the changed response','Current reward does not bound fullG','Changed movement/message can help later recovery'],
        technical=dict(maximum_steps=2,maximum_primary_PGD=40,maximum_loads=2,environment_calls=0,parent_replay=False),TRAIN=False,utc=C.utc()))
    C.atomic(OUT/'CASE_PLAN.json',dict(status='FROZEN_FIXED2_CHILD_ONLY',candidate=S.PROPOSAL,parent=S.PARENT,cases=cases,
        maximum_primary_PGD=40,maximum_loads=2,environment_calls=0,physical_starts=0,parent_replay=False,
        rule='First saved R31 source-order changed request identity per system. Both preselected independently of R65 G or any new response. No replacement for unfavorable results.',
        seconds=time.perf_counter()-began,utc=C.utc()))
    print('CAPTURE_REQUEST_FIXED2_PLAN_SAVED_NO_MODEL_CALLS')

if __name__=='__main__':main()
