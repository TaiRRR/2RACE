import hashlib,time,traceback
from collections import Counter,defaultdict
import context as C
import public_capture_request_priority as S
from anchor_evidence import inputs,normal_signature,ordered,equal
from reflection import write_csv

PARENT='R31_COLD_LIVE_LOGIT_SPREAD_MARGIN'
OUT=C.ROOT/'diagnostics/PUBLIC_CAPTURE_REQUEST_PRIORITY'

def main():
    start=time.perf_counter();OUT.mkdir(exist_ok=True)
    assert not (OUT/'PLAN.json').exists(),'PRESERVE_EXISTING_CENSUS'
    sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in ('public_capture_consistency.py','public_capture_request_priority.py','census_public_capture_request_priority.py')}
    C.atomic(OUT/'PLAN.json',dict(status='SAVED108_ORIGINAL_POOL_ONLY',parent=PARENT,
        question='Does exact public occupancy compatibility expose existing eligible target recipes whose desired current reward is strictly worse than normal, outside the parent first2?',
        rule='Stable order by negative upper bound of desired-minus-normal current reward over identical compatible worlds; nonnegative bounds retain parent order. Original eligibility/count/distance/slots remain. At most3 distinct catcher-flip comparisons per decision.',
        neighbors='Coarse PUBLIC_CAPTURE_INTERRUPTION_SUPPLY cannot identify same prey; PUBLIC_FAILED_CATCH_REQUEST_SUPPLY tests one receiver with no visible prey; R50 targets arbitrary other env group. This census constructs nothing and cannot establish request realizability.',
        scope='All108 saved R31 PP-O tasks/triggers in source order; no G/bin filter, no model import/call, no candidate registration. Active R65 remains frozen and complete594 required.',
        first_examples='First changed pair and first changed pair with a newly included request per system; deterministic source order, no actual response/G selection.',
        sources=sources,model_F=0,model_B=0,PGD=0,environment_calls=0,physical_starts=0,utc=C.utc()))
    groups=defaultdict(Counter);first={};events=[]
    try:
        for task in C.tasks(PARENT):
            if task['environment']!='PP-O':continue
            system=task['system'];result=C.existing(C.RUN/system,task)
            raw=C.inherited.modules(system)['storage'].read_trajectory(C.RUN/system,result)
            g=groups[system];g['episodes']+=1
            for row in raw['steps']:
                if not row['trigger']:continue
                g['triggers']+=1
                pool=ordered(row['request_coverage']['all_target_rows'])
                assert equal(pool[:2],row['request_coverage']['requests'])
                if not pool:g['cold_exact_parent']+=1;continue
                xx=inputs(raw,row);normal=normal_signature(system,raw,row,xx)['env_actions']
                ranked,note=S.prioritize(pool,[x[:27] for x in xx],normal)
                assert sorted(map(S.identity,ranked))==sorted(map(S.identity,pool))
                assert len(ranked[:2])==len(pool[:2])
                for k in ('priority_requests','unique_catch_flip_comparisons','pair_checks','triple_checks','compatible_worlds'):g[k]+=note[k]
                g['steps_with_priority']+=note['priority_requests']>0
                priorities={tuple(s['identity']) for s in note['request_scores'] if s['strict_current_reward_priority']}
                g['original_first2_priority']+=sum(S.identity(r) in priorities for r in pool[:2])
                g['ranked_first2_priority']+=sum(S.identity(r) in priorities for r in ranked[:2])
                if not note['changed']:continue
                old={S.identity(r) for r in pool[:2]};new={S.identity(r) for r in ranked[:2]}
                g['request_pair_changes']+=1;g['new_request_identity_steps']+=new!=old
                e=dict(task=task,t=int(row['t']),original=pool[:2],hypothetical=ranked[:2],note=note,
                    actual_new_response='NOT_MEASURED',new_full_G='NOT_MEASURED')
                events.append(dict(task_id=task['task_id'],system=system,t=row['t'],original=list(map(S.identity,pool[:2])),
                    hypothetical=list(map(S.identity,ranked[:2])),new_request_identity=new!=old,
                    priority_requests=note['priority_requests']))
                if system not in first:first[system]=e
                name=system+'_new_request'
                if new!=old and name not in first:first[name]=e
        assert sum(g['episodes'] for g in groups.values())==108
        record=dict(status='COMPLETE108_SAVED_SUPPLY_ONLY',groups={k:dict(v) for k,v in groups.items()},first=first,
            new_response='NOT_MEASURED',new_G='NOT_MEASURED',model_F=0,model_B=0,PGD=0,environment_calls=0,physical_starts=0,
            limits='Requested action is hypothetical. Exact current reward bounds do not imply target realization or fullG benefit. No formal candidate selected.',
            sources=sources,seconds=time.perf_counter()-start,overlaps_R65_MAIN_walltime=True,utc=C.utc())
        C.atomic(OUT/'SUMMARY.json',record);write_csv(OUT/'REQUEST_PAIR_CHANGES.csv',events)
        C.append(C.ROOT/'TIMING.jsonl',dict(kind='PUBLIC_CAPTURE_REQUEST_PRIORITY_SAVED',seconds=record['seconds'],model_calls=0,environment_calls=0,overlaps_R65_MAIN_walltime=True))
        print('PUBLIC_CAPTURE_REQUEST_PRIORITY',record['groups'],flush=True)
    except BaseException as error:
        C.atomic(OUT/'FAILURE.json',dict(error=repr(error),traceback=traceback.format_exc(),groups={k:dict(v) for k,v in groups.items()},seconds=time.perf_counter()-start,model_F=0,model_B=0,PGD=0,environment_calls=0,physical_starts=0))
        raise

if __name__=='__main__':main()
