import hashlib,itertools,time
from collections import Counter,defaultdict
import context as C
import public_traffic_age_support as A
import bounded_program_cost as B
from anchor_evidence import equal,inputs
from rial_eval.storage import read_trajectory,write_trajectory
from reflection import write_csv
OUT=C.ROOT/'diagnostics/PUBLIC_AGE_BOUNDED_PROGRAM_COST';PARENT='R94_PREDICTED_RESPONSE_DIVERSITY'

def pure():
    assert not (OUT/'PURE_TEST.json').exists();count=0
    for a in itertools.product((-2,0,3),repeat=3):
        bounds=[[0,2],[1,4],[3,3]];base=dict(age_coefficients=[4,4,4],constant_centireward_units=10)
        for b in (-10,0,10):
            other=dict(age_coefficients=[4+x for x in a],constant_centireward_units=10+b)
            result=B.choose([base,other],bounds)['decisions'][0]
            exact=[b+sum(v*d for v,d in zip(a,ds)) for ds in itertools.product(*[range(l,h+1) for l,h in bounds])]
            assert (result['lower'],result['upper'])==(min(exact),max(exact));count+=1
    base=dict(age_coefficients=[1],constant_centireward_units=0)
    assert B.choose([base,base],[[0,10]])['selected_index']==0
    assert B.choose([base,dict(age_coefficients=[1],constant_centireward_units=1),dict(age_coefficients=[1],constant_centireward_units=1)],[[0,10]])['selected_index']==1
    C.atomic(OUT/'PURE_TEST.json',dict(status='PASS',interval_cases=count,tie_tests=2,model_calls=0,environment_calls=0,utc=C.utc()))

def main():
    assert not (OUT/'SAVED_CHECK.json').exists()
    if (OUT/'PURE_TEST.json').exists():
        import json
        assert json.loads((OUT/'PURE_TEST.json').read_text(encoding='utf-8-sig'))['status']=='PASS'
    else:pure()
    started=time.perf_counter()
    tasks=[t for t in C.tasks(PARENT) if t['system']=='RIAL' and t['environment'] in ('TJ-S','TJ-L')];assert len(tasks)==162
    counts=Counter();groups=defaultdict(Counter);rows=[];first={}
    for result in C.results(tasks):
        raw=read_trajectory(C.RUN/'RIAL',result);alias=result['task']['environment'];support=A.AgeSupport(alias)
        for row in raw['steps']:
            t=int(row['t']);physical=[v[:raw['layout']['physical']] for v in inputs(raw,row)]
            public=support.observe(physical,t);bounds=public['bounds'];local=Counter(steps=1)
            model=row.get('response_diverse_message_program',{}).get('supply',{}).get('model',{})
            if model.get('applied'):
                costs=model['choice']['costs'];old=model['choice']['selected_index'];local['modeled_roots']+=1
                ds=model['choice']['decisions'];valid=[d for d in ds if d['model_lower_bound'] is not None and d['model_lower_bound']>0]
                repeat=max(valid,key=lambda d:(d['model_lower_bound'],-d['branch_index']))['branch_index'] if valid else 0
                assert old==repeat
                current=B.choose(costs,[None if b is None else [0,t] for b in bounds]);history=B.choose(costs,bounds)
                ci,hi=current['selected_index'],history['selected_index']
                local['time_bound_choice_changes']+=int(ci!=old);local['history_choice_changes']+=int(hi!=old);local['history_increment_vs_time']+=int(hi!=ci)
                local['age_exact_active']+=public['exact_active'];local['age_uncertain_active']+=public['unknown_active']
                rows.append(dict(task_id=result['task']['task_id'],environment=alias,t=t,old=old,time_bound=ci,history=hi,programs=len(costs),
                    old_applied=row['response_diverse_message_program']['applied'],new_program_actual_response='NOT_MEASURED_UNLESS_OLD_SELECTED'))
                if (ci!=old or hi!=old) and alias not in first:
                    paths=write_trajectory(OUT,'first_'+alias,0,dict(raw_meta={k:v for k,v in raw.items() if k!='steps'},current_step=row,
                        source_result=result,public_age_bounds=bounds,public_observation=public,time_bound_choice=current,history_choice=history))
                    first[alias]=dict(task=result['task'],actual_t=t,old=old,time_bound=ci,history=hi,saved_raw=paths,
                        bindings=[dict(path=str(OUT/p),sha256=hashlib.sha256((OUT/p).read_bytes()).hexdigest()) for p in paths],
                        selection='First original task/time changed saved program per layout, no G/WIN filter.')
            local['public_age_comparisons']+=public['support_comparisons']
            actions=row['actual_response']['env_actions'];local['public_age_propagations']+=support.advance(list(map(int,actions)),t)
            counts.update(local);groups[alias].update(local)
        counts['episodes']+=1;groups[alias]['episodes']+=1
    write_csv(OUT/'SAVED_PROGRAM_CHOICES.csv',rows)
    C.atomic(OUT/'SAVED_CHECK.json',dict(status='COMPLETE_FINITE_SAVED_R94',counts=dict(counts),groups={k:dict(v) for k,v in groups.items()},first=first,
        sources={n:hashlib.sha256((C.ROOT/n).read_bytes()).hexdigest() for n in ('bounded_program_cost.py','check_saved_bounded_program_cost.py','public_traffic_age_support.py')},
        model_queries=0,environment_calls=0,TRAIN=0,PGD=0,actual_new_delivery='NOT_MEASURED',seconds=time.perf_counter()-started,utc=C.utc()))
    print('BOUNDED_PROGRAM_SAVED',dict(counts),[(e,c['actual_t'],c['old'],c['time_bound'],c['history']) for e,c in first.items()],flush=True)

if __name__=='__main__':main()
