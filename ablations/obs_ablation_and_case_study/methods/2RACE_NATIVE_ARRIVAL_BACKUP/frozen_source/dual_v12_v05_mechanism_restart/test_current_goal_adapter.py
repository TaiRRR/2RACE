import copy,json
from pathlib import Path
from types import SimpleNamespace
import active_research_goal as G
import current_goal_evaluation as A

def main():
    identity=['SYNTHETIC','REVISION','EXECUTION']
    summary=dict(candidate=identity[0],complete=True,completed=594,planned=594,
        systems={s:dict(win=w,denominator=15,partial=0,unsupported=1 if s=='RIAL' else 0) for s,w in [('OBS',12),('RIAL',11)]})
    evidence=dict(candidate=identity[0],frozen_revision=identity[1],execution_id=identity[2],frozen=True,
        method_valid=True,sample_lock_verified=True,unique_valid_commits=594,system_identities={s:identity[:] for s in ('OBS','RIAL')})
    cases=[]
    for label,stage in [('success','DELIVER'),('nonwinner','REFLECTING'),('partial','EVALUATING'),('invalid','REPAIRING'),('mosaic','REPAIRING')]:
        s,e=copy.deepcopy(summary),copy.deepcopy(evidence)
        if label=='nonwinner':s['systems']['RIAL']['win']=10
        if label=='partial':s.update(complete=False,completed=593);e['unique_valid_commits']=593
        if label=='invalid':e['method_valid']=False
        if label=='mosaic':e['system_identities']['RIAL'][0]='OTHER'
        result=A.finalize(s,e);assert result['research_stage']==stage and result['goal_reached']==(label=='success')
        cases.append(dict(name=label,expected_stage=stage,actual=result))
    runner=SimpleNamespace(evaluate=lambda:None);old=runner.evaluate
    A.install_for_new_finite_runner(runner,G.load_policy()['goal_revision'])
    assert runner.evaluate is A.provisional_evaluate and runner._historical_goal_evaluate is old
    try:A.install_for_new_finite_runner(runner,G.load_policy()['goal_revision'])
    except ValueError:pass
    else:raise AssertionError('DUPLICATE_ADAPTER')
    out=Path(__file__).parent/'authorization'/G.load_policy()['goal_revision']/'GOAL_STAGE_TESTS.json'
    assert not out.exists()
    out.write_text(json.dumps(dict(status='PASS',cases=cases,explicit_new_runner_adapter=True,
        synthetic_only=True,model_calls=0,environment_calls=0,TRAIN=0),ensure_ascii=False,indent=2),encoding='utf-8')
    print('GOAL_STAGE_PASS_5_AND_RUNNER_BINDING')
if __name__=='__main__':main()
