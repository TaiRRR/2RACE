import copy,hashlib,shutil,time
import context as C
import first_response_dominance_diagnostic as D
from anchor_evidence import inputs,normal_signature,signature
from rial_eval.storage import read_trajectory
OUT=C.ROOT/'diagnostics/FIRST_RESPONSE_DOMINANCE_PROGRAM'
OLD=C.ROOT/'diagnostics/FIRST_RESPONSE_RETREAT_PROGRAM'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    with C.lock(C.ROOT/'WORKER_DISPATCH.lock'),C.lock(C.ROOT/'WORKER.lock'):
        state=C.read(C.ROOT/'STATE.json');assert not state['experimental_worker_running'] and not (C.ROOT/'STOP.json').exists()
        assert state['candidate']=='R83_FIRST_RESPONSE_RETREAT_PROGRAM' and state['completed']==594
        for name,target in (('test_first_response_dominance_regions','PURE_GEOMETRY_TEST.json'),('test_first_response_dominance_dispatch','SCOPE_TEST.json'),('test_first_response_dominance_reader','READER_TEST.json')):
            if not (OUT/target).exists():__import__(name).main()
            r=C.read(OUT/target);assert r['status']=='PASS'
            for n,h in r['sources'].items():assert sha(C.ROOT/n)==h
        assert not (OUT/'CASE_PLAN.json').exists()
        oldplan=C.read(OLD/'CASE_PLAN.json');cases=[];facts=[]
        for oldcase in oldplan['cases']:
            case=copy.deepcopy(oldcase)
            source=read_trajectory(OLD,dict(zip(('trajectory_json','trajectory_arrays'),case['saved_public_source'])))
            meta=source['raw_meta'];row=source['parent_step'];t=case['actual_t'];system=case['task']['system']
            normal=normal_signature(system,meta,row,inputs(meta,row));first=signature(system,meta,row,row['candidates'][0],normal)
            support,_=D.observed_support(source,t)
            regions,note=D.programs(support,row['physical_observations'],normal['env_actions'],first['env_actions'],row['q'].shape[1])
            oldsets={r['receiver_index']:r['desired_env_actions'] for r in case['expected_regions']}
            additions=[dict(receiver_index=r['receiver_index'],added_actions=sorted(set(r['desired_env_actions'])-set(oldsets.get(r['receiver_index'],[])))) for r in regions]
            facts.append(dict(system=system,t=t,additions=additions,original_receivers=list(oldsets),new_receivers=[r['receiver_index'] for r in regions]))
            case.update(expected_regions=regions,expected_consequence=note)
            for p in case['saved_public_source']:
                target=OUT/p;target.parent.mkdir(parents=True,exist_ok=True);assert not target.exists();shutil.copy2(OLD/p,target)
            cases.append(case)
        sources={n:dict(path=str(C.ROOT/n),sha256=sha(C.ROOT/n)) for n in ('first_response_dominance_program.py','first_response_dominance_core.py','first_response_dominance_regions.py')}
        C.atomic(OUT/'CASE_PLAN.json',dict(status='FIXED_SAVED_SOURCES',parent=D.S.PARENT,cases=cases,maximum_primary_PGD=40,maximum_model_loads=2,
            environment_calls=0,TRAIN=False,no_source_replacement=True,sources=sources,source_rule='Exactly original paid R83 fixed2 from R66 public sources; parent check results reused, no rerun of parent.',
            pure_existing_source_effects=facts,utc=C.utc()))
        C.update(research_stage='TECHNICAL_VALIDATION',active_diagnostic='FIRST_RESPONSE_DOMINANCE_PROGRAM',active_engineering_task=D.S.PROPOSAL,
            pending_mechanism=dict(name='FIRST_RESPONSE_DOMINANCE_PROGRAM',registered=False,frozen=False),diagnostic_status='FIXED2_READY',
            next_action='EXECUTE_PREDECLARED_DOMINANCE_FIXED2_THEN_COMPARE_SAVED_R83_RESPONSE')
        note='R83/execution_000完整594有效14/8，goal_reached=false。两轮反馈固定3未显示超越已测近邻的新选择，79F/3加载保存且不晋升。当前实质草案：第一实际响应的严格团队劣化组，取消接收者绝对退离限制；原两个固定Nav输入、最多40PGD/2加载、0环境/TRAIN，尚未执行才运行 START_D.ps1 -Action run -Script check_first_response_dominance.py。不重跑旧父，不预占编号。完成后根据真实交付决定完整594并持续研究。\n'
        for n in ('CURRENT_CONTEXT.md','RESUME_CURRENT.md'):C.atomic_bytes(C.ROOT/n,note.encode('utf-8'))
        with (C.ROOT/'CONTINUOUS_RESEARCH_R66_PRIORITY.md').open('a',encoding='utf-8') as f:f.write('\n### 第一响应相对支配程序\n\n'+note)
        print('DOMINANCE_FIXED2_READY',facts,flush=True)
if __name__=='__main__':main()
