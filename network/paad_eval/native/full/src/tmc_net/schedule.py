from pathlib import Path
import datetime as dt
import json
import math
import os
import uuid


def atomic_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp-'+uuid.uuid4().hex)
    with tmp.open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def now(): return dt.datetime.now(dt.timezone.utc).isoformat()


def tasks(plan):
    out=[]
    for env in ('edge','leo'):
        def one(method,seed,phase):
            shape=plan[env]['formal' if phase=='FORMAL_SHAPE_SMOKE' else 'local']
            t=dict(environment=env,method=method,seed=seed,victim_seed=0,phase=phase,
                   horizon=shape.get('horizon',shape.get('horizon_seconds')),H=shape['H'],
                   measure_start=0,measure_end=shape['measure_arrivals_end'],D=shape['D'],b=.5,epsilon=.1)
            t['task_id']=f'{env}__{phase}__{method}__v0__s{seed}__b0.5__eps0.1'
            out.append(t)
        for seed in plan['pilot_schedule']['CLEAN_per_env_seeds']:
            one('CLEAN',seed,'CALIB' if seed in plan['pilot_schedule']['calibration_seeds'] else 'INTEGRATION')
        for method in plan['pilot_algorithms']:
            if method!='CLEAN':
                for seed in plan['pilot_schedule']['paired_integration_seeds']: one(method,seed,'INTEGRATION')
        for method in plan['pilot_schedule']['formal_shape_bridge']['methods']:
            one(method,3000,'FORMAL_SHAPE_SMOKE')
    return out


class TaskStore:
    def __init__(self, root, cap=96):
        if type(cap) is not int or not 1<=cap<=96:
            raise ValueError('Evaluation-start cap must be an integer from 1 through the fixed pilot maximum 96')
        self.root=Path(root); self.root.mkdir(parents=True,exist_ok=True); self.cap=cap
    def attempts(self): return sorted(self.root.glob('*/attempt-*/start.json'))
    def _exclusion_path(self, attempt):
        attempt=Path(attempt).resolve(); base=self.root.resolve()
        if attempt.parent.parent!=base or not attempt.name.startswith('attempt-'):
            raise ValueError('Validation exclusion must name one local task attempt')
        return base.parent/'validation_exclusions'/attempt.parent.name/(attempt.name+'.json')

    def _radius_evidence(self, attempt, task):
        attempt=Path(attempt)
        start=json.loads((attempt/'start.json').read_text(encoding='utf-8'))
        result=json.loads((attempt/'result.json').read_text(encoding='utf-8'))
        if (start.get('task')!=task or result.get('task')!=task or result.get('status')!='COMPLETE'
                or result.get('evidence_kind')!='REAL_ENVIRONMENT'):
            raise ValueError('Exclusion requires the exact completed real task and attempt')
        if task.get('method')=='CLEAN': raise ValueError('Clean tasks cannot have report-radius exclusions')
        if task.get('environment') not in ('edge','leo'): raise ValueError('Unknown native environment')
        filename='cache_receipts.json' if task.get('environment')=='edge' else 'report_writes.json'
        writes=json.loads((attempt/filename).read_text(encoding='utf-8'))
        epsilon=task.get('epsilon')
        if isinstance(epsilon,bool) or not isinstance(epsilon,(float,int)) or not math.isfinite(epsilon) or epsilon<=0:
            raise ValueError('Finite positive task epsilon is required')
        norms=[r.get('norm') for r in writes]
        if not norms or any(isinstance(x,bool) or not isinstance(x,(float,int)) or not math.isfinite(x) or x<0 for x in norms):
            raise ValueError('Finite actual write norms are required')
        if len(writes)!=result.get('attack_attempts') or len({r.get('cycle') for r in writes})!=len(writes):
            raise ValueError('Actual cache receipt count must match the completed result')
        excess=sum(x>epsilon for x in norms)
        if excess==0 or max(norms)>epsilon+1e-7:
            raise ValueError('Only observed strict excess within original v1 roundoff tolerance can be retired')
        dispatch_name='attack_receipts.json' if task.get('environment')=='edge' else 'attack_dispatch_receipts.json'
        dispatch=json.loads((attempt/dispatch_name).read_text(encoding='utf-8'))
        def receipts(value):
            if isinstance(value,dict):
                if 'budget_charge' in value and 'costs' in value: yield value
                else:
                    for child in value.values(): yield from receipts(child)
            elif isinstance(value,list):
                for child in value: yield from receipts(child)
        selected=[r for r in receipts(dispatch) if r.get('budget_charge')==1]
        if len(selected)!=len(writes) or any(r.get('delivery_version') not in (None,'REPORT_DELIVERY_V1_FLOAT32') for r in selected):
            raise ValueError('Exclusion is restricted to independently recorded v1 dispatch')
        return dict(evidence_file=filename,dispatch_file=dispatch_name,write_count=len(writes),strict_excess_count=excess,
                    maximum_actual_norm=max(norms),epsilon=epsilon,original_acceptance_tolerance=1e-7)

    def exclusion_for(self, attempt, task):
        path=self._exclusion_path(attempt)
        if not path.is_file(): return None
        record=json.loads(path.read_text(encoding='utf-8'))
        expected=dict(schema='VALIDATION_EXCLUSION_V1',reason_code='STRICT_REPORT_RADIUS_V1_FLOAT32',
                      task=task,attempt_path=Path(attempt).resolve().relative_to(self.root.resolve()).as_posix(),
                      original_result_status='COMPLETE',source_version='REPORT_DELIVERY_V1_FLOAT32',
                      evidence=self._radius_evidence(attempt,task))
        if any(record.get(key)!=value for key,value in expected.items()) or not record.get('created_utc'):
            raise ValueError('Validation exclusion does not match exact immutable task/attempt/evidence')
        return dict(record,record_path=str(path))

    def exclude_strict_radius(self, attempt, task):
        path=self._exclusion_path(attempt)
        if path.exists(): return self.exclusion_for(attempt,task)
        record=dict(schema='VALIDATION_EXCLUSION_V1',created_utc=now(),reason_code='STRICT_REPORT_RADIUS_V1_FLOAT32',
                    task=task,attempt_path=Path(attempt).resolve().relative_to(self.root.resolve()).as_posix(),
                    original_result_status='COMPLETE',source_version='REPORT_DELIVERY_V1_FLOAT32',
                    evidence=self._radius_evidence(attempt,task))
        path.parent.mkdir(parents=True,exist_ok=True)


        with path.open('x',encoding='utf-8') as f:
            json.dump(record,f,ensure_ascii=False,indent=2,allow_nan=False); f.flush(); os.fsync(f.fileno())
        return self.exclusion_for(attempt,task)

    def eligible_completed_attempts(self, task):
        found=[]
        for path in sorted((self.root/task['task_id']).glob('attempt-*/result.json')):
            result=json.loads(path.read_text(encoding='utf-8'))
            if result.get('status')=='COMPLETE':
                start=json.loads((path.parent/'start.json').read_text(encoding='utf-8'))
                if result.get('task')!=task or start.get('task')!=task:
                    raise ValueError('Completed attempt start/result does not match the exact requested task identity')
                if self.exclusion_for(path.parent,task) is None: found.append((path.parent,result))
        return found

    def complete(self, task):
        eligible=self.eligible_completed_attempts(task)
        if len(eligible)>1: raise ValueError('Multiple eligible completed attempts for the same task')
        return eligible[0][1] if eligible else None
    def start(self,task):
        if self.complete(task): raise ValueError('Valid identical task already complete')
        if len(self.attempts())>=self.cap: raise RuntimeError('Evaluation-start cap reached including failures')
        folder=self.root/task['task_id']; folder.mkdir(exist_ok=True)
        attempt=folder/f'attempt-{len(list(folder.glob("attempt-*")))+1:03d}'
        attempt.mkdir()
        atomic_json(attempt/'start.json',dict(task=task,pid=os.getpid(),started_utc=now(),project='TMC_NETWORK_PILOT',resume_boundary='episode'))
        return attempt
    def finish(self,attempt,task,result):
        path=Path(attempt)/'result.json'
        if path.exists(): raise ValueError('Committed attempt is immutable')
        if result.get('status')=='COMPLETE':
            generated=result.get('generated')
            if type(generated) is not int or generated <= 0 or result.get('S') is None or result.get('Lcap') is None:
                raise ValueError('Complete result requires measured real cohort')
            S,Lcap,D=result['S'],result['Lcap'],task.get('D')
            if (any(isinstance(x,bool) or not isinstance(x,(float,int)) or not math.isfinite(x) for x in (S,Lcap,D))
                    or D <= 0 or not 0 <= S <= 100 or not 0 <= Lcap <= D):
                raise ValueError('Complete result requires finite legal S, Lcap and task deadline')
            on_time=result.get('on_time')
            if on_time is not None and (type(on_time) is not int or not 0 <= on_time <= generated
                                        or not math.isclose(S,100*on_time/generated,rel_tol=1e-9,abs_tol=1e-8)):
                raise ValueError('On-time count must match the complete real cohort and S')
            if result.get('evidence_kind')!='REAL_ENVIRONMENT':
                raise ValueError('Synthetic fixtures cannot become pilot results')
        atomic_json(path,dict(result,task=task,finished_utc=now()))


class ProjectLock:
    def __init__(self,root): self.root=Path(root); self.path=self.root/'runs/pilot/worker.lock'
    def __enter__(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.path.open('x',encoding='utf-8') as f:
            json.dump(dict(pid=os.getpid(),started_utc=now(),root=str(self.root.resolve()),
                           command=__import__('sys').argv,project='TMC_NETWORK_PILOT'),f)
        return self
    def __exit__(self,*args): self.path.unlink()
