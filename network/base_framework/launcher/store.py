import os
import time
from collections import Counter
from pathlib import Path
from .common import atomic_json, read_json, now, inside

class Store:
    def __init__(self, run_root, tasks, fixture=False):
        self.root=Path(run_root);self.tasks={t['task_id']:t for t in tasks};self.fixture=fixture
        self.root.mkdir(parents=True, exist_ok=True)
        self.committed={};self.phase_done=Counter();self.config_done=Counter()
        self.phase_total=Counter((t['suite'],t['phase']) for t in tasks)
        self.config_total=Counter(t['config_id'] for t in tasks)

        for p in (self.root/'commits').glob('*.json'):
            receipt=read_json(p);tid=receipt['task_id']
            if tid not in self.tasks: raise RuntimeError('Commit outside frozen manifest: '+tid)
            result=read_json(inside(self.root,receipt['result']))
            if receipt.get('status')!='SUCCESS' or result.get('task_id')!=tid or result.get('status')!='SUCCESS':
                raise RuntimeError('Invalid committed result: '+tid)
            self.validate_identity(self.tasks[tid],result.get('task',{}))
            if result.get('fixture',False)!=fixture: raise RuntimeError('Fixture/production identity mismatch')
            if not fixture and not result.get('physical_episode_completed'):raise RuntimeError('Committed result lacks physical completion evidence')
            self._count(tid,receipt)

    @staticmethod
    def validate_identity(task,actual):
        if any(actual.get(k)!=v for k,v in task.items() if k not in ('device_binding','calibration_checkpoint')):
            raise RuntimeError('Committed scientific identity differs from frozen manifest')

    def recover_result(self,task):
        for directory in sorted((self.root/'attempts'/task['task_id']).glob('attempt_*'),reverse=True):
            path=directory/'result.json'
            if not path.exists():continue
            result=read_json(path)
            self.validate_identity(self.tasks[task['task_id']],result.get('task',{}))
            if result.get('status')!='SUCCESS' or result.get('fixture',False)!=self.fixture:continue
            self.commit(task,directory,result)
            return True
        return False

    def recovery_boundary(self,task):
        if not task['phase'].startswith('train_'):return None
        for directory in sorted((self.root/'attempts'/task['task_id']).glob('attempt_*'),reverse=True):
            path=directory/'backend_receipt.json'
            if path.exists():
                data=read_json(path)
                if data.get('task_id')==task['task_id'] and data.get('physical_episode_completed'):
                    return directory
        return None

    def _count(self,tid,receipt):
        if tid in self.committed:return
        self.committed[tid]=receipt;t=self.tasks[tid]
        self.phase_done[t['suite'],t['phase']]+=1;self.config_done[t['config_id']]+=1

    def snapshot(self,task=None,state='RUNNING',message=None):
        phases=[dict(suite=s,phase=p,completed=self.phase_done[s,p],total=n) for (s,p),n in self.phase_total.items()]
        selected=next((x for x in phases if task and x['suite']==task['suite'] and x['phase']==task['phase']),None)
        if selected is None:selected=next((x for x in phases if x['completed']<x['total']),phases[-1] if phases else None)
        value=dict(schema=2,run_id=self.root.name,updated_utc=now(),state=state,phases=phases,
            selected=selected,fixture=self.fixture,committed_unique=len(self.committed))
        if task:value['current']=dict(label=task['label'],config_id=task['config_id'],
            completed=self.config_done[task['config_id']],total=self.config_total[task['config_id']])
        if message:value['message']=message
        atomic_json(self.root/'progress.json',value)
        return value

    def begin(self,task):
        tid=task['task_id'];attempts=self.root/'attempts'/tid
        if tid in self.committed or (self.root/'commits'/f'{tid}.json').exists():
            raise RuntimeError('COMMITTED_IDENTITY_MUST_NOT_START_AGAIN; recover metadata')
        attempts.mkdir(parents=True,exist_ok=True)
        prior=sorted(attempts.glob('attempt_*'))

        for d in prior:
            p=d/'attempt.json';r=read_json(p)
            if r['status']=='RUNNING':
                r.update(status='INTERRUPTED',finished_utc=now(),wall_seconds=max(0,time.time()-r['started_epoch']))
                atomic_json(p,r)
        if len(prior)>=2: raise RuntimeError('RETRY_LIMIT_EXHAUSTED: '+tid)
        directory=attempts/f'attempt_{len(prior)+1:02d}';directory.mkdir()
        atomic_json(directory/'attempt.json',dict(task_id=tid,status='RUNNING',started_utc=now(),started_epoch=time.time(),
            random_seed=task['random_seed'],initial_id=task['initial_id'],fixture=self.fixture))
        self.snapshot(task)
        return directory

    def failure(self,task,directory,error):
        r=read_json(directory/'attempt.json')
        r.setdefault('failure_history',[]).append(dict(status=r.get('status'),error=str(error),recorded_utc=now()))
        r.update(status='FAILED',finished_utc=now(),wall_seconds=max(0,time.time()-r['started_epoch']),error=str(error))
        atomic_json(directory/'attempt.json',r)

    def commit(self,task,directory,payload):
        tid=task['task_id']
        if tid in self.committed:return False
        self.validate_identity(self.tasks[tid],task)
        if payload.get('status') not in (None,'SUCCESS','COMPLETE'):
            raise RuntimeError('Backend did not complete successfully')
        if not self.fixture and not payload.get('physical_episode_completed',False):
            raise RuntimeError('Missing backend physical completion evidence')
        result=dict(payload,task_id=tid,status='SUCCESS',fixture=self.fixture,task=task,committed_utc=now())
        atomic_json(directory/'result.json',result)
        receipt=dict(task_id=tid,status='SUCCESS',result=(directory/'result.json').relative_to(self.root).as_posix(),committed_utc=now())

        atomic_json(self.root/'commits'/f'{tid}.json',receipt)
        r=read_json(directory/'attempt.json');r.update(previous_status=r.get('status'),status='SUCCESS',finished_utc=now(),wall_seconds=max(0,time.time()-r['started_epoch']))
        atomic_json(directory/'attempt.json',r)
        self._count(tid,receipt);self.snapshot(task)
        return True
