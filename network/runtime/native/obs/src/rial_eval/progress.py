from collections import Counter
from pathlib import Path
import os
import math
import sys
import time
from .plan import configurations
from .storage import atomic, read, utc
from .processes import live_processes

SCHEMA='V12_PROGRESS_R1'
FAILURE_STATES={'FAILED','INTERRUPTED','INTERRUPTED_UNFLUSHED','INCOMPLETE'}


def initialize(run):
    run=Path(run);configs=configurations();byid={c['config_id']:c for c in configs}
    counts=Counter();failures=Counter()
    for p in (run/'results').glob('*.json'):
        r=read(p);t=r.get('task',{})
        if r.get('status')=='COMPLETE' and t.get('role')=='MAIN':
            cid=t.get('config_id')
            if cid not in byid:raise ValueError('PROGRESS_UNKNOWN_CONFIGURATION')
            counts[cid]+=1
    for cid,n in counts.items():
        if n>byid[cid]['episodes']:raise ValueError('PROGRESS_OVERCOUNT')
    for p in (run/'attempts').glob('*/*.json'):
        a=read(p)
        if a.get('status') in FAILURE_STATES:failures[a['status']]+=1
        elif a.get('status')=='RUNNING':
            result=run/'results'/(p.parent.name+'.json')
            if not result.is_file() or read(result).get('status')!='COMPLETE':
                failures['STALE_RUNNING_UNCOMMITTED']+=1
    token=str(time.time_ns())
    result=dict(schema=SCHEMA,generation=token,updated_utc=utc(),updated_epoch=time.time(),
                counts=dict(counts),failure_attempts=sum(failures.values()),
                planned=sum(c['episodes'] for c in configs),configurations=len(configs))
    atomic(run/'progress'/'INDEX.json',result)
    return result


class WorkerProgress:
    def __init__(self,run,alias,model,configs,pending):
        self.run=Path(run);self.path=self.run/'progress'/f'{alias}_{model}.json'
        index=read(self.run/'progress'/'INDEX.json')
        missing=Counter(t['config_id'] for t in pending)
        self.data=dict(schema=SCHEMA,generation=index['generation'],pid=os.getpid(),
                       environment=alias,model_id=model,phase='LOADING',current=None,
                       counts={c['config_id']:c['episodes']-missing[c['config_id']] for c in configs},
                       additional_failures=0)
        self._save()

    def _save(self):
        self.data.update(updated_epoch=time.time(),updated_utc=utc())
        atomic(self.path,self.data)

    def begin(self,task):
        self.data.update(phase='RUNNING',current=dict(config_id=task['config_id'],task_id=task['task_id'],
                         method=task['method'],q=task['q'],episode_number=task['episode_index']+1,
                         episodes=task['episodes'],horizon=task['horizon'],started_epoch=time.time()))
        self._save()

    def complete(self,task):
        self.data['counts'][task['config_id']]+=1
        self.data.update(current=None,phase='BETWEEN_EPISODES')
        self._save()

    def finish(self,phase):
        self.data['phase']=phase
        if phase=='ERROR':

            cur=self.data.get('current')
            if cur:
                p=self.run/'results'/(cur['task_id']+'.json')
                if p.is_file() and read(p).get('status')=='COMPLETE':
                    self.data['counts'][cur['config_id']]+=1;self.data['current']=None
                else:self.data['additional_failures']+=1
        self._save()


def _maybe(path,default):
    return read(path) if path.is_file() else default


def snapshot(run,now=None):
    run=Path(run);now=time.time() if now is None else now
    index=_maybe(run/'progress'/'INDEX.json',{})
    configs=configurations();counts=Counter(index.get('counts',{}))
    live=live_processes(run) if os.name=='posix' else []
    live_ids={r['pid'] for r in live};active=[]
    failure_count=index.get('failure_attempts',0)
    for p in sorted((run/'progress').glob('*.json')):
        if p.name=='INDEX.json':continue
        u=read(p)
        if u.get('generation')!=index.get('generation'):continue
        counts.update({k:v-counts[k] for k,v in u.get('counts',{}).items()})
        failure_count+=u.get('additional_failures',0)
        cur=u.get('current');alive=u['pid'] in live_ids
        if cur:
            current=dict(cur)


            aps=sorted((run/'attempts'/cur['task_id']).glob('attempt_*.json'))
            a=read(aps[-1]) if aps else {}
            committed=run/'results'/(cur['task_id']+'.json')
            if committed.is_file() and read(committed).get('status')=='COMPLETE':
                counts[cur['config_id']]+=1
                current['result_committed']=True
            current['completed']=counts[cur['config_id']]
            current['step']=a['last_complete_step']+1 if 'last_complete_step' in a else 0
            current['seconds']=max(0,now-cur['started_epoch']) if alive else a.get('elapsed_seconds')
            current['attempt_status']=a.get('status','PREPARING')
        else:current=None
        if alive and u.get('phase') not in ('FINISHED','STOPPED','ERROR'):
            active.append(dict(pid=u['pid'],environment=u['environment'],model_id=u['model_id'],
                               phase=u['phase'],current=current))
    state=_maybe(run/'STATE.json',{})
    state=state.get('status','NOT_STARTED')
    live_main=any(r.get('role') in ('worker','coordinator') for r in live)
    stop=(run/'STOP.json').is_file()
    if state=='RUNNING' and not live_main:state='PAUSED_NO_LIVE_PROCESS'
    if stop and live_main:state='STOPPING'
    if state=='NOT_STARTED' and any(r.get('role')=='smoke' for r in live):state='SMOKE_RUNNING'
    total=sum(counts.values())
    return dict(state=state,planned=97500,completed=total,percent=total/97500*100,
                completed_configurations=sum(counts[c['config_id']]==c['episodes'] for c in configs),
                configuration_count=len(configs),failure_attempts=failure_count,workers=active,
                pending=97500-total,index_present=bool(index),live_processes=len(live),
                no_snapshot_warning=not index and any((run/'results').glob('*.json')))


def _duration(value):
    if value is None:return '?'
    seconds=max(0,int(value));hours,seconds=divmod(seconds,3600);minutes,seconds=divmod(seconds,60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'


def render(s):
    labels={'NOT_STARTED':'未启动','RUNNING':'运行中','STOPPING':'正在停止',
            'SMOKE_RUNNING':'技术烟测中','PAUSED_NO_LIVE_PROCESS':'已暂停（进程不在）',
            'PAUSED_TECHNICAL_OR_USER':'已暂停','COMPLETE_FIXED_MANIFEST':'全部完成'}
    lines=[f"V12 / RIAL | {labels.get(s['state'],s['state'])} | 物理GPU1",
           f"总进度 {s['completed']:,}/{s['planned']:,} ({s['percent']:.2f}%) | "
           f"已完成配置 {s['completed_configurations']}/{s['configuration_count']} | "
           f"失败/中断尝试 {s['failure_attempts']}"]
    for i,w in enumerate(s['workers'],1):
        c=w['current'];prefix=f"W{i} PID={w['pid']} | {w['environment']} / {w['model_id']}"
        if c:
            q='—' if c['q'] is None else f"{c['q']:.1f}"
            phase='正在提交' if c.get('result_committed') else '当前回合'
            lines.append(f"{prefix} | {c['method']} q={q} | 已完成 {c['completed']}/{c['episodes']} | "
                         f"{phase} {c['episode_number']}/{c['episodes']} | 步 {c['step']}/{c['horizon']} | {_duration(c['seconds'])}")
        else:lines.append(prefix+' | '+('加载模型' if w['phase']=='LOADING' else '切换回合'))
    if not s['workers'] and s['state']=='RUNNING':lines.append('正在调度/初始化；尚无正在执行的回合。')
    if s.get('no_snapshot_warning'):lines.append('缺少监控索引；运行 status --json 核对完整结果。不要将本视图当作旧运行计数。')
    return '\n'.join(lines)


def monitor(run,interval=None):
    if interval is not None and (not math.isfinite(interval) or interval<1):raise ValueError('Refresh interval must be at least 1 second')
    try:
        while True:
            text=render(snapshot(run))
            if interval is not None and sys.stdout.isatty():
                print('\033[2J\033[H',end='')
            print(text,flush=True)
            if interval is None:return
            time.sleep(interval)
    except KeyboardInterrupt:

        print('\n监控已退出；实验继续运行。',flush=True)
