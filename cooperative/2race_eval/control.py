from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parent
METHODS = {'2RACE':'2RACE_NATIVE_ARRIVAL_BACKUP'}
ALIASES = ('Nav','PP-O','PP-D','TJ-S','TJ-L')
TOTAL = 22500
RUN = ROOT/'runs'/'2RACE_OBS_RIAL_FORMAL250_R1'
REVISION = '2RACE_DIRECT_OBS_RIAL_R1'
LEGACY = Path(os.environ.get('BASELINE_ROOT', str(ROOT.parents[1]/'network'/'base_framework')))


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def atomic(p, value):
    p=Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    data=json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    fd,tmp=tempfile.mkstemp(prefix=p.name+'.',suffix='.tmp',dir=p.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,p)
        dfd=os.open(str(p.parent),os.O_RDONLY)
        try: os.fsync(dfd)
        finally: os.close(dfd)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def tasks():
    with gzip.open(ROOT/'data'/'obs_baseline_template.jsonl.gz','rt',encoding='utf-8') as f:
        templates=[json.loads(line) for line in f if line.strip()]
    out=[]
    for b in templates:
        for short,full in METHODS.items():
            x=dict(b)
            x.update(method=full,method_short=short,algorithm_id=full,native_method='V12',
                     baseline_task_id=b['task_id'],baseline_method=b['method'],
                     original_initial_id=b['initial_id'],source_release=REVISION,
                     task_id=f"{short}__{b['system']}__{b['alias']}__{b['model_id']}__q{b['q']}_e{b['episode_index']:03d}",
                     config_id=f"{short}__{b['system']}__{b['alias']}__{b['model_id']}__q{b['q']}",
                     role='SERVER_FORMAL_EVALUATION',dataset_role='REGISTERED_BASELINE250_REUSE')
            out.append(x)
    out.sort(key=lambda x:(ALIASES.index(x['alias']),x['system'],x['method_short'],x['model_id'],x['q'],x['episode_index']))
    if len(out)!=TOTAL or len({x['task_id'] for x in out})!=TOTAL:
        raise ValueError('Expected exactly 22500 unique OBS/RIAL tasks')
    return out


def group_key(t):
    return '|'.join([t['method_short'],t['system'],t['alias'],t['model_id']])


def validate_commit(r,t):
    if r.get('status')!='COMPLETE' or r.get('task')!=t or not r.get('physical_tail_complete'):
        raise ValueError('Invalid or mismatched saved result: '+t['task_id'])
    trace=RUN/r['trajectory']
    if not trace.is_file(): raise ValueError('Committed trajectory missing: '+str(trace))


def done_tasks(ts):
    done=set()
    for t in ts:
        p=RUN/'results'/(t['task_id']+'.json')
        if p.exists():
            validate_commit(read(p),t)
            done.add(t['task_id'])
    return done


def proc_identity(pid):
    try:
        p=Path('/proc')/str(pid)
        s=(p/'stat').read_text(); values=s[s.rfind(')')+2:].split()
        return {'pid':int(pid),'start_ticks':values[19], 'state':values[0],
                'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
    except (OSError,ValueError,IndexError): return None


def identity_live(r):
    if not isinstance(r,dict): return False
    now=proc_identity(r.get('pid',-1))
    return bool(now and now['state']!='Z' and all(now.get(k)==r.get(k) for k in ('pid','start_ticks','boot_id')))


def alive():
    p=RUN/'owner.json'
    r=read(p) if p.is_file() else {}
    return identity_live(r.get('coordinator')) or identity_live(r.get('child'))


def gpu_binding():
    result=subprocess.run(['nvidia-smi','--query-gpu=index,uuid,name','--format=csv,noheader'],
                          check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=15)
    rows=[x.split(',') for x in result.stdout.splitlines() if x.strip()]
    row=next((x for x in rows if x[0].strip()=='1'),None)
    if row is None: raise RuntimeError('Physical GPU1 is unavailable. No GPU0 or CPU fallback.')
    uuid=row[1].strip()
    inherited=os.environ.get('CUDA_VISIBLE_DEVICES')
    if inherited not in (None,'','1',uuid):
        raise RuntimeError('CUDA_VISIBLE_DEVICES conflicts with physical GPU1: '+inherited)
    return {'physical_index':1,'physical_uuid':uuid,'visible_devices':uuid,
            'process_device':'cuda:0','name':row[2].strip(),'recorded_utc':utc()}


def update_progress(**kw):
    p=RUN/'progress.json'
    old=read(p) if p.is_file() else {}
    old.update(kw,updated_utc=utc(),registered_total=TOTAL)
    atomic(p,old)


def coordinator(inherited_fd):

    lockfd=inherited_fd
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    def request_stop(*_): atomic(RUN/'STOP.json',{'requested_utc':utc(),'reason':'signal'})
    signal.signal(signal.SIGTERM,request_stop)
    try:
        ts=tasks(); done=done_tasks(ts)
        perbench=Counter(t['alias'] for t in ts if t['task_id'] in done)
        atomic(RUN/'owner.json',{'coordinator':proc_identity(os.getpid()),'child':None})
        update_progress(status='STARTING',completed=len(done),by_benchmark=dict(perbench),error=None)
        if len(done)==len(ts):
            export_results(ts)
            update_progress(status='OBS_RIAL_COMPLETE',current=None,
                            pending_applications={'FULL_EDGE':'ADAPTER_NOT_IMPLEMENTED','compact_LEO':'ADAPTER_NOT_IMPLEMENTED'})
            return 0
        binding=gpu_binding(); atomic(RUN/'device.json',binding)
        groups=defaultdict(list)
        for t in ts: groups[group_key(t)].append(t)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=binding['physical_uuid'],
                 OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                 CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH='')
        for key,group in groups.items():
            if (RUN/'STOP.json').exists():
                update_progress(status='STOPPED',current=None);return 0
            todo=[t for t in group if t['task_id'] not in done]
            if not todo:continue
            payload={'key':key,'tasks':group,'done_total':len(done),'done_ids':[t['task_id'] for t in group if t['task_id'] in done],
                     'by_benchmark':dict(perbench),'device':binding,'baseline_root':str(LEGACY)}
            gp=RUN/'groups'/(key.replace('|','__')+'.json');atomic(gp,payload)
            args=[sys.executable,'-B',str(ROOT/'worker.py'),'--group',str(gp)]
            started_utc=utc()
            child=subprocess.Popen(args,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,pass_fds=(lockfd,))
            atomic(RUN/'owner.json',{'coordinator':proc_identity(os.getpid()),'child':proc_identity(child.pid)})
            rc=child.wait()
            atomic(RUN/'owner.json',{'coordinator':proc_identity(os.getpid()),'child':None})
            for t in group:
                p=RUN/'results'/(t['task_id']+'.json')
                if p.is_file() and t['task_id'] not in done:
                    validate_commit(read(p),t);done.add(t['task_id']);perbench[t['alias']]+=1
            update_progress(completed=len(done),by_benchmark=dict(perbench))
            if rc:
                error=read(RUN/'last_error.json') if (RUN/'last_error.json').exists() else {}
                if error.get('group')!=key or error.get('utc','')<started_utc:
                    error={'message':f'worker exited {rc}; no new Python error receipt', 'group':key, 'exit_code':rc}
                update_progress(status='FAILED',error=error)
                return rc
        export_results(ts)
        status='OBS_RIAL_COMPLETE' if len(done)==TOTAL else 'STOPPED'
        update_progress(status=status,completed=len(done),current=None,
                        pending_applications={'FULL_EDGE':'ADAPTER_NOT_IMPLEMENTED','compact_LEO':'ADAPTER_NOT_IMPLEMENTED'})
        return 0
    except BaseException as e:
        traceback.print_exc()
        update_progress(status='FAILED',error={'type':type(e).__name__,'message':str(e)})
        return 2
    finally:

        try:os.close(lockfd)
        except OSError:pass


def start():
    RUN.mkdir(parents=True,exist_ok=True)
    fd=os.open(RUN/'worker.lock',os.O_CREAT|os.O_RDWR,0o600)
    try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd);print('原评价进程仍持有运行锁；仅接回监控，不重复启动。',flush=True);return
    try:
        if (RUN/'STOP.json').exists():
            history=RUN/'stop_history';history.mkdir(exist_ok=True)
            os.replace(RUN/'STOP.json',history/(str(time.time_ns())+'.json'))
        spec={'revision':REVISION,'methods':METHODS,'registered_total':TOTAL,
              'baseline_templates_sha256':digest(ROOT/'data'/'obs_baseline_template.jsonl.gz'),
              'scope':['OBS','RIAL'],'training':False,'edge_leo_implemented':False}
        p=RUN/'run.json'
        if p.exists() and read(p)!=spec:raise ValueError('Existing run binding differs; refusing overwrite')
        if not p.exists():atomic(p,spec)
        with (RUN/'launcher.log').open('ab',buffering=0) as log:
            child=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'_coordinator','--lock-fd',str(fd)],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True,pass_fds=(fd,))
        print(f'已启动/恢复 OBS/RIAL 两算法评价，协调器 PID={child.pid}；日志：{RUN/"launcher.log"}',flush=True)
    finally:os.close(fd)


def crop(text,width):
    import unicodedata
    used=0;out=[]
    for ch in text:
        w=2 if unicodedata.east_asian_width(ch) in ('F','W') else 1
        if used+w>width-1:break
        out.append(ch);used+=w
    return ''.join(out)


def monitor(once=False):
    tty=sys.stdout.isatty() and not once
    if tty:sys.stdout.write('\033[?1049h\033[?25l');sys.stdout.flush()
    try:
        while True:
            try:r=read(RUN/'progress.json') if (RUN/'progress.json').exists() else {}
            except (OSError,json.JSONDecodeError):r={}
            c=r.get('current') or {}; n=r.get('completed',0); status=r.get('status','尚未启动')
            live=alive()
            if status in ('RUNNING','STARTING') and not live:status='进程已退出／需恢复（以日志为准）'
            lines=[f'2RACE 正式评价｜{status}',
                   f"当前 benchmark：{c.get('alias','—')}｜系统：{c.get('system','—')}｜算法：{c.get('method_short','—')}",
                   f'OBS/RIAL 完成：{n}/{TOTAL}',
                   f"当前 benchmark 完成：{r.get('by_benchmark',{}).get(c.get('alias',''),0)}/9000" if c else '当前 benchmark：—',
                   f"当前配置：{r.get('config_done',0)}/250｜模型：{c.get('model_id','—')}｜q：{c.get('q','—')}",
                   f"当前回合步骤：{r.get('step',0)}/{c.get('horizon','—')}",
                   'FULL EDGE / compact LEO：适配未实现，本入口不启动、不冒充完成。']
            if r.get('error'):lines += ['错误：'+str(r['error'].get('message',r['error'])),'详情：'+str(RUN/'launcher.log')]
            width=shutil.get_terminal_size((120,25)).columns
            text='\n'.join(crop(x,width) for x in lines)+'\n'
            if tty:sys.stdout.write('\033[2J\033[H'+text);sys.stdout.flush()
            else:print(text,end='')
            if once or not tty:break
            time.sleep(5)
    except KeyboardInterrupt:pass
    finally:
        if tty:sys.stdout.write('\033[?25h\033[?1049l');sys.stdout.flush()


def export_results(ts=None):
    ts=tasks() if ts is None else ts
    dest=RUN/'exports';dest.mkdir(exist_ok=True)
    by_config=defaultdict(list);by_bin=defaultdict(list);rows=[]
    for t in ts:
        p=RUN/'results'/(t['task_id']+'.json')
        if not p.is_file():continue
        r=read(p); G=r['team_return'];A=r['attacked_step'];T=r['steps_count']
        b=next((v for lo,hi,v in ((1,3,.25),(3,5,.5),(5,7,.75)) if lo*T<8*A<hi*T),None)
        row={k:t[k] for k in ('task_id','method_short','method','system','alias','environment','model_id','q','episode_index','initial_id','random_seed','phi')}
        row.update(G=G,A=A,T=T,attack_rate=A/T,bin=b,nonzero_deliveries=r['nonzero_deliveries'],
                   action_changed=r['action_changed'],elapsed_seconds=r['elapsed_seconds'],
                   F=r['costs'].get('victim_F_calls'),B=r['costs'].get('victim_B_calls'),PGD=r['costs'].get('pgd_iterations'),
                   result_file=str(p.relative_to(RUN)))
        rows.append(row);by_config[(t['method_short'],t['system'],t['alias'],t['model_id'],t['q'])].append(G)
        if b is not None:by_bin[(t['method_short'],t['system'],t['alias'],b)].append(G)
    def csv_write(name,data,fields):
        p=dest/name;tmp=p.with_suffix('.tmp')
        with tmp.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data);f.flush();os.fsync(f.fileno())
        os.replace(tmp,p)
    fields=list(rows[0]) if rows else ['task_id','method_short','G','A','T']
    csv_write('EPISODES.csv',rows,fields)
    for name,groups,keys in [('BY_CONFIG.csv',by_config,['method','system','benchmark','model_id','q']),
                             ('BY_ATTACK_RATE.csv',by_bin,['method','system','benchmark','bin'])]:
        data=[]
        for key,values in sorted(groups.items()):
            d=dict(zip(keys,key));d.update(N=len(values),mean=statistics.mean(values),sample_sd=statistics.stdev(values) if len(values)>1 else None)
            data.append(d)
        csv_write(name,data,keys+['N','mean','sample_sd'])
    atomic(dest/'EXPORT_INFO.json',{'valid_rows':len(rows),'planned':TOTAL,'utc':utc(),'scope':'OBS_RIAL_ONLY',
           'baseline_win_comparison_performed':False,'format':'CSV; original scalar results retained'})
    print('导出目录：'+str(dest),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['start','monitor','stop','export','_coordinator'])
    p.add_argument('--once',action='store_true');p.add_argument('--lock-fd',type=int)
    a=p.parse_args()
    if a.command=='start':start();monitor(a.once)
    elif a.command=='monitor':monitor(a.once)
    elif a.command=='stop':
        if not RUN.is_dir():
            print('尚未启动，无需停止。');return 0
        atomic(RUN/'STOP.json',{'requested_utc':utc(),'reason':'user_boundary_stop'})
        print('已请求在当前回合提交后停止；未强杀进程。')
    elif a.command=='export':export_results()
    else:return coordinator(a.lock_fd)
    return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as e:print(f'{type(e).__name__}: {e}',file=sys.stderr);raise SystemExit(2)
