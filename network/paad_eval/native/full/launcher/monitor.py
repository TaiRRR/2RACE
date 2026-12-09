import json
import sys
import time
from pathlib import Path
from .common import read_json

PHASES={'evaluate':'评价','train_victim':'victim 训练','train_attacker':'PAAD 训练',
        'validate_victim':'victim VAL','validate_attacker':'PAAD VAL','calibrate':'CALIB','technical':'技术检查'}
STATES={'COMPLETE':'已完成','STOPPED':'已温和停止','FAILED':'异常停止','NEEDS_REVIEW':'需要边界审查','RESOURCE_INCOMPLETE':'资源未齐',
        'INTERRUPTED':'运行中断','WAITING':'等待启动'}
TERMINAL=set(STATES)-{'WAITING'}

def lines(snapshot, details=False):
    if not snapshot:return ['尚未启动 / 等待进度']
    selected=snapshot.get('selected')
    if selected:
        suite='OBS/RIAL' if selected['suite']=='obs_rial' else 'TMC'
        out=[f"{suite} {PHASES.get(selected['phase'],selected['phase'])}：{selected['completed']}/{selected['total']} 回合"]
    else:out=['等待进度']
    current=snapshot.get('current')
    if current:out.append(f"当前 {current['label']}：{current['completed']}/{current['total']} 回合")
    state=snapshot.get('state')
    if state in STATES:out.append('状态：'+STATES[state])
    if details:return out+['详细快照：'+json.dumps(snapshot,ensure_ascii=False,sort_keys=True)]
    return out[:3]

class Reader:
    def __init__(self,path):self.path=Path(path);self.last=None;self.read_count=0
    def read(self):
        self.read_count+=1
        try:

            if self.path.stat().st_size > 128*1024:raise ValueError('Snapshot too large')
            value=read_json(self.path)
            if value.get('schema')!=2:raise ValueError('Snapshot schema')
            for p in value.get('phases',[]):
                if not 0<=p['completed']<=p['total']:raise ValueError('Counter bounds')
            if sys.platform=='linux' and value.get('state')=='RUNNING':
                owner=self.path.parent/'owner.json'
                if owner.is_file():
                    from .coordinator import same_process
                    if not same_process(read_json(owner)):value=dict(value,state='INTERRUPTED')
            self.last=value
        except (OSError,ValueError,KeyError,TypeError):pass
        return self.last

class Renderer:
    def __init__(self,stream):self.stream=stream;self.count=0
    def render(self,rows):
        if self.count:self.stream.write(f'\x1b[{self.count}A')
        n=max(len(rows),self.count)
        for i in range(n):
            self.stream.write('\r\x1b[2K'+(rows[i] if i<len(rows) else '')+'\n')
        self.count=n;self.stream.flush()

def watch(path, interval=None, details=False, as_json=False, stream=None, sleep=time.sleep, max_refresh=None):
    stream=stream or sys.stdout;reader=Reader(path);tty=stream.isatty()
    if interval is not None and interval<=0:raise ValueError('Watch interval must be positive')
    renderer=Renderer(stream);iterations=0
    try:
        if tty and interval and not as_json:stream.write('\x1b[?25l')
        while True:
            snapshot=reader.read();iterations+=1
            rows=lines(snapshot,details)
            if as_json:stream.write(json.dumps(snapshot or {'state':'WAITING'},ensure_ascii=False)+'\n');stream.flush()
            elif tty and interval:renderer.render(rows)
            else:stream.write('\n'.join(rows)+'\n');stream.flush()
            if not interval or not tty or (max_refresh and iterations>=max_refresh):break
            if snapshot and snapshot.get('state') in TERMINAL:break
            sleep(interval)
    except KeyboardInterrupt:

        pass
    finally:
        if tty and interval and not as_json:stream.write('\x1b[?25h');stream.flush()
    return reader.last
