from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import tempfile
from datetime import datetime


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target',default=str(Path.home()/'2RACE_NETWORK_SUPPLEMENT_R1'))
    args=parser.parse_args()
    source=Path(__file__).resolve().parent
    target=Path(args.target).expanduser().resolve()
    target.mkdir(parents=True,exist_ok=True)
    if source==target:
        print('代码已位于目标目录：'+str(target))
        return 0
    run=target/'runs/2RACE_NETWORK_SUPPLEMENT_R1'
    run.mkdir(parents=True,exist_ok=True)
    fd=os.open(str(run/'worker.lock'),os.O_CREAT|os.O_RDWR,0o600)
    try:
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('当前补充任务正在运行；先执行 STOP.sh，待本回合提交后再覆盖代码。')
        files=json.loads((source/'PACKAGE_FILES.json').read_text(encoding='utf-8'))['files']
        stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        backup=target/'code_backups'/stamp
        changed=0
        for relative in files:
            rel=Path(relative)
            if rel.is_absolute() or '..' in rel.parts or rel.parts[0] in ('runs','checkpoints','results'):
                raise ValueError('Invalid package member: '+relative)
            src=source/rel;dst=target/rel
            data=src.read_bytes()
            if dst.is_file() and dst.read_bytes()==data:
                continue
            if dst.exists():
                old=backup/rel;old.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(dst,old)
            dst.parent.mkdir(parents=True,exist_ok=True)
            handle,temp=tempfile.mkstemp(prefix=dst.name+'.',suffix='.tmp',dir=dst.parent)
            try:
                with os.fdopen(handle,'wb') as stream:
                    stream.write(data);stream.flush();os.fsync(stream.fileno())
                os.replace(temp,dst)
            finally:
                if os.path.exists(temp):os.unlink(temp)
            if dst.suffix=='.sh':dst.chmod(0o755)
            changed+=1
        print('已安装完整运行代码：'+str(target))
        print('写入文件数：'+str(changed))
        print('启动命令：cd '+str(target)+' && bash START.sh')
        return 0
    finally:
        os.close(fd)


if __name__=='__main__':
    raise SystemExit(main())
