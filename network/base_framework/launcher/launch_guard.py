import json
import os
import sys
from .common import ROOT,atomic_json,now

class LaunchGuard:
    def __enter__(self):
        if sys.platform!='linux':raise RuntimeError('Native launch guard is Linux-only')
        import fcntl
        self.fcntl=fcntl
        path=ROOT/'runs/start.guard';path.parent.mkdir(exist_ok=True)
        self.stream=path.open('a+',encoding='utf-8')
        try:fcntl.flock(self.stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            self.stream.close();raise RuntimeError('Another start/resume/smoke transaction owns the launch guard')
        self.stream.seek(0);previous=self.stream.read()
        if previous:
            atomic_json(ROOT/'runs/launch_history'/(now().replace(':','-')+'.json'),
                dict(previous_owner_record=previous,recovered_kernel_lock=True))
        from .coordinator import process_identity
        self.stream.seek(0);self.stream.truncate()
        self.stream.write(json.dumps(dict(process_identity(os.getpid()),acquired_utc=now())))
        self.stream.flush();os.fsync(self.stream.fileno())
        return self
    def __exit__(self,*_):
        self.fcntl.flock(self.stream.fileno(),self.fcntl.LOCK_UN);self.stream.close()

