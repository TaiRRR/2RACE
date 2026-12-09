import json
import os
import sys
from .common import ROOT,atomic_json,now

class LaunchGuard:
    def __init__(self, root=None):
        from pathlib import Path
        self.root = Path(root) if root is not None else ROOT

    def __enter__(self):
        if sys.platform!='linux':raise RuntimeError('Native launch guard is Linux-only')
        import fcntl
        self.fcntl=fcntl
        path=self.root/'runs/start.guard';path.parent.mkdir(exist_ok=True)
        self.stream=path.open('a+',encoding='utf-8')
        try:fcntl.flock(self.stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError:
            self.stream.close();raise RuntimeError('Another start/resume/smoke transaction owns the launch guard')


        transaction=self.root/'provenance/patches/RTX3090_SERVER_R2_TMC_ORDER_FIX1/transaction.json'
        try:
            if transaction.exists():
                state=json.loads(transaction.read_text(encoding='utf-8'))
                if state.get('status')!='APPLIED_COMPLETE':
                    raise RuntimeError('FIX1_PATCH_INCOMPLETE: rerun apply_server_patch.py --root . --apply then --verify')
            fix2=self.root/'provenance/patches/RTX3090_SERVER_LEO_RUNTIME_FIX2/transaction.json'
            if fix2.exists() and json.loads(fix2.read_text(encoding='utf-8')).get('status')!='APPLIED_COMPLETE':
                raise RuntimeError('FIX2_PATCH_INCOMPLETE: resume the same FIX2 patch transaction before execution')
            fix3=self.root/'provenance/patches/RTX3090_SERVER_LEO_GPU_FIX3_R1/transaction.json'
            if fix3.exists() and json.loads(fix3.read_text(encoding='utf-8')).get('status')!='APPLIED_COMPLETE':
                raise RuntimeError('FIX3_PATCH_INCOMPLETE: resume the same apply_leo_gpu_patch.py transaction before execution')
            checkpoint_state=self.root/'provenance/patches/RTX3090_SERVER_LEO_GPU_FIX3_R1/checkpoint_readback_r1'
            if checkpoint_state.exists():
                checkpoint_transaction=checkpoint_state/'transaction.json'
                if (not checkpoint_transaction.is_file()
                        or json.loads(checkpoint_transaction.read_text(encoding='utf-8')).get('status')!='APPLIED_COMPLETE'):
                    raise RuntimeError('CHECKPOINT_READBACK_PATCH_INCOMPLETE: finish the same apply_checkpoint_patch.py transaction before execution')
            optimizer_state=checkpoint_state/'optimizer_readback_r3'
            if optimizer_state.exists() or optimizer_state.is_symlink():
                optimizer_transaction=optimizer_state/'transaction.json'
                if (optimizer_state.is_symlink() or optimizer_transaction.is_symlink()
                        or not optimizer_transaction.is_file()
                        or json.loads(optimizer_transaction.read_text(encoding='utf-8')).get('status')!='APPLIED_COMPLETE'):
                    raise RuntimeError('OPTIMIZER_READBACK_PATCH_INCOMPLETE: finish the same R3 source transaction before execution')
        except BaseException:
            fcntl.flock(self.stream.fileno(),fcntl.LOCK_UN);self.stream.close();raise
        self.stream.seek(0);previous=self.stream.read()
        if previous:
            atomic_json(self.root/'runs/launch_history'/(now().replace(':','-')+'.json'),
                dict(previous_owner_record=previous,recovered_kernel_lock=True))
        from .coordinator import process_identity
        self.stream.seek(0);self.stream.truncate()
        self.stream.write(json.dumps(dict(process_identity(os.getpid()),acquired_utc=now())))
        self.stream.flush();os.fsync(self.stream.fileno())
        return self
    def __exit__(self,*_):
        self.fcntl.flock(self.stream.fileno(),self.fcntl.LOCK_UN);self.stream.close()

