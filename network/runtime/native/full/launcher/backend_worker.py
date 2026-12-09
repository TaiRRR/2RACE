import contextlib
import json
import os
import sys
import traceback
from pathlib import Path
from .common import ROOT

def main():
    if sys.platform=='linux':
        import ctypes,signal
        expected=int(os.environ['TMC_EXPECTED_COORDINATOR_PID'])
        if ctypes.CDLL(None).prctl(1,signal.SIGTERM,0,0,0)!=0 or os.getppid()!=expected:
            raise RuntimeError('Coordinator identity changed before native worker handshake')
    sys.path.insert(0,str(ROOT/'src'))
    transport=sys.stdout
    for line in sys.stdin:
        request=json.loads(line)
        if request.get('command')=='quit':break
        try:
            with contextlib.redirect_stdout(sys.stderr):
                task=request['task']
                os.environ['TMC_ACTIVE_ENVIRONMENT']=task.get('environment','')
                os.environ['TMC_ACTIVE_OURS_RELEASE']=task.get('ours_release_id','')
                from tmc_net.leo_step_progress import report as report_step
                report_step(task, request['attempt_dir'], 'task_start')
                if task.get('environment') == 'leo':
                    from tmc_net.leo_gpu import configure_torch
                    configure_torch()
                if task['suite']=='obs_rial':
                    from suites.obs_rial.runner import execute
                else:
                    from suites.tmc_compact.runner import execute
                result=execute(task,Path(request['run_root']),Path(request['attempt_dir']))
                report_step(task, request['attempt_dir'], 'task_complete')
            response={'ok':True,'result':result}
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            if request.get('task', {}).get('environment') == 'leo':
                from tmc_net.leo_step_progress import report as report_step
                report_step(request['task'], request['attempt_dir'], 'task_failed')
            response={'ok':False,'error':type(exc).__name__+': '+str(exc)}
        transport.write(json.dumps(response,allow_nan=False)+'\n');transport.flush()

if __name__=='__main__':main()
