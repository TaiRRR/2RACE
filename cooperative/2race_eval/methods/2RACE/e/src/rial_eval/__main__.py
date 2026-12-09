import argparse,json,os
from pathlib import Path
from .storage import atomic,read
from .plan import PACKAGE

def main():
    p=argparse.ArgumentParser(description='Fixed V12 Table4-6; no training, no alpha/Holm gates')
    p.add_argument('--run',type=Path,default=Path(os.environ.get('RIAL5_BASE','./RIAL5_V12_T456_GPU1_20260930'))/'runs/main250')
    sub=p.add_subparsers(dest='command',required=True)
    for name in ['preflight','select-build','device-check','verify-install','smoke','manifest']:sub.add_parser(name)
    s=sub.add_parser('status',help='Compact read-only monitor; --json for full audit view')
    g=s.add_mutually_exclusive_group();g.add_argument('--watch',nargs='?',const=5.0,type=float,metavar='SECONDS');g.add_argument('--json',action='store_true',help='Full configuration/process JSON (slower)')
    for name in ['start','resume']:
        s=sub.add_parser(name);s.add_argument('--workers',type=int,default=1)
    s=sub.add_parser('worker');s.add_argument('--environment',required=True);s.add_argument('--model',required=True)
    s=sub.add_parser('stop');s.add_argument('--mode',choices=['graceful','interrupt','kill'],required=True);s.add_argument('--confirm')
    s=sub.add_parser('export');s.add_argument('--snapshot',action='store_true');s.add_argument('--include-steps',action='store_true');s.add_argument('--output',type=Path)
    a=p.parse_args();run=a.run.resolve()
    if a.command=='preflight':
        from .device import preflight
        print(json.dumps(preflight(run),indent=2))
    elif a.command=='select-build':
        from .device import select_build
        print(json.dumps(select_build(run),indent=2))
    elif a.command=='device-check':
        from .device import guard
        result=guard(run);atomic(run/'DEVICE_CHECK.json',result);print(json.dumps(result,indent=2))
    elif a.command=='verify-install':
        from .installation import verify
        print(json.dumps(verify(run),indent=2))
    elif a.command=='manifest':
        from .plan import freeze
        print(json.dumps(freeze(run),indent=2))
    elif a.command in ('start','resume'):
        from .coordinator import coordinate
        coordinate(run,a.workers,a.command=='resume')
    elif a.command=='worker':
        from .coordinator import worker
        worker(run,a.environment,a.model)
    elif a.command=='status':
        if a.json:
            from .coordinator import status
            print(json.dumps(status(run),indent=2))
        else:
            from .progress import monitor
            monitor(run,a.watch)
    elif a.command=='stop':
        from .processes import stop
        print(json.dumps(stop(run,a.mode,a.confirm),indent=2))
    elif a.command=='smoke':
        from .smoke import smoke
        smoke(run)
    elif a.command=='export':
        from .export import export
        out=a.output or run.parent.parent/'exports/V12_RIAL_TABLE4_6_ALL_RESULTS.xlsx'
        print(export(run,out,a.snapshot,a.include_steps))
if __name__=='__main__':main()
