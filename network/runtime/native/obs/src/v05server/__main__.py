import argparse,json,sys,traceback
from pathlib import Path
from .contract import DEFAULT_SOURCES,RUN_ID

def main():
 p=argparse.ArgumentParser(description='Frozen V05 server package. No search or training.')
 p.add_argument('--run',required=True,type=Path)
 sub=p.add_subparsers(dest='command',required=True)
 for name in ('integrity','preflight','select-build','verify-install','device-check','run','resume','status'):sub.add_parser(name)
 imp=sub.add_parser('import-sources');imp.add_argument('--obs',default=DEFAULT_SOURCES['OBS']);imp.add_argument('--rial',default=DEFAULT_SOURCES['RIAL'])
 s=sub.add_parser('smoke');s.add_argument('--technical-cpu',action='store_true',help='local validation only; never authorizes formal GPU execution')
 stop=sub.add_parser('stop');stop.add_argument('mode',choices=('graceful','interrupt','kill'));stop.add_argument('--confirm')
 ex=sub.add_parser('export');ex.add_argument('--output',type=Path);ex.add_argument('--snapshot',action='store_true')
 a=p.parse_args();run=a.run.resolve();run.mkdir(parents=True,exist_ok=True)
 if a.command=='integrity':
  from rial_eval.integrity import verify
  value=dict(status='PASS',files=len(verify()['files']))
 elif a.command in ('preflight','select-build','verify-install','device-check'):
  from . import device
  if a.command=='preflight':value=device.preflight(run)
  elif a.command=='select-build':value=device.select_build(run)
  elif a.command=='verify-install':value=device.install_check(run)
  else:
   from rial_eval.storage import atomic
   value=device.guard(run);atomic(run/'DEVICE_CHECK.json',value)
 elif a.command=='import-sources':
  from .sources import import_sources
  from .contract import freeze
  freeze(run);value=import_sources(run,a.obs,a.rial)
 elif a.command=='smoke':
  from .runner import smoke
  value=smoke(run,a.technical_cpu)
 elif a.command in ('run','resume'):
  from .runner import run_fixed
  value=run_fixed(run,a.command=='resume')
 elif a.command=='status':
  from .runner import status
  value=status(run)
 elif a.command=='stop':
  from .operations import stop
  value=stop(run,a.mode,a.confirm)
 else:
  from .export import export
  value=dict(workbook=export(run,a.output or run/'exports/Table1_6_COMPLETE.xlsx',a.snapshot))
 print(json.dumps(value,ensure_ascii=False,default=str))

if __name__=='__main__':main()
