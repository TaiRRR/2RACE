import importlib
from pathlib import Path
from .contract import PACKAGE,ALGORITHM

def modules(system):
 prefix='v12eval' if system=='OBS' else 'rial_eval'
 ms={k:importlib.import_module(prefix+'.'+k) for k in ('models','methods','episode','storage','rng','raw')}
 ms['models'].PACKAGE=PACKAGE/'profiles'/system
 frozen='frozen_v12' if system=='OBS' else 'frozen_rial_v12'
 attack=importlib.import_module(frozen+'.attack')
 if not hasattr(attack,'_v05_original_constructor'):
  attack._v05_original_constructor=attack.constructor
  def construct(public,*args,**kwargs):
   if getattr(public,'active_algorithm',None)==ALGORITHM and kwargs.get('target_override') is not None:
    kwargs['objective']='TARGET_MARGIN'
   return attack._v05_original_constructor(public,*args,**kwargs)
  attack.constructor=construct
 if system=='OBS':
  from perturbation_algs.TempoAlgs import CriticalStateNegativeSkew,CriticalStateVarianceLogits,StratgicallyTimed
  ms['methods'].GATES.update(NS=CriticalStateNegativeSkew,VL=CriticalStateVarianceLogits,ST=StratgicallyTimed)
  if not hasattr(ms['models'],'_v05_set_q'):
   ms['models']._v05_set_q=ms['models'].set_q
   def set_q(public,q):
    values=ms['models']._v05_set_q(public,q)
    from .contract import phi
    for method in ('NS','VL','ST'):values[method]=phi('OBS',public.alias,public.model_id,method,q)
    public.phis=values
    return values
   ms['models'].set_q=set_q

   ms['episode'].set_q=set_q
 return ms

def load(system,env,mid,device,meter,technical_cpu=False):
 ms=modules(system);public,prototype=ms['models'].load(env,mid,device,meter,technical_cpu=technical_cpu)
 public.active_algorithm=ALGORITHM
 return ms,public,prototype
