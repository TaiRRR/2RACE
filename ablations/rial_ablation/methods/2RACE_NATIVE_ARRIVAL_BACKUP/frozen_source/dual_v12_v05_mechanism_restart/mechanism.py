from contextlib import contextmanager
from contextvars import ContextVar
import importlib
import torch

R01='R01_COLD_EXPECTED_Q'
_COLD=ContextVar('restart_cold_objective',default=None)

def expected_regret(logits,normal_q):
    if logits.ndim!=2 or normal_q.shape!=logits.shape or logits.dtype!=torch.float32:
        raise ValueError('EXPECTED_Q_SHAPE_DTYPE')
    if not torch.isfinite(logits).all() or not torch.isfinite(normal_q).all():
        raise ValueError('EXPECTED_Q_NONFINITE')
    frozen=normal_q.detach();gap=frozen.max(dim=1,keepdim=True).values-frozen
    return (torch.softmax(logits,dim=1)*gap).sum(dim=1).mean()

@contextmanager
def cold_scope(meter):
    token=_COLD.set(meter)
    try:yield
    finally:_COLD.reset(token)

def install(system):
    from v05server.adapter import modules
    ms=modules(system)
    prefix='frozen_v12' if system=='OBS' else 'frozen_rial_v12'
    attack=importlib.import_module(prefix+'.attack')
    craft=importlib.import_module('perturbation_algs.PerturbCraftAlgs')
    if not hasattr(craft.PGD,'_restart_original_craft'):
        original=craft.PGD.craft_perturb
        craft.PGD._restart_original_craft=original
        def run_pgd(self,model_fn,perturbable_obs,*args,**kwargs):
            meter=_COLD.get()
            if meter is None:return original(self,model_fn,perturbable_obs,*args,**kwargs)
            if args or kwargs or self.loss_method!='weighted' or self.nb_iter!=20:
                raise ValueError('COLD_DISPATCH_CONTRACT')


            with torch.no_grad():fixed=model_fn(perturbable_obs).detach().clone()
            def objective(logits,_y):
                meter.add('cold_expected_Q_objective_calls')
                meter.add('cold_expected_Q_objective_coordinates',logits.numel())
                return expected_regret(logits,fixed)
            meter.add('cold_expected_Q_constructs')
            return craft.projected_gradient_descent(model_fn,perturbable_obs,self.eps,self.eps_iter,self.nb_iter,self.norm,
                y=fixed,targeted=False,loss_method='weighted',objective_fn=objective)
        craft.PGD.craft_perturb=run_pgd
    if not hasattr(attack,'_restart_pure_constructor'):
        pure=attack.constructor
        attack._restart_pure_constructor=pure
        def constructor(public,*args,**kwargs):
            if getattr(public,'active_algorithm',None)!=R01:return pure(public,*args,**kwargs)
            loss=args[6] if len(args)>6 else kwargs.get('loss')
            if loss=='weighted' and kwargs.get('target_override') is None:
                with cold_scope(public.meter):c=pure(public,*args,**kwargs)
                c['objective']='COLD_EXPECTED_NORMAL_Q_REGRET'
                return c
            if loss=='max' and kwargs.get('target_override') is not None:
                kwargs['objective']='TARGET_MARGIN'
            return pure(public,*args,**kwargs)
        attack.constructor=constructor
    return ms
