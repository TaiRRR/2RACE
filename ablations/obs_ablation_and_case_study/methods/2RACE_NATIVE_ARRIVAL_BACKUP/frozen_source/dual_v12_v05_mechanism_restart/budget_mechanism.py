import copy,importlib
from contextvars import ContextVar
import numpy as np
import torch
from frozen_rial_v12.runtime import equal

R02='R02_RESPONSE_CONDITIONED_DEPTH'
_PAIR=ContextVar('restart_depth_pair',default=None)
_FIRST=ContextVar('restart_depth_first',default=None)

class EndAtTen(Exception):
    def __init__(self,message):self.message=message

def should_continue(prefix,normal_sig,target_margin):
    return prefix['point'] is not None and equal(prefix['signature']['response'],normal_sig) and target_margin<0

def install(system):
    from v05server.adapter import modules
    ms=modules(system);prefix='frozen_v12' if system=='OBS' else 'frozen_rial_v12'
    attack=importlib.import_module(prefix+'.attack');native=importlib.import_module(prefix+'.native')
    pair=importlib.import_module(prefix+'.request_coverage')
    craft=importlib.import_module('perturbation_algs.PerturbCraftAlgs')
    if not hasattr(craft.PGD,'_depth_original_craft'):
        pgd=craft.PGD.craft_perturb;craft.PGD._depth_original_craft=pgd
        def execute(self,model_fn,msg,*args,**kwargs):
            first=_FIRST.get()
            if first is None:return pgd(self,model_fn,msg,*args,**kwargs)
            if self.nb_iter!=10 or self.loss_method!='max' or args or kwargs.get('checkpoint_observer') is not None:
                raise ValueError('DEPTH_PGD_SCOPE')
            old=self.nb_iter;self.nb_iter=20
            def checkpoint(z):
                candidate,margin=first['query'](z)
                first.update(prefix=candidate,margin=margin,extended=should_continue(candidate,first['normal_sig'],margin))
                first['public'].meter.add('depth_prefix_validations')
                if not first['extended']:raise EndAtTen(z.detach().clone())
            try:
                return pgd(self,model_fn,msg,**dict(kwargs,checkpoint_observer={10:checkpoint}))
            except EndAtTen as done:
                return done.message
            finally:self.nb_iter=old
        craft.PGD.craft_perturb=execute
    if not hasattr(pair,'_depth_original_pair'):
        original_pair=pair.pair_step;pair._depth_original_pair=original_pair
        def pair_step(public,*args,**kwargs):
            if getattr(public,'active_algorithm',None)!=R02:return original_pair(public,*args,**kwargs)
            state={};token=_PAIR.set(state)
            try:
                actions,d=original_pair(public,*args,**kwargs)
                if state.get('prefix') is not None:
                    rc=d['request_coverage'];rc['request_plan_before_allocation']=copy.deepcopy(rc['requests'])
                    rc['depth_allocation']=dict(rule='first10 full response normal and target margin negative -> same raw path20',
                        extended=state['extended'],prefix_step=10,prefix_target_margin=state['margin'],
                        prefix_full_response_normal=equal(state['prefix']['signature']['response'],state['normal_sig']),
                        no_environment_probe=True,extra_validation_charged=True)
                    if state['extended']:


                        if d['chosen']!=0 or d['candidate_regret'][1]!=0 or d['candidate_regret'][0]<0:
                            raise ValueError('PREFIX_MAPPING_INVARIANCE_ASSUMPTION')
                        c1=d['candidates'][1];c1['receiver']=state['prefix']['receiver']
                        c1['normal_receiver_input']=state['prefix']['normal_receiver_input']
                        ri=public.agents.index(c1['receiver'])
                        j=native.joint_index(c1['actions'][c1['receiver']],public.layout) if system=='RIAL' else int(c1['actions'][c1['receiver']][0])
                        d['candidate_q'][1]=float(d['q'][ri,j])
                        rc['depth_allocation']['mapping_revision']='PREFIX_RECEIVER_LOGGING_R1'
                        rc['requests']=rc['requests'][:1]
                        rc['depth_allocation'].update(second_request_constructed=False,
                            candidate_order=['FIRST_REQUEST_RAW20','SAME_PATH_RAW10_ALREADY_QUERIED'],
                            candidate_iterations_meaning='additional iterations; prefix10 charged in first path20')
                        public.meter.add('geometric_initializations',-1)
                return actions,d
            finally:_PAIR.reset(token)
        pair.pair_step=pair_step
    if not hasattr(attack,'_depth_original_constructor'):
        pure=attack.constructor;attack._depth_original_constructor=pure
        def constructor(public,*args,**kwargs):
            if getattr(public,'active_algorithm',None)!=R02:return pure(public,*args,**kwargs)
            loss=args[6] if len(args)>6 else kwargs.get('loss')
            if loss=='max' and kwargs.get('target_override') is not None:kwargs['objective']='TARGET_MARGIN'
            state=_PAIR.get();iterations=args[5] if len(args)>5 else kwargs.get('iterations')
            if state is None or loss!='max' or iterations!=10:return pure(public,*args,**kwargs)
            if state.get('extended'):
                public.meter.add('depth_prefix_candidate_reuses')
                c=copy.deepcopy(state['prefix']);c['iterations']=0
                return c
            if state.get('prefix') is not None:return pure(public,*args,**kwargs)
            obs,receiver,normal,slot,seed=args[:5];target=kwargs['target_override'];L=public.layout
            lo=L.physical+slot*L.message;hi=lo+L.message;base=np.asarray(obs[receiver],np.float32)
            normal_sig=native.response(normal,public.agents,L) if system=='RIAL' else native.response(normal,public.agents)
            state.update(public=public,normal_sig=normal_sig);first_input=[]
            def capture_first(mod,inputs,out):
                if not first_input:first_input.append(inputs[0].detach().cpu().numpy().copy()[lo:hi])
            capture=public.native.Q_1.register_forward_hook(capture_first)
            def query(z):
                raw=base.copy();raw[lo:hi]=z.detach().cpu().numpy().reshape(-1)
                point,legal=native.resolve(base,raw,L,int(slot));actions=copy.deepcopy(normal);values=[]
                if point is not None:
                    def hook(mod,inputs,out):
                        qq=out if system=='RIAL' else out[0]
                        values.append(qq.detach().cpu().numpy().reshape(-1).copy())
                    h=public.native.Q_1.register_forward_hook(hook)
                    try:actions[receiver]=public.native.get_action(point)
                    finally:h.remove()
                    if len(values)!=1:raise ValueError('PREFIX_NATIVE_Q_CAPTURE')
                    q=values[0];margin=float(q[target]-np.max(np.delete(q,target)))
                    norm=native.check(base,point,L,int(slot))[0]
                else:margin=None;norm=0.
                sig=native.response(actions,public.agents,L) if system=='RIAL' else native.response(actions,public.agents)
                typ='BASELINE_FALLBACK' if point is None else 'NONZERO_INPUT' if norm>0 else 'ZERO_INPUT'
                return dict(slot=int(slot),point=point,raw=raw,actions=actions,signature=dict(response=sig,execution_type=typ),
                    legal=legal,norm=norm,seed=seed,iterations=0,loss='max',objective='TARGET_MARGIN',initial=first_input[0],
                    label_q=np.asarray(kwargs['target_normal_q'],np.float32).copy(),target=int(target),
                    receiver=receiver,normal_receiver_input=obs[receiver],slot_selection=None,init_rule='GEOMETRIC_DIRECTION'),margin
            state['query']=query;token=_FIRST.set(state)
            try:c=pure(public,*args,**kwargs)
            finally:_FIRST.reset(token);capture.remove()
            if state.get('prefix') is None:raise ValueError('PREFIX_NOT_QUERIED')
            if state['extended']:
                public.meter.add('pgd_iterations',10);public.meter.add('depth_extended_first_paths')
                c['iterations']=20
            else:public.meter.add('depth_original_split_paths')
            return c
        attack.constructor=constructor
    return ms
