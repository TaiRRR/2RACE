import copy,importlib,time
import numpy as np
import torch

def need(x,message):
    if not x:raise ValueError(message)

class RawPath:
    def __init__(self,center,direction,model_fn,target,objective):
        from custom_cleverhans.utils import clip_eta
        need(center.dtype==direction.dtype==torch.float32 and center.shape==direction.shape,'RACE_FP32_INITIAL_SHAPE')
        self.center=center.detach().clone();self.z=self.center+clip_eta(direction.detach().clone(),2,1.)
        self.initial=self.z.detach().clone();self.model_fn=model_fn;self.target=target;self.objective=objective;self.total=0

    def advance(self,count,on_step=None):
        from custom_cleverhans.fast_gradient_method import fast_gradient_method
        from custom_cleverhans.utils import clip_eta
        need(type(count) is int and count>0 and self.total+count<=20,'RACE_POSITIVE_BOUNDED_INCREMENT')
        for _ in range(count):
            self.z=fast_gradient_method(self.model_fn,self.z,.1,2,y=self.target,targeted=True,loss_method='max',objective_fn=self.objective)
            self.z=self.center+clip_eta(self.z-self.center,2,1.)
            self.total+=1
            if on_step is not None:on_step(self.total,self.z)
        return self.z

def allocations(n):
    need(n in (3,4),'RACE_THREE_OR_FOUR_PATHS')
    return (2,4,20-2*n-8)

def actual_regret(q,normal,agents,c,system,L):
    ri=agents.index(c['receiver'])
    if system=='RIAL':
        from frozen_rial_v12.native import joint_index
        old=joint_index(normal[c['receiver']],L);new=joint_index(c['actions'][c['receiver']],L)
    else:old=int(normal[c['receiver']][0]);new=int(c['actions'][c['receiver']][0])
    return float(q[ri,old]-q[ri,new])

def stable_survivors(latest,cs,values,keep):
    order=sorted(latest,key=lambda k:(-values[latest[k]] if cs[latest[k]]['point'] is not None else float('inf'),k))
    return order[:keep]

def choose_endpoint(cs,values):
    legal=[i for i,c in enumerate(cs) if c['point'] is not None]
    return min(legal,key=lambda i:(-values[i],i)) if legal else 0

class NativePath:
    def __init__(self,system,public,obs,normal,q,request,direction,seed,path_id):
        from perturbation_algs.PerturbLocAlgs import RankedMessagePerturb
        from perturbation_algs.PerturbCraftAlgs import PGD
        from dual_target_margin import targeted_margin
        self.system=system;self.public=public;self.L=public.layout;self.obs=obs;self.normal=normal
        self.request=request;self.seed=seed;self.path_id=path_id;self.ri=request['receiver_index'];self.receiver=public.agents[self.ri]
        self.slot=request['slot'];self.target=request['target'];self.normal_q=q[self.ri].copy()
        self.native=importlib.import_module(('frozen_v12' if system=='OBS' else 'frozen_rial_v12')+'.native')
        self.base=np.asarray(obs[self.receiver],np.float32);self.x=torch.tensor(self.base,dtype=torch.float32,device=public.native.device)
        self.craft=RankedMessagePerturb(PGD(1.,norm=2,eps_iter=.1,nb_iter=20,loss_method='max'),self.L.members,self.L.physical,self.L.message,1)
        self.craft.target_messages=torch.tensor([self.slot]);self.lo=self.L.physical+self.slot*self.L.message;self.hi=self.lo+self.L.message
        def model_fn(z):return public.native.get_action_logits(self.craft.combine_function(self.x,z)).unsqueeze(0)
        self.path=RawPath(self.x[self.lo:self.hi].unsqueeze(0),direction,model_fn,
            torch.tensor([self.target],dtype=torch.long,device=public.native.device),targeted_margin)
        public.meter.add('pgd_construct_starts');public.meter.add('geometric_initializations')

    def advance(self,count,stage):
        from rial_eval.rng import IsolatedRNG
        public=self.public;start=self.path.total;frames=[];last_q=[]
        sink=getattr(public,'_staged_race_trace_sink',None)
        def capture(module,args,out):
            x=args[0];q=out[0] if isinstance(out,tuple) else out
            if not x.requires_grad:last_q.append(q.detach().cpu().numpy().copy());return
            if sink is None:return
            need(x.dtype==q.dtype==torch.float32 and x.shape==(self.L.width,) and q.ndim==1,'RACE_PAID_NATIVE_FRAME')
            row=dict(full_input=x.detach().cpu().numpy().copy(),message=x[self.lo:self.hi].detach().cpu().numpy().copy(),logits=q.detach().cpu().numpy().copy())
            frames.append(row)
            x.register_hook(lambda g:row.update(gradient=g[self.lo:self.hi].detach().cpu().numpy().copy()))
        hook=public.native.Q_1.register_forward_hook(capture)
        try:
            def paid(k,z):public.meter.add('pgd_iterations')
            with torch.enable_grad(),IsolatedRNG(self.seed).use():z=self.path.advance(count,paid)
            raw=self.craft.combine_function(self.x,z).detach().cpu().numpy().copy()
            point,legal=self.native.resolve(self.base,raw,self.L,self.slot);actions=copy.deepcopy(self.normal)
            if point is not None:actions[self.receiver]=public.native.get_action(point)
        finally:hook.remove()
        need(len(last_q)==int(point is not None),'RACE_EXACT_PAID_ENDPOINT_FORWARD')
        norm=0. if point is None else self.native.check(self.base,point,self.L,self.slot)[0]
        sig=self.native.response(actions,public.agents,self.L) if self.system=='RIAL' else self.native.response(actions,public.agents)
        kind='BASELINE_FALLBACK' if point is None else 'NONZERO_INPUT' if norm>0 else 'ZERO_INPUT'
        c=dict(slot=self.slot,point=point,raw=raw,actions=actions,signature=dict(response=sig,execution_type=kind),legal=legal,norm=norm,
            seed=self.seed,iterations=count,loss='max',objective='TARGET_MARGIN',initial=self.path.initial[0].detach().cpu().numpy().copy(),
            label_q=self.normal_q.copy(),target=self.target,receiver=self.receiver,normal_receiver_input=self.base.copy(),slot_selection=None,
            init_rule='GEOMETRIC_DIRECTION',staged_request_race=dict(path_id=self.path_id,stage=stage,begin_step=start,end_step=self.path.total,
                incremental_PGD=count,initialization_count=1,raw_continuation=True,final_native_q=None if not last_q else last_q[0]))
        public.meter.add('staged_race_endpoint_validations');public.meter.add('staged_race_valid_endpoint_F',int(point is not None))
        if sink is not None:sink.append(dict(path_id=self.path_id,stage=stage,begin_step=start,end_step=self.path.total,frames=frames,candidate=copy.deepcopy(c)))
        return c

def run(system,public,obs,normal,q,requests,directions,seeds):
    n=len(requests);blocks=allocations(n);cs=[];values=[];latest={};stages=[]
    paths=[NativePath(system,public,obs,normal,q,r,d,seeds['BASE' if i==0 else 'ALT'],i) for i,(r,d) in enumerate(zip(requests,directions))]
    active=list(range(n));start=time.perf_counter()
    for stage,count in enumerate(blocks):
        for path_id in active:
            c=paths[path_id].advance(count,stage);latest[path_id]=len(cs);cs.append(c)
            values.append(actual_regret(q,normal,public.agents,c,system,public.layout))
        keep=2 if stage==0 else 1
        survivors=stable_survivors({i:latest[i] for i in active},cs,values,keep)
        stages.append(dict(stage=stage,active=list(active),increment=count,latest_endpoint_indices={i:latest[i] for i in active},
            actual_normal_Q_regrets={i:values[latest[i]] for i in active},survivors=survivors))
        active=survivors
    need(sum(c['iterations'] for c in cs)==sum(p.path.total for p in paths)==20,'RACE_EXACT_TOTAL20')
    public.meter.add('pgd_constructs',n);public.meter.add('staged_race_paths',n);public.meter.add('staged_race_blocks',len(cs))
    chosen=choose_endpoint(cs,values);public.meter.add('staged_race_inclusive_seconds',time.perf_counter()-start)
    return cs,values,chosen,dict(stages=stages,path_steps=[p.path.total for p in paths],total_PGD=20,endpoint_count=len(cs),
        feedback='PAID_LEGAL_NATIVE_RESPONSE_ORIGINAL_NORMAL_Q_REGRET',unrun_response='NOT_MEASURED',unselected_G='NOT_MEASURED')
