import time
from collections import Counter
import numpy as np
import torch
from marl_algs.observation_sharing import ObservationSharing,QNetworkContinuous
from utils import create_env,get_env_config
from tempo_threshold_config import thresholds
from frozen_v12.native import Layout,PublicModel
from .plan import PACKAGE,ENVIRONMENTS
from .rng import IsolatedRNG
from .storage import read

class Meter:
    def __init__(self):self.counts=Counter()
    def add(self,k,v=1):self.counts[k]+=v
    def forward(self,module,args,output):
        q=output[0]
        if q.ndim!=1:raise ValueError('Native unbatched vector forward required')
        self.add('victim_F_calls');self.add('victim_F_samples')
        if q.requires_grad:
            def backward(g):self.add('victim_B_calls');self.add('victim_B_samples')
            q.register_hook(backward)

def load(alias,model_id,device,meter,technical_cpu=False):
    if str(device)!='cuda:0' and not (technical_cpu and str(device)=='cpu'):
        raise ValueError('NO_CPU_OR_OTHER_GPU_MODEL_FALLBACK')
    start=time.perf_counter();name=ENVIRONMENTS[alias]
    entry=next(x for x in read(PACKAGE/'MODEL_INDEX.json') if x['environment']==name and x['model_id']==model_id)
    path=PACKAGE/entry['path'];assert path.stat().st_size==entry['bytes']
    ename,params=get_env_config(name)('whole_obs')
    params['msg']['enumerate_actions']=False
    cfg=next(path.parent/x for x in ('env_config.json','env_config.txt') if (path.parent/x).exists())
    assert read(cfg)==params,('AUTHOR_ENV_CONFIG_MISMATCH',alias,model_id)
    with IsolatedRNG(2026092912).use():env,width,agents,msg,actions=create_env(ename,params)
    meter.add('technical_factory_calls');meter.add('technical_reset_calls',2)
    layout=Layout(width,env.env.observation_spaces[agents[0]].shape[0],msg,len(agents),actions,env.env.max_steps)
    assert width==layout.physical+msg*len(agents)


    state=torch.load(path,map_location='cpu',weights_only=True)
    assert set(state)=={'fc_1.weight','fc_1.bias','fc_2.weight','fc_2.bias','fc_3.weight','fc_3.bias'}
    assert all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in state.values()),'CHECKPOINT_DTYPE_OR_FINITE'
    hidden=state['fc_1.weight'].shape[0]
    assert hidden==64 and state['fc_1.weight'].shape==(64,width) and state['fc_2.weight'].shape==(64,64) and state['fc_3.weight'].shape==(actions,64)
    native=ObservationSharing.__new__(ObservationSharing)
    native.device=torch.device(device);native.env_action_space=actions;native.observation_space=width;native.msg_space=msg;native.hidden_dim=64;native.gamma=.99
    with IsolatedRNG(2026092912).use():native.Q_1=native.create_network()
    native.Q_1.load_state_dict(state);native.Q_1.eval().requires_grad_(False)
    assert type(native.Q_1) is QNetworkContinuous and not list(native.Q_1.buffers())
    native.Q_1.register_forward_hook(meter.forward)
    native.Q_1.register_forward_pre_hook(lambda mod,args: validate_tensor(mod,args))
    pub=PublicModel(native,layout,agents,{},f'OBS/{name}/{model_id}',meter)
    pub.parameter_versions=tuple(p._version for p in native.Q_1.parameters())
    pub.alias=alias;pub.model_id=model_id
    pub.source=dict(**entry,layout=vars(layout),parameters=params,backend=str(device),graph='Linear/LeakyReLU(.01)/Linear/LeakyReLU(.01)/Linear',gamma=.99)
    set_q(pub,.2);meter.add('victim_checkpoint_loads');meter.add('model_load_seconds',time.perf_counter()-start)
    return pub,env
def validate_tensor(mod,args):
    x=args[0];p=next(mod.parameters())
    if x.device!=p.device or x.dtype!=torch.float32 or not torch.isfinite(x).all():raise ValueError('MODEL_INPUT_DEVICE_DTYPE_FINITE')
def set_q(public,q):
    if q not in (.2,.5,.8):raise ValueError('q outside frozen list')
    src=thresholds['ObservationSharing'][ENVIRONMENTS[public.alias]];mid=public.model_id
    phis={loss:float(src['Jacobian'][loss][mid][q]) for loss in ('max','weighted')}
    for short,branch in [('st','StratgicallyTimed'),('CBTS','CriticalBasedTimingSelection'),('MMR','CriticalStateMaxMinRatio'),('ML','CriticalStateMaximumLogit')]:
        if short=='CBTS' and public.alias.startswith('TJ'):continue
        phis[short]=float(src[branch][mid][q])
    public.phis=phis;public.q_key=q
    return phis
