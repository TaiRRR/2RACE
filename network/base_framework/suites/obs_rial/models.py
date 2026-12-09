import ast
from collections import Counter
import importlib
import json
from pathlib import Path
import time
from types import SimpleNamespace,MethodType
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]


class Meter:
    def __init__(self):self.counts=Counter()
    def add(self,key,value=1):self.counts[key]+=value
    def forward(self,module,args,output):
        q=output[0] if isinstance(output,tuple) else output
        if q.ndim!=1 or not torch.isfinite(q).all():raise ValueError('Actual unbatched finite native Q required')
        self.add('victim_F_calls');self.add('victim_F_samples')
        self.last_model_input=args[0].detach();self.last_model_q=q.detach()
        if q.requires_grad:q.register_hook(lambda grad:self.backward(grad))
    def backward(self,grad):
        self.add('victim_B_calls');self.add('victim_B_samples')
    def validate(self,module,args):
        x=args[0];p=next(module.parameters())
        if x.device!=p.device or x.dtype!=torch.float32 or not torch.isfinite(x).all():raise ValueError('Actual model/input device, dtype or finiteness mismatch')


def definitions(system,root=ROOT):
    filename='observation_sharing.py' if system=='OBS' else 'RIAL.py'
    p=root/'resources/obs_rial/runtime/marl_algs'/filename
    tree=ast.parse(p.read_text(encoding='utf-8'))
    class_name='QNetworkContinuous' if system=='OBS' else 'QNetwork'
    native_name='ObservationSharing' if system=='OBS' else 'RIAL'
    q=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==class_name)
    native=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==native_name)
    methods=[n for n in native.body if isinstance(n,ast.FunctionDef) and n.name in ('get_action','get_action_logits')]
    if len(methods)!=2:raise ValueError('Expected original deterministic native inference methods')


    scope={'torch':torch,'nn':torch.nn,'F':torch.nn.functional,'np':np,'random':__import__('random')}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[q,*methods],type_ignores=[])),str(p),'exec'),scope)
    return scope[class_name],scope['get_action'],scope['get_action_logits']


def load_public(system,environment,model_id,*,root=ROOT,technical_cpu=False,model_root=None):
    started=time.perf_counter();root=Path(root)
    entries=json.loads((root/'manifests/OBS_MODELS.json').read_text(encoding='utf-8'))
    entry=next(m for m in entries if (m['system'],m['environment'],m['model_id'])==(system,environment,model_id))
    if technical_cpu:device=torch.device('cpu')
    else:
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('OBS_RIAL_REQUIRES_ONE_VERIFIED_VISIBLE_GPU_NO_CPU_FALLBACK')
        device=torch.device('cuda:0')
    path=Path(model_root)/entry['import_relative'] if model_root else root/entry['path']
    if path.stat().st_size!=entry['bytes']:raise ValueError('Indexed original weight bytes differ')
    state=torch.load(path,map_location='cpu',weights_only=True)
    expected={f'fc_{layer}.{kind}' for layer in (1,2,3) for kind in ('weight','bias')}
    if set(state)!=expected or any(v.dtype!=torch.float32 or not torch.isfinite(v).all() for v in state.values()):raise ValueError('Original finite FP32 state_dict required')
    L=entry['layout'];cls,action,logits=definitions(system,root)
    with torch.random.fork_rng(devices=[]):
        network=cls(L['env_actions'],L['width'],L['message'],64)
    network.load_state_dict(state,strict=True);network.to(device).eval().requires_grad_(False)
    native=SimpleNamespace(device=device,env_action_space=L['env_actions'],msg_space=L['message'],Q_1=network)
    native.get_action=MethodType(action,native);native.get_action_logits=MethodType(logits,native)
    module=importlib.import_module('suites.obs_rial.frozen.'+('frozen_v12' if system=='OBS' else 'frozen_rial_v12')+'.native')
    layout=module.Layout(**({k:v for k,v in L.items() if k not in ('env_actions','q_outputs')}|{'actions':L['env_actions']}) if system=='OBS' else L)
    agents=tuple(('agent_' if entry['alias'].startswith('TJ') else 'predator_')+str(i) for i in range(L['members']))
    meter=Meter();network.register_forward_hook(meter.forward);network.register_forward_pre_hook(meter.validate)
    public=module.PublicModel(native,layout,agents,{},entry['source_id'],meter)
    public.parameter_versions=tuple(p._version for p in network.parameters());public.source=entry
    public.alias=entry['alias'];public.model_id=model_id;public.system=system
    public.load_receipt=dict(seconds=time.perf_counter()-started,checkpoint_loads=1,device=str(device),weights_only=True,
        source=entry['source_id'],environment_factory_calls=0,optimizer_updates=0)
    return public


def set_q(public,q,root=ROOT):
    rows=json.loads((Path(root)/'manifests/OBS_CONFIGURATIONS.json').read_text(encoding='utf-8'))
    row=next(r for r in rows if (r['system'],r['environment'],r['model_id'],r['q'])==(public.system,public.source['environment'],public.model_id,q))
    public.phis=dict(row['phis']);public.q_key=q
    return row
