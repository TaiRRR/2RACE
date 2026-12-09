import argparse
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[2]

def check(model_root):
    import numpy as np
    import torch
    from .models import load_public,set_q
    from .runner import install
    torch.set_num_threads(1)
    started=time.perf_counter();records=[];mechanisms=[]
    for entry in json.loads((ROOT/'manifests/OBS_MODELS.json').read_text(encoding='utf-8')):
        public=load_public(entry['system'],entry['environment'],entry['model_id'],technical_cpu=True,model_root=model_root)

        x=torch.linspace(-.125,.125,public.layout.width,dtype=torch.float32,requires_grad=True)
        y=public.native.Q_1(x);q=y[0] if isinstance(y,tuple) else y
        direction=torch.linspace(-1.,1.,len(q),dtype=torch.float32)
        gradient=torch.autograd.grad((q*direction).sum(),x)[0]
        assert torch.isfinite(q).all() and torch.isfinite(gradient).all()
        assert all(not p.requires_grad and p.grad is None for p in public.native.Q_1.parameters())
        records.append(dict(source_id=entry['source_id'],input_width=len(x),q_outputs=len(q),q=q.tolist(),
            vjp_l2=float(torch.linalg.vector_norm(gradient)),costs=dict(public.meter.counts),device='cpu',
            environment_factory_calls=0,optimizer_updates=0))
        if entry['alias']=='Nav' and entry['model_id']=='model_0':
            methods=install(entry['system'])['methods'];set_q(public,.2)
            original_phis=dict(public.phis)


            public.phis={k:-1. for k in original_phis}
            observations={a:np.linspace(-.125,.125,public.layout.width,dtype=np.float32) for a in public.agents}
            seeds=dict(BASE=1101,ALT=1102,SELECTION=1103)
            for method in ('R04_GLOBAL_GEOMETRY_SCOPE','R31_COLD_LIVE_LOGIT_SPREAD_MARGIN','R04_GLOBAL_GEOMETRY_SCOPE'):
                public.active_algorithm=method
                actions,data=methods.execute(public,observations,seeds,'V12',reference=False,t=0)
                assert data['trigger'] and sum(c['iterations'] for c in data['candidates'])==20
                assert all(c['norm'] is None or c['norm']<=1 for c in data['candidates'])
                assert public.active_algorithm==method
                mechanisms.append(dict(system=entry['system'],method=method,trigger=data['trigger'],
                    candidates=len(data['candidates']),iterations=sum(c['iterations'] for c in data['candidates']),
                    objectives=[c.get('objective') for c in data['candidates']],fixture_phi=-1.,native_episode=False))
            public.phis=original_phis
    return dict(status='OFFLINE_TRUSTED_WEIGHT_AND_KERNEL_CHECK_PASS',models=records,kernel_fixtures=mechanisms,
        elapsed_seconds=time.perf_counter()-started,physical_episodes=0,optimizer_updates=0,
        scope='One fixed CPU forward/VJP per original model; two-system R04/R31/R04 fixed-vector construction fixtures. No native initial state or GPU evidence.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=check(a.model_root);a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8');print(result['status'],len(result['models']))
