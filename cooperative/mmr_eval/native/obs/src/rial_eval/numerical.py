from types import SimpleNamespace
import numpy as np
import torch
from perturbation_algs.TempoAlgs import Jacobian,WEIGHTED_SCAN_REVISION

def check_r3(device):
    rows=[];backwards=0
    cases=[('positive',[2.,1.]),('negative',[-16.,-17.]),('multi',[2.,1.,-.5]),
           ('near_tie',[2.,float(np.nextafter(np.float32(2),np.float32(0)))]),
           ('equal',[2.,2.]),('negative_equal',[-16.23614501953125]*8),('zero',[0.]*8)]
    for name,values in cases:
        grad=[]
        def logits(x):
            x.register_hook(lambda g:grad.append(g.detach().clone()))
            return x
        native=SimpleNamespace(device=torch.device(device),get_action_logits=logits)
        j=Jacobian(0,len(values),1,0.,'weighted')
        receiver=j.select_victim(SimpleNamespace(agent_assignments={'agent_0':native}),{'agent_0':values})
        backwards+=1
        q=torch.tensor(values,dtype=torch.float32,device=device,requires_grad=True)
        w=(q.max()-q).detach()
        if (w.sum()==0).item():
            assert torch.equal(grad[0],torch.zeros_like(grad[0])) and j.weighted_zero_weight_agents==['agent_0']
        else:
            loss=-torch.nn.functional.cross_entropy(q.repeat(len(q),1),torch.arange(len(q),device=device),weight=w)
            old=torch.autograd.grad(loss,q)[0];backwards+=1
            assert torch.equal(old,grad[0]) and not j.weighted_zero_weight_agents
        assert torch.isfinite(grad[0]).all()
        rows.append(dict(case=name,status='PASS',zero_weight=bool(j.weighted_zero_weight_agents),receiver=receiver))
    for values in ([float('nan'),1.],[float('inf'),1.]):
        grad=[]
        def logits(x):
            x.register_hook(lambda g:grad.append(g.detach().clone()));return x
        j=Jacobian(0,2,1,0.,'weighted')
        j.select_victim(SimpleNamespace(agent_assignments={'a':SimpleNamespace(device=torch.device(device),get_action_logits=logits)}),{'a':values})
        backwards+=1
        assert not j.weighted_zero_weight_agents and not torch.isfinite(grad[0]).all()
        rows.append(dict(case='nonfinite_is_not_suppressed',status='PASS'))
    return dict(status='PASS',numerical_revision=WEIGHTED_SCAN_REVISION,device=str(device),cases=rows,
                synthetic_backward_calls=backwards,victim_model_queries=0,PGD=0,environment_steps=0,
                scope='same R3 exact-zero branch and nondegenerate expression; finite checks, not IEEE proof')
