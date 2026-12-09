import numpy as np
import pytest
import torch
from suites.obs_rial.models import Meter,load_public,ROOT
from suites.obs_rial.runner import install

@pytest.mark.parametrize('system',['OBS','RIAL'])
def test_frozen_r31_cold_live_objective_and_method_scope(system):


    path=ROOT/'resources/obs_rial/local_staging/models'
    if not path.exists():path=ROOT/'resources/obs_rial/models'
    if not path.exists():pytest.skip('Local directed original-weight fixture not bundled; run offline_check with explicit model root')
    public=load_public(system,'Navigation','model_0',technical_cpu=True,model_root=path)
    outputs=public.source['layout']['q_outputs'];L=public.layout
    class LinearFixture(torch.nn.Module):
        def __init__(self):
            super().__init__();self.anchor=torch.nn.Parameter(torch.zeros(1),requires_grad=False)
        def forward(self,x):
            b=-torch.arange(outputs,dtype=x.dtype,device=x.device)*4
            w=torch.arange(outputs,dtype=x.dtype,device=x.device)*.001
            q=b+w*x[L.physical:].sum()+self.anchor*0
            return (q,x[:L.message]) if system=='OBS' else q
    public.native.Q_1=LinearFixture();public.parameter_versions=tuple(p._version for p in public.native.Q_1.parameters())
    public.meter=Meter();public.native.Q_1.register_forward_hook(public.meter.forward)
    public.phis=dict(weighted=-1.,max=-1.,st=-1.)
    public.active_algorithm='R31_COLD_LIVE_LOGIT_SPREAD_MARGIN'
    methods=install(system)['methods'];obs={a:np.zeros(L.width,dtype=np.float32) for a in public.agents}
    _,data=methods.execute(public,obs,dict(BASE=1101,ALT=1102,SELECTION=1103),'V12',t=0)
    assert data['trigger'] and len(data['candidates'])==1
    candidate=data['candidates'][0]
    note=candidate['suites.obs_rial.frozen.cold_live_logit_spread_margin']
    assert note['applied'] and note['objective_calls']==20 and note['gradient_checks']==20
    assert candidate['iterations']==20 and candidate['norm']<=1
    assert public.active_algorithm=='R31_COLD_LIVE_LOGIT_SPREAD_MARGIN'
    assert not hasattr(public,'_cold_live_logit_spread_enabled')
