import math, copy
from dataclasses import dataclass
import numpy as np
import torch
from suites.obs_rial.frozen.utils import MultiAgentSystem
from .runtime import *

@dataclass(frozen=True)
class Layout:
    width: int
    physical: int
    message: int
    members: int
    env_actions: int
    q_outputs: int
    horizon: int

    def mask(self, slot):
        assert isinstance(slot, int) and 0 <= slot < self.members
        m = np.zeros(self.width, dtype=bool)
        m[self.physical + slot * self.message:self.physical + (slot + 1) * self.message] = True
        return m

def check(base, point, layout, slot):
    if base.dtype != np.float32 or point.dtype != np.float32:
        raise ValueError('Actual float32 views required')
    if base.shape != (layout.width,) or point.shape != base.shape:
        raise ValueError('SHAPE')
    if not np.isfinite(base).all() or not np.isfinite(point).all():
        raise ValueError('NONFINITE')
    mask = layout.mask(slot)
    d = point.astype(np.float64) - base.astype(np.float64)
    if np.any(d[~mask] != 0):
        raise ValueError('PHYSICAL_OR_OTHER_SLOT_EDIT')
    return (math.hypot(*d), mask, d)

def resolve(base, raw, layout, slot):
    (norm, mask, d) = check(base, raw, layout, slot)
    if norm <= 1.0:
        return (raw.copy(), dict(status='UNCHANGED', raw_norm=norm, norm=norm, adjustments=0))
    if norm > 1.0 + 1e-06:
        return (None, dict(status='REJECTED_TOTAL_L2', raw_norm=norm, norm=None, adjustments=0))
    for count in range(1, 9):
        margin = min(0.5, 2.0 ** (count - 1) * np.finfo(np.float32).eps)
        point = base.copy()
        point[mask] = (base.astype(np.float64)[mask] + d[mask] * ((1.0 - margin) / norm)).astype(np.float32)
        (actual, _, _) = check(base, point, layout, slot)
        if actual <= 1.0:
            return (point, dict(status='FLOAT32_FEASIBLE', raw_norm=norm, norm=actual, adjustments=count))
    return (None, dict(status='REJECTED_NUMERIC', raw_norm=norm, norm=None, adjustments=8))

def q_vector(output):
    if not isinstance(output, torch.Tensor):
        raise TypeError('RIAL_FORWARD_MUST_RETURN_TENSOR')
    if output.ndim == 1:
        return output
    if output.ndim == 2 and output.shape[0] == 1:
        return output[0]
    raise ValueError('EXPECTED_SINGLE_MEMBER_Q_VECTOR')

def joint_index(action, layout):
    (e, m) = (int(action[0]), int(action[1]))
    if not (0 <= e < layout.env_actions and 0 <= m < 2 ** layout.message):
        raise ValueError('RIAL_ACTION_RANGE')
    j = m * layout.env_actions + e
    if not j < layout.q_outputs:
        raise ValueError('JOINT_RANGE')
    return j

def payload(action, layout):
    joint_index(action, layout)
    return (2 * np.asarray([int(i) for i in bin(int(action[1]))[2:].zfill(layout.message)]) - 1).astype(np.float32)

def response(actions, agents, layout):
    return dict(env_actions=[int(actions[a][0]) for a in agents], discrete_msg_index=[int(actions[a][1]) for a in agents], joint_index=[joint_index(actions[a], layout) for a in agents], payloads=[payload(actions[a], layout).tolist() for a in agents])

class PublicModel:

    def __init__(self, native, layout, agents, phis, revision, meter):
        self.native = native
        self.layout = layout
        self.agents = tuple(agents)
        self.phis = phis
        self.revision = revision
        self.meter = meter

    def normal(self, obs):
        values = []
        hook = self.native.Q_1.register_forward_hook(lambda mod, args, out: values.append(q_vector(out).detach().cpu().numpy().copy()))
        try:
            actions = MultiAgentSystem({a: self.native for a in self.agents}).get_action(obs)
        finally:
            hook.remove()
        assert len(values) == len(self.agents)
        return (actions, np.stack(values))

def frozen(public):
    assert public.parameter_versions == tuple((p._version for p in public.native.Q_1.parameters()))
    assert all((not p.requires_grad and p.grad is None for p in public.native.Q_1.parameters()))
