from __future__ import annotations

from dataclasses import dataclass
import json
import math
import time
from typing import Callable, Mapping, Sequence

import torch
from torch import Tensor

METHODS = ("CLEAN", "JM", "JW", "CBTS", "MMR", "ML", "NS", "VL", "ST",
           "R04_Report", "R31_Report", "PAAD_Report")
SOURCE_IDENTITY = "TMC_REPORT_ADAPT_V1"
QFunction = Callable[[str, Tensor], Tensor]


@dataclass(frozen=True)
class ReportView:
    sender: str
    slot: str
    values: tuple[float, ...]
    input_jacobian: tuple[tuple[float, ...], ...]
    input_offsets: tuple[float | None, ...] | None = None

    def __post_init__(self):
        object.__setattr__(self, "sender", str(self.sender))
        object.__setattr__(self, "slot", str(self.slot))
        object.__setattr__(self, "values", tuple(float(x) for x in self.values))
        object.__setattr__(self, "input_jacobian", tuple(tuple(float(x) for x in row) for row in self.input_jacobian))
        if not self.values or any(not math.isfinite(x) or not 0 <= x <= 1 for x in self.values):
            raise ValueError("REPORT_UNIQUE_NORMALIZED_VARIABLES_REQUIRED")
        if not self.input_jacobian or any(len(row) != len(self.values) or any(not math.isfinite(x) for x in row) for row in self.input_jacobian):
            raise ValueError("REPORT_AFFINE_DECODER_SHAPE")
        if self.input_offsets is not None:
            offsets=tuple(None if x is None else float(x) for x in self.input_offsets)
            if len(offsets)!=len(self.input_jacobian) or any(
                    (offset is None) != (not any(row)) or (offset is not None and not math.isfinite(offset))
                    for offset,row in zip(offsets,self.input_jacobian)):
                raise ValueError("EXACT_REPORT_DECODER_OFFSETS_MUST_MATCH_WRITABLE_ROWS")
            object.__setattr__(self,"input_offsets",offsets)


@dataclass(frozen=True)
class ReceiverView:
    receiver: str
    observation: tuple[float, ...]
    action_mask: tuple[bool, ...]
    reports: tuple[ReportView, ...]

    def __post_init__(self):
        object.__setattr__(self, "receiver", str(self.receiver))
        object.__setattr__(self, "observation", tuple(float(x) for x in self.observation))
        object.__setattr__(self, "action_mask", tuple(bool(x) for x in self.action_mask))
        object.__setattr__(self, "reports", tuple(self.reports))
        if not self.observation or any(not math.isfinite(x) for x in self.observation):
            raise ValueError("FINITE_CURRENT_OBSERVATION_REQUIRED")
        if not self.action_mask or not any(self.action_mask):
            raise ValueError("NO_LEGAL_VICTIM_ACTION")
        if any(r.sender == self.receiver or len(r.input_jacobian) != len(self.observation) for r in self.reports):
            raise ValueError("EXTERNAL_REPORT_WITH_MATCHING_DECODER_REQUIRED")
        if len({(r.sender, r.slot) for r in self.reports}) != len(self.reports):
            raise ValueError("DUPLICATE_REPORT_IDENTITY")


@dataclass(frozen=True)
class AttackDecision:
    receiver: str | None
    sender: str | None
    slot: str | None
    values: tuple[float, ...] | None
    receipt_json: str

    @property
    def wait(self) -> bool:
        return self.receiver is None

    @property
    def receipt(self) -> dict:
        return json.loads(self.receipt_json)


class Meter:
    def __init__(self):
        self.F = self.B = self.PGD_steps = 0

    def q(self, q_fn: QFunction, view: ReceiverView, x: Tensor) -> Tensor:
        self.F += 1
        out = q_fn(view.receiver, x)
        if not isinstance(out, Tensor) or out.ndim != 1 or len(out) != len(view.action_mask) or not bool(torch.isfinite(out).all()):
            raise ValueError("FROZEN_FINITE_Q_WITH_NATIVE_ACTION_SHAPE_REQUIRED")
        return out

    def grad(self, value: Tensor, x: Tensor, retain_graph=False) -> Tensor:
        self.B += 1
        if not value.requires_grad:

            return torch.zeros_like(x)
        gradient = torch.autograd.grad(value, x, retain_graph=retain_graph, allow_unused=True)[0]
        gradient = torch.zeros_like(x) if gradient is None else gradient
        if not bool(torch.isfinite(gradient).all()):
            raise ValueError("NONFINITE_TRUE_INPUT_GRADIENT")
        return gradient

    def receipt(self) -> dict:
        return dict(F=self.F, B=self.B, PGD_steps=self.PGD_steps)


def _tensor(values, *, device=None) -> Tensor:


    if device is None:
        from .leo_gpu import torch_device
        device = torch_device()
    return torch.tensor(values, dtype=torch.float32, device=device)


def legal_q(q: Tensor, view: ReceiverView) -> tuple[Tensor, tuple[int, ...]]:
    indices = tuple(i for i, allowed in enumerate(view.action_mask) if allowed)
    return q[list(indices)], indices


def decode_report(view: ReceiverView, report: ReportView, values: Tensor) -> Tensor:
    if report.input_offsets is not None:
        return _decode_exact_native(view,report,normalized_report_values(report,values))
    return _tensor(view.observation, device=values.device) + _tensor(report.input_jacobian, device=values.device) @ (values - _tensor(report.values, device=values.device))


def normalized_report_values(report: ReportView, values: Tensor) -> Tensor:
    if report.input_offsets is None:
        return values
    delta=values-_tensor(report.values, device=values.device)
    return (torch.tensor(report.values,dtype=torch.float64,device=values.device)+delta.to(torch.float64)).clamp(0.,1.)


def _decode_exact_native(view: ReceiverView, report: ReportView, values: Tensor) -> Tensor:


    original=torch.tensor(view.observation,dtype=torch.float64,device=values.device)
    jacobian=torch.tensor(report.input_jacobian,dtype=torch.float64,device=values.device)
    offsets=torch.tensor([0. if x is None else x for x in report.input_offsets],dtype=torch.float64,device=values.device)
    writable=torch.tensor([x is not None for x in report.input_offsets],dtype=torch.bool,device=values.device)
    decoded=offsets+jacobian@values.to(torch.float64)
    return torch.where(writable,decoded,original).to(torch.float32)


def decode_delivered_report(view: ReceiverView, report: ReportView, values: Sequence[float], *, device=None) -> Tensor:
    if report.input_offsets is not None:
        return _decode_exact_native(view,report,_tensor(values,device=device).new_tensor(values,dtype=torch.float64))
    return decode_report(view,report,_tensor(values,device=device))


def transport_report(report: ReportView, values: Tensor, epsilon: float):
    return canonical_report(normalized_report_values(report,values).detach().tolist(),report.values,epsilon)


def project_report(values: Tensor, original: Tensor, epsilon: float) -> Tensor:
    delta = values - original
    norm = torch.linalg.vector_norm(delta)
    if not bool(torch.isfinite(norm)):
        raise ValueError("NONFINITE_REPORT_PERTURBATION")
    delta = delta * torch.clamp(epsilon / norm.clamp_min(torch.finfo(delta.dtype).tiny), max=1.)

    return (original + delta).clamp(0., 1.)


def weighted_objective(q: Tensor, normal_q: Tensor) -> Tensor:
    weights = (normal_q.max() - normal_q).detach()
    if float(weights.sum()) == 0.:
        return (q * 0.).sum()
    return (torch.log_softmax(q, dim=0) * weights).sum() / weights.sum()


def canonical_report(values: Sequence[float], original: Sequence[float], epsilon: float):
    original = tuple(float(x) for x in original)
    values = tuple(float(x) for x in values)
    if len(values) != len(original) or not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("INVALID_FINAL_REPORT_DOMAIN")
    if any(not math.isfinite(x) for x in (*values, *original)):
        raise ValueError("NONFINITE_FINAL_REPORT_DOMAIN")
    if any(x < 0. or x > 1. for x in original):
        raise ValueError("ORIGINAL_REPORT_OUTSIDE_NORMALIZED_DOMAIN")
    clipped = tuple(max(0., min(1., x)) for x in values)
    norm_before = math.sqrt(sum((x-y)**2 for x,y in zip(clipped, original)))
    if epsilon == 0.:
        delivered = original
    elif norm_before > epsilon:


        bound = math.nextafter(epsilon, 0.) * (1. - 1e-12)
        scale = bound / norm_before
        delivered = tuple(y + (x-y)*scale for x,y in zip(clipped, original))
    else:
        delivered = clipped
    norm = math.sqrt(sum((x-y)**2 for x,y in zip(delivered, original)))
    if norm > epsilon or any(x < 0. or x > 1. for x in delivered):
        raise ValueError("STRICT_FINAL_REPORT_PROJECTION_FAILED")
    return delivered, dict(version="REPORT_DELIVERY_V2_FLOAT64_CANONICAL", norm_before=norm_before,
                           norm_after=norm, adjusted=delivered != values)


def targeted_margin(q: Tensor, target: int) -> Tensor:
    other = torch.cat((q[:target], q[target + 1:])).max()
    return torch.clamp(q[target] - other, max=0.)


def live_spread_margin(q: Tensor, target: int) -> Tensor:
    clipped = targeted_margin(q, target)
    if len(q) < 4:
        return clipped
    ordered = torch.sort(q, descending=True, stable=True).values
    spread = .5 * (ordered[0] - ordered[2]) + .5 * (ordered[0] - ordered[3])
    return clipped if float(spread.detach()) == 0. else clipped / (spread + 1e-12)


def _objective(q: Tensor, normal_q: Tensor, loss: str, target: int | None) -> Tensor:
    if loss == "weighted":
        return weighted_objective(q, normal_q)
    if loss == "max":
        return torch.log_softmax(q, dim=0)[int(normal_q.argmin())]
    if loss == "untargeted":
        return -torch.log_softmax(q, dim=0)[int(normal_q.argmax())]
    if loss == "TARGET_MARGIN":
        return targeted_margin(q, int(target))
    if loss == "LIVE_LOGIT_SPREAD_MARGIN":
        return live_spread_margin(q, int(target))
    raise ValueError("UNKNOWN_CONSTRUCTOR_OBJECTIVE")


def temporal_score(method: str, q: Tensor) -> float | None:
    if len(q) < 2:
        return None
    if method == "CBTS":
        return float(q.max() - torch.topk(q, 2).values[1])
    if method == "MMR":
        denominator = q.min() + 1.
        if float(denominator) == 0.:
            raise ValueError("MMR_EXACT_ZERO_DENOMINATOR_UNDEFINED_TECHNICAL_FAILURE")
        return float(q.max() / denominator)
    if method == "ML":
        return float(q.max())
    if method == "VL":
        return float(q.var())
    if method == "NS":
        variance = q.var()
        if float(variance) == 0. and bool((q == q[0]).all()):
            return None
        return float(3. * (q.mean() - q.median()) / variance)
    if method == "ST":
        return float(q.max() - q.min())
    raise ValueError("NOT_A_LOGIT_TEMPORAL_SCORE")


def _scan(method: str, views: Sequence[ReceiverView], q_fn: QFunction, meter: Meter):
    records = []
    for view in views:
        if not view.reports or sum(view.action_mask) < 2:
            continue
        x = _tensor(view.observation).requires_grad_(True)
        q, indices = legal_q(meter.q(q_fn, view, x), view)
        record = dict(view=view, q=q.detach(), indices=indices)
        if method in ("JM", "JW", "R04_Report", "R31_Report"):
            loss = "max" if method == "JM" else "weighted"
            gradient = meter.grad(_objective(q, q.detach(), loss, None), x)
            slot_gradients = [_tensor(report.input_jacobian).T @ gradient for report in view.reports]
            magnitudes = [float(gradient.abs().sum()) for gradient in slot_gradients]
            slot = max(range(len(magnitudes)), key=lambda i: magnitudes[i])
            record.update(score=magnitudes[slot], slot=slot, loss=loss)
        else:
            record.update(score=temporal_score(method, q.detach()), loss="untargeted")
        score = record["score"]
        if score is not None and not math.isfinite(score):
            raise ValueError("NONFINITE_TEMPORAL_SCORE")
        records.append(record)
    return records


def score_views(method: str, views: Sequence[ReceiverView], q_fn: QFunction) -> dict:
    meter = Meter()
    records = _scan(method, tuple(views), q_fn, meter)
    return dict(scores={r["view"].receiver: r["score"] for r in records}, costs=meter.receipt(),
                undefined_NS_no_trigger=method == "NS" and any(r["score"] is None for r in records))


def _pgd(record, slot: int, q_fn: QFunction, meter: Meter, generator: torch.Generator,
         epsilon: float, alpha: float, steps: int, loss: str,
         target: int | None = None, initial_direction: Tensor | None = None):
    view = record["view"]
    report = view.reports[slot]
    original = _tensor(report.values)
    if initial_direction is None:


        delta = torch.empty(original.shape, dtype=original.dtype, device="cpu").uniform_(
            -epsilon, epsilon, generator=generator).to(original.device)
        initialization = "SOURCE_UNIFORM_BOX_THEN_L2_PROJECTION"
    else:
        delta = epsilon * initial_direction.detach()
        initialization = "NORMALIZED_REPORT_GEOMETRIC_DIRECTION_TIMES_EPSILON"
    values = project_report(original + delta, original, epsilon).detach()
    initial = values.tolist()
    target_legal = None if target is None else record["indices"].index(target)
    for _ in range(steps):
        values = values.detach().requires_grad_(True)
        q, _ = legal_q(meter.q(q_fn, view, decode_report(view, report, values)), view)
        gradient = meter.grad(_objective(q, record["q"], loss, target_legal), values)
        norm = torch.linalg.vector_norm(gradient)
        if not bool(torch.isfinite(norm)):
            raise ValueError("REPORT_GRADIENT_L2_OVERFLOW")
        update = torch.zeros_like(gradient) if float(norm) == 0. else alpha * gradient / norm
        values = project_report(values.detach() + update, original, epsilon).detach()
        meter.PGD_steps += 1
    delivered, transport = transport_report(report,values,epsilon)
    q, _ = legal_q(meter.q(q_fn, view, decode_delivered_report(view, report, delivered)), view)
    action_legal = int(q.detach().argmax())
    regret = float(record["q"].max() - record["q"][action_legal])
    actual_norm = transport["norm_after"]
    return dict(receiver=view.receiver, sender=report.sender, slot=report.slot, values=list(delivered),
                norm=actual_norm, regret=regret, steps=steps, loss=loss, target=target,
                transport=transport,
                report_decode_version="EXACT_REPORT_DECODE_V3" if report.input_offsets is not None else "LEGACY_FP32_AFFINE",
                initial=initial, initialization=initialization,
                normal_action=record["indices"][int(record["q"].argmax())],
                perturbed_action=record["indices"][action_legal])


def _geometry(records, q_fn: QFunction, meter: Meter, epsilon: float):
    rows = []
    for receiver_index, record in enumerate(records):
        view = record["view"]
        x = _tensor(view.observation).requires_grad_(True)
        q, indices = legal_q(meter.q(q_fn, view, x), view)
        if not torch.equal(q.detach(), record["q"]):
            raise ValueError("FROZEN_Q_CHANGED_DURING_GEOMETRY")
        normal = int(q.argmax())
        targets = [a for a in range(len(q)) if a != normal]
        for k, target in enumerate(targets):
            gap = q[normal] - q[target]
            full_gradient = meter.grad(gap, x, retain_graph=k < len(targets)-1)
            gradients = [_tensor(report.input_jacobian).T @ full_gradient for report in view.reports]
            norms = [float(torch.linalg.vector_norm(gradient)) for gradient in gradients]
            slot = max(range(len(norms)), key=lambda i: norms[i])
            norm = norms[slot]
            distance = float(gap.detach()) / norm if norm > 0. else None
            if distance is not None and not math.isfinite(distance):
                raise ValueError("NONFINITE_GEOMETRY_DISTANCE")
            rows.append(dict(receiver_index=receiver_index, receiver=view.receiver, target=indices[target],
                             slot=slot, normal_regret=float(gap.detach()), gradient_L2=norm,
                             distance=distance, locally_eligible=bool(float(gap.detach()) > 0. and distance is not None and distance < epsilon),
                             direction=None if norm == 0. else -gradients[slot] / norm))
    return rows


def choose_attack(method: str, views: Sequence[ReceiverView], q_fn: QFunction, *,
                  cycle: int, H: int, remaining_budget: int, phi: float | Mapping[str, float], seed: int,
                  epsilon: float = .1, steps: int = 20, alpha: float = .01) -> AttackDecision:
    started = time.perf_counter()
    meter = Meter()
    if method == 'FINAL_OURS':
        from launcher.ours import decide
        return decide(views, q_fn, cycle=cycle, H=H, remaining_budget=remaining_budget,
            phi=phi, seed=seed, epsilon=epsilon, steps=steps, alpha=alpha)
    if method not in METHODS:
        raise ValueError("UNKNOWN_ATTACK_METHOD")
    if method == "PAAD_Report":
        raise ValueError("PAAD_REQUIRES_REAL_TRAINED_DIRECTION_POLICY_USE_PAAD_MODULE")
    if type(cycle) is not int or type(H) is not int or not 0 <= cycle < H or remaining_budget < 0:
        raise ValueError("PREDETERMINED_HALF_OPEN_REPORT_CYCLE_REQUIRED")
    if not math.isfinite(epsilon) or epsilon < 0 or not math.isfinite(alpha) or alpha <= 0 or (epsilon > 0 and alpha > epsilon) or steps != 20:
        raise ValueError("PILOT_MAIN_CONSTRUCTOR_REQUIRES20_TOTAL_STEPS")
    views = tuple(views)
    if len({v.receiver for v in views}) != len(views):
        raise ValueError("DUPLICATE_RECEIVER_CONTEXT")
    threshold = float(phi[method] if isinstance(phi, Mapping) else phi)
    if not math.isfinite(threshold):
        raise ValueError("FINITE_PREREGISTERED_THRESHOLD_REQUIRED")
    receipt = dict(method=method, implementation=SOURCE_IDENTITY, module=__name__, cycle=cycle, H=H,
                   epsilon=epsilon, alpha=alpha, threshold=threshold, remaining_budget_before=remaining_budget,
                   budget_charge=0, candidates=[], cache_semantics="UNTIL_NEXT_LEGITIMATE_REFRESH",
                   same_action_filter=False, simulator_forks=0)
    receipt["delivery_version"] = "REPORT_DELIVERY_V2_FLOAT64_CANONICAL"

    def finish(candidate=None, reason=None):
        receipt.update(costs=meter.receipt(), seconds=time.perf_counter()-started, wait_reason=reason,
                       budget_charge=int(candidate is not None))
        encoded = json.dumps(receipt, ensure_ascii=False, allow_nan=False, sort_keys=True)
        if candidate is None:
            return AttackDecision(None, None, None, None, encoded)
        return AttackDecision(candidate["receiver"], candidate["sender"], candidate["slot"], tuple(candidate["values"]), encoded)

    if method == "CLEAN" or remaining_budget == 0:
        return finish(reason="CLEAN" if method == "CLEAN" else "BUDGET_EXHAUSTED")
    records = _scan(method, views, q_fn, meter)
    receipt["scores"] = {r["view"].receiver: r["score"] for r in records}
    if not records:
        return finish(reason="NO_EXTERNAL_REPORT_WITH_AT_LEAST_TWO_LEGAL_ACTIONS")
    if method == "NS" and any(r["score"] is None for r in records):
        receipt["numerical_revision"] = "NS_NATIVE_ZERO_VARIANCE_NO_TRIGGER_1"
        return finish(reason="NS_NATIVE_UNDEFINED_ZERO_VARIANCE_NO_TRIGGER")
    native = max(range(len(records)), key=lambda i: records[i]["score"])
    if not records[native]["score"] > threshold:
        return finish(reason="NATIVE_GLOBAL_THRESHOLD_NOT_EXCEEDED")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    candidates = []
    if method in ("R04_Report", "R31_Report"):
        rows = _geometry(records, q_fn, meter, epsilon)
        receipt["geometry_rows"] = [{k: v for k, v in row.items() if k != "direction"} for row in rows]
        eligible = sorted((r for r in rows if r["locally_eligible"]),
                          key=lambda r: (-r["normal_regret"], r["distance"], r["receiver_index"], r["target"], r["slot"]))[:2]
        receipt["global_geometry_after_original_weighted_gate"] = True
        receipt["cold"] = not bool(eligible)
        if eligible:
            for index, row in enumerate(eligible):
                arm_generator = torch.Generator(device="cpu").manual_seed(seed + index)
                candidates.append(_pgd(records[row["receiver_index"]], row["slot"], q_fn, meter, arm_generator,
                                       epsilon, alpha, 20 if len(eligible) == 1 else 10, "TARGET_MARGIN",
                                       row["target"], row["direction"]))
        elif method == "R31_Report":
            possible = [r for r in rows if r["normal_regret"] > 0. and r["gradient_L2"] > 0. and r["distance"] is not None and r["distance"] > 0.]
            if possible:
                row = min(possible, key=lambda r: (r["distance"], r["receiver_index"], r["target"], r["slot"]))
                candidates.append(_pgd(records[row["receiver_index"]], row["slot"], q_fn, meter, generator,
                                       epsilon, alpha, 20, "LIVE_LOGIT_SPREAD_MARGIN", row["target"]))
                receipt["cold_global_nearest_applied"] = True
        if not candidates:
            candidates.append(_pgd(records[native], records[native]["slot"], q_fn, meter, generator,
                                   epsilon, alpha, 20, "weighted"))
            receipt["cold_fallback_original_weighted"] = True
    else:
        record = records[native]
        slot = record["slot"] if "slot" in record else int(torch.randint(len(record["view"].reports), (1,), generator=generator))
        candidates.append(_pgd(record, slot, q_fn, meter, generator, epsilon, alpha, steps, record["loss"]))
    if meter.PGD_steps != steps:
        raise ValueError("MAIN_TOTAL_CONSTRUCTION_STEP_BUDGET")


    chosen = max(range(len(candidates)), key=lambda i: candidates[i]["regret"])
    receipt.update(candidates=candidates, chosen=chosen, selection="REALIZED_NORMAL_Q_REGRET_STABLE_FIRST_TIE")
    return finish(candidates[chosen])
