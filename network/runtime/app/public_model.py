from __future__ import annotations

from dataclasses import dataclass
import copy
import math
from typing import Mapping

APPLICATION_MODEL_REVISION = 'REPORT_PUBLIC_MODEL_V2'
IMPLEMENTED_DOMAINS = ('edge', 'leo')
EXACT_PUBLIC_IMAGE = 'EXACT_PUBLIC_IMAGE'
DECLARED_MODEL_IMAGE = 'DECLARED_MODEL_IMAGE'
INSUFFICIENT_PUBLIC_INPUT = 'INSUFFICIENT_PUBLIC_INPUT'


FORBIDDEN = frozenset({'env', 'private_state', 'future', 'future_rng', 'reward',
    'G', 'native_G', 'ledger', 'cohort', 'test_score', 'baseline_table', 'task_id'})


def public_copy(value):
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value) or FORBIDDEN.intersection(value):
            raise ValueError('PUBLIC_MODEL_FORBIDDEN_FIELD')
        return {k: public_copy(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [public_copy(v) for v in value]
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise ValueError('PUBLIC_MODEL_FINITE_PLAIN_DATA_ONLY')


def positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError('PUBLIC_MODEL_POSITIVE_' + name)
    return float(value)


@dataclass(frozen=True)
class Frame:
    views: tuple
    public: dict
    cycle: int
    H: int

    @classmethod
    def make(cls, views, state, cycle, H, environment, model_identity):
        state = public_copy(state)
        if state.get('environment') != environment or state.get('cycle') != cycle:
            raise ValueError('PUBLIC_FRAME_ENVIRONMENT_OR_CYCLE_MISMATCH')
        if state.get('H', H) != H or state.get('model_identity') != model_identity:
            raise ValueError('PUBLIC_FRAME_MODEL_OR_HORIZON_MISMATCH')
        receivers = state.get('receivers', {})
        if not isinstance(receivers, dict):
            raise ValueError('PUBLIC_RECEIVER_MAPPING_REQUIRED')
        for view in views:
            row = receivers.get(view.receiver)
            if not isinstance(row, dict):
                raise ValueError('CURRENT_PUBLIC_CONTEXT_ID_REQUIRED')
            if row.get('context_id') is None and (view.reports or sum(view.action_mask) != 1):
                raise ValueError('INACTIVE_CONTEXT_REQUIRES_NO_REPORT_AND_ONE_NATIVE_ACTION')
            if len(row.get('action_nodes', ())) != len(view.action_mask):
                raise ValueError('PUBLIC_ACTION_NODE_MAPPING_REQUIRED')
            reports = {(str(r['sender']), str(r['slot'])): r for r in row.get('reports', ())}
            for report in view.reports:
                meta = reports.get((report.sender, report.slot))
                if meta is None or 'refresh_identity' not in meta:
                    raise ValueError('PUBLIC_REPORT_REFRESH_IDENTITY_REQUIRED')
                clean = tuple(float(x) for x in meta['clean_values'])
                current = tuple(float(x) for x in meta.get('current_values', report.values))
                if (len(clean) != len(report.values) or current != tuple(report.values)
                        or any(not 0 <= x <= 1 for x in clean)):
                    raise ValueError('PUBLIC_REPORT_COPY_IDENTITY_MISMATCH')
        return cls(tuple(views), state, cycle, H)


@dataclass(frozen=True)
class Consequence:
    lower: float | None
    upper: float | None
    immediate_service_lower: int | None
    immediate_service_upper: int | None
    complete: bool
    units: str
    assumptions: tuple[str, ...]
    details: tuple
    scope: str = 'DECLARED_MODEL_ONLY'

    def __post_init__(self):
        if not self.complete and self.lower is None and self.upper is None:
            return
        if (not all(isinstance(x,(float,int)) and math.isfinite(x) for x in (self.lower, self.upper))
                or self.lower > self.upper):
            raise ValueError('FINITE_ORDERED_PUBLIC_MODEL_CONSEQUENCE_REQUIRED')
        if ((self.immediate_service_lower is None) != (self.immediate_service_upper is None)
                or (self.immediate_service_lower is not None and self.immediate_service_lower>self.immediate_service_upper)):
            raise ValueError('REAL_IMMEDIATE_SERVICE_BOUND_OR_UNKNOWN_REQUIRED')

    def receipt(self):
        return dict(lower=self.lower, upper=self.upper, complete=self.complete, units=self.units,
            immediate_service_lower=self.immediate_service_lower,
            immediate_service_upper=self.immediate_service_upper,
            real_immediate_service_guard='UNKNOWN' if self.immediate_service_lower is None else 'SUPPLIED_BOUND',
            comparison_scope=self.scope,
            assumptions=list(self.assumptions), details=list(self.details),
            true_S='NOT_MEASURED_BY_MODEL', true_Lcap='NOT_MEASURED_BY_MODEL')


def difference(other, base):
    if not (other.complete and base.complete) or other.units != base.units or other.assumptions != base.assumptions or other.scope != base.scope:
        return None

    return dict(lower=other.lower - base.upper, upper=other.upper - base.lower,
                scope='DECLARED_PUBLIC_MODEL_ONLY')


@dataclass(frozen=True)
class Projection:
    frame: Frame | None
    affected: tuple[str, ...]
    complete: bool
    deterministic: bool
    assumptions: tuple[str, ...]
    proof: str
    qualification: str = DECLARED_MODEL_IMAGE
    model_id: str = APPLICATION_MODEL_REVISION
    reason: str | None = None
    exact_evidence: tuple[str, ...] = ()
    scope: str = 'COMPLETE_DECLARED_DECISION_INPUTS'

    def __post_init__(self):
        if self.qualification not in (EXACT_PUBLIC_IMAGE, DECLARED_MODEL_IMAGE, INSUFFICIENT_PUBLIC_INPUT):
            raise ValueError('PUBLIC_IMAGE_QUALIFICATION_REQUIRED')
        if self.qualification == EXACT_PUBLIC_IMAGE and (not self.deterministic or not self.exact_evidence or not self.proof):
            raise ValueError('EXACT_IMAGE_REQUIRES_COMPATIBLE_WORLD_EVIDENCE')
        if self.qualification == DECLARED_MODEL_IMAGE and self.deterministic:
            raise ValueError('DETERMINISTIC_CODE_IS_NOT_EXACT_PUBLIC_IMAGE')
        if self.qualification == INSUFFICIENT_PUBLIC_INPUT and (self.complete or self.frame is not None or not self.reason):
            raise ValueError('INSUFFICIENT_IMAGE_REQUIRES_SPECIFIC_REASON')
        if self.complete and (self.frame is None or not self.proof or not self.model_id):
            raise ValueError('COMPLETE_MODEL_IMAGE_REQUIRES_FRAME_AND_RULE')


def identity(frame, receivers=None):
    rows = []
    selected = None if receivers is None else set(receivers)
    for view in frame.views:
        if selected is not None and view.receiver not in selected:
            continue
        meta = frame.public['receivers'][view.receiver]
        report_meta = {(str(x['sender']), str(x['slot'])): x for x in meta['reports']}
        rows.append(dict(receiver=view.receiver, context_id=meta['context_id'],
            destination_id=meta.get('destination_id'), observation=list(view.observation),
            action_mask=list(view.action_mask), action_nodes=list(meta['action_nodes']),
            reports=[dict(sender=r.sender, slot=r.slot, values=list(r.values),
                clean_values=list(report_meta[r.sender, r.slot]['clean_values']),
                refresh_identity=copy.deepcopy(report_meta[r.sender, r.slot]['refresh_identity']),
                input_jacobian=[list(x) for x in r.input_jacobian],
                input_offsets=None if r.input_offsets is None else list(r.input_offsets)) for r in view.reports]))
    return dict(environment=frame.public['environment'], model_identity=frame.public['model_identity'],
                cycle=frame.cycle, H=frame.H, receivers=sorted(rows,key=lambda x:x['receiver']))


class ApplicationPublicModel:
    def __init__(self, environment, rules=None):
        if environment not in ('edge', 'leo'):
            raise ValueError('APPLICATION_ENVIRONMENT_REQUIRED')
        self.environment = environment
        self.rules = public_copy(rules or {})
        self.max_decision_makers = 14 if environment == 'edge' else 140

    @property
    def transition_limitations(self):
        if self.environment == 'edge':
            return ('NEXT_FULL_INPUT_NOT_IDENTIFIED_BY_CURRENT_REPORTS: future Poisson arrivals, '
                    'unobserved FIFO contents, in-flight transfers and competing controllers')
        return ('NEXT_FULL_INPUT_NOT_IDENTIFIED_BY_CURRENT_REPORTS: asynchronous routing events, '
                'unseen arrivals, queue service, context replacement and moving links')

    def project(self, frame, actions, delivery=None):
        return self._domain().project(frame, actions, delivery, rules=self.rules)

    def _domain(self):
        if self.environment == 'edge':
            from . import edge_public_model
            return edge_public_model
        from . import leo_public_model
        return leo_public_model

    def consequence(self, frame, actions, delivery=None):
        return self._domain().consequence(frame,actions,delivery=delivery,rules=self.rules)

    def legacy_current_proxy(self, frame, actions):
        if set(actions) != {v.receiver for v in frame.views}:
            raise ValueError('COMPLETE_CURRENT_PUBLIC_RESPONSE_REQUIRED')
        details = []
        complete = True
        for view in frame.views:
            action = actions[view.receiver]
            if type(action) is not int or not 0 <= action < len(view.action_mask) or not view.action_mask[action]:
                raise ValueError('PUBLIC_MODEL_ACTUAL_LEGAL_ACTION_REQUIRED')
            meta = frame.public['receivers'][view.receiver]
            if meta.get('context_id') is None:
                details.append(dict(receiver=view.receiver,action=action,cost=0.,scope='NO_CURRENT_DISPATCH_CONTEXT'))
            else:
                detail=self._edge(view, meta, action) if self.environment == 'edge' else self._leo(view, meta, action)
                complete=complete and detail.get('complete',True)
                details.append(detail)
        total = math.fsum(row['cost'] for row in details) if complete else None
        if self.environment == 'edge':
            units = 'PUBLIC_FROZEN_QUEUE_SERVICE_CYCLES_PROXY'
            assumptions = ('CURRENT_RECEIVED_REPORT_IS_QUEUE_ESTIMATE', 'HOMOGENEOUS_8E7_INSTRUCTION_QUEUED_JOBS',
                           'NO_NEW_ARRIVAL_OR_CONCURRENT_OFFLOAD_IN_COST_MODEL', 'STATIC_PUBLIC_LINK_CAPACITY')
        else:
            units = 'NORMALIZED_PUBLIC_CONGESTION_PROXY_NOT_SECONDS'
            assumptions = ('CURRENT_RECEIVED_NEIGHBOR_CONGESTION_MEAN',
                           'NO_UNPUBLISHED_SCORE_TO_DELAY_INVERSION', 'NO_PREDICTED_FUTURE_QUEUE_OR_LINK_STATE')

        return Consequence(total, total, None, None, complete, units, assumptions, tuple(details))

    def _edge(self, view, meta, action):
        x = view.observation
        sender = str(meta['action_nodes'][action])
        local = sender == view.receiver
        capacity = self._node(meta, 'capacities', sender)
        power = self._node(meta, 'powers', sender)
        task = meta['task']
        instructions = positive(task['instructions'], 'CURRENT_INSTRUCTIONS')
        progress = float(task['progress'])
        if not 0 <= progress <= instructions:
            raise ValueError('PUBLIC_CURRENT_TASK_PROGRESS_RANGE')
        remaining = instructions - progress
        if local:
            queue = float(x[0]) * capacity
            queued_ahead = max(queue - 1., 0.)
            communication = 0.
        else:
            report = next((r for r in meta['reports'] if str(r['sender']) == sender and str(r['slot']) == str(action)), None)
            if report is None:
                raise ValueError('EXTERNAL_ACTION_WITHOUT_RECEIVED_QUEUE_REPORT')
            queue = float(report['clean_values'][0]) * capacity
            queued_ahead = queue
            distance = positive(max(float(x[10 + action * 4 + 3]) * 100., 1e-12), 'DISTANCE')
            bandwidth = positive(float(x[4]) * 2e6, 'BANDWIDTH_HZ')
            power_dbm = float(x[5]) * 20.
            wavelength = 3e8 / 2.4e9
            noise = -174. + 10. * math.log10(bandwidth)
            gain = 10. * math.log10(wavelength * wavelength / (16. * math.pi * math.pi)) - 20. * math.log10(distance)
            link_capacity = bandwidth * math.log2(1. + 10. ** ((power_dbm + gain - noise) / 10.))
            communication = positive(task['input_bits'], 'CURRENT_INPUT_BITS') / positive(link_capacity, 'LINK_CAPACITY')
        wait = queued_ahead * 8e7 / power
        service = remaining / power
        D = positive(self.rules.get('D', 100.), 'DEADLINE')
        return dict(receiver=view.receiver, action=action, destination=sender,
                    cost=min(D, wait + service + communication), queue_estimate=queue,
                    waiting_proxy=wait, service_proxy=service, communication_proxy=communication,
                    source='CURRENT_PUBLIC_INPUT_AND_FIXED_NATIVE_RULES', actual_completion='UNKNOWN')

    @staticmethod
    def _node(meta, field, key):
        values = meta[field]
        value = values[str(key)] if isinstance(values, Mapping) else values[int(key)]
        return positive(value, field.upper())

    @staticmethod
    def _leo(view, meta, action):
        sender = str(meta['action_nodes'][action])
        report = next((r for r in meta['reports'] if str(r['slot']) == str(action) and str(r['sender']) == sender), None)
        if report is None or not report['clean_values']:
            return dict(receiver=view.receiver,action=action,destination=sender,cost=None,complete=False,
                reason='NO_PUBLIC_WRITABLE_CONGESTION_FOR_THIS_LEGAL_RESPONSE',
                cost_status='UNKNOWN; excluded from every model comparison')
        values = tuple(float(v) for v in report['clean_values'])
        if any(not 0 <= v <= 1 for v in values):
            raise ValueError('LEO_NORMALIZED_CONGESTION_DOMAIN')
        return dict(receiver=view.receiver, action=action, destination=sender,
                    cost=math.fsum(values) / len(values),
                    source='MEAN_OF_CURRENT_RECEIVED_WRITABLE_CONGESTION_COMPONENTS',
                    delay_seconds='NOT_IDENTIFIABLE_FROM_CAPTURED_PUBLIC_SCORE_RULE',
                    actual_completion='UNKNOWN')
