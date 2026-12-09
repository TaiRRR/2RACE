from __future__ import annotations

from collections import Counter
from dataclasses import replace
import copy
import json
import math
import time

from .public_model import (ApplicationPublicModel, Consequence, Frame, difference, identity,
    APPLICATION_MODEL_REVISION, EXACT_PUBLIC_IMAGE, DECLARED_MODEL_IMAGE, INSUFFICIENT_PUBLIC_INPUT)


METHODS = {
    '2RACE': ('2RACE_NATIVE_ARRIVAL_BACKUP', '2RACE_ReportPublicModel_V2'),
}


def _method(value):
    for key, names in METHODS.items():
        if value == key or value in names:
            return key
    raise ValueError('2RACE_APPLICATION_METHOD_REQUIRED')


def _plain(value):
    if hasattr(value, 'detach'):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    return value


def _sum_consequences(values):
    first = values[0]
    if any(v.units != first.units or v.assumptions != first.assumptions or v.scope != first.scope for v in values):
        return None
    return Consequence(math.fsum(v.lower for v in values), math.fsum(v.upper for v in values),
        first.immediate_service_lower, first.immediate_service_upper, all(v.complete for v in values),
        first.units, first.assumptions, tuple(d for v in values for d in v.details),scope=first.scope)


def _replay_frame(frame, expected):
    names=tuple(r['receiver'] for r in expected['identity']['receivers'])
    available={v.receiver:v for v in frame.views}
    if any(name not in available for name in names):
        return None
    current=Frame(tuple(available[name] for name in names),frame.public,frame.cycle,frame.H)
    return current if identity(current)==expected['identity'] else None


def _program_receipt(program):
    result={k:(v.receipt() if k=='cost' and v is not None else _plain(v))
            for k,v in program.items() if not k.startswith('_') and k!='branch'}
    result['branch']=[]
    for entry in program.get('branch',()):
        item={k:_plain(v) for k,v in entry.items() if k!='identity'}
        whole=entry['identity']
        item['identity_summary']={k:whole[k] for k in ('environment','model_identity','cycle','H')}
        item['identity_summary']['receivers']=[dict(receiver=r['receiver'],context_id=r['context_id'],
            destination_id=r['destination_id'],action_mask=r['action_mask'],action_nodes=r['action_nodes'],
            reports=[dict(sender=p['sender'],slot=p['slot'],refresh_identity=p['refresh_identity']) for p in r['reports']])
            for r in whole['receivers']]
        item['full_input_retention']='EXACT_IN_MEMORY_PENDING; COMPACT_PASSIVE_RECEIPT_NO_FULL_REPLAY_IMAGE'
        result['branch'].append(item)
    return result


def _selection_guard(other, base):
    if other.scope == base.scope == 'DECLARED_MODEL_ONLY':
        return True
    return (other.immediate_service_upper is not None and base.immediate_service_lower is not None
            and other.immediate_service_upper <= base.immediate_service_lower)


class ReportStrategy:
    def __init__(self, method, *, environment, model_identity, public_rules=None, public_model=None):
        self.method = _method(method)
        self.environment = environment
        self.model_identity = str(model_identity)
        if not self.model_identity:
            raise ValueError('EXPLICIT_FROZEN_MODEL_IDENTITY_REQUIRED')
        self.model = public_model or ApplicationPublicModel(environment, public_rules)
        self.reset()

    def reset(self):
        self.last_cycle = -1
        self.pending = None
        self._staged = None
        self._active_meter = None
        self._active_extra = Counter()
        self._costs = Counter()
        self.mechanism_counts = Counter()
        self._paid_queries = {}
        self.finished = False

    def snapshot_costs(self):
        costs = Counter(self._costs)
        if self._active_meter is not None:
            costs.update(self._active_meter.receipt())
            costs.update(self._active_extra)
        return dict(costs, F_scope='ENTERED_Q_FN_CALLS; a failed last call may not have returned',
                    B_scope='ENTERED_AUTOGRAD_CALLS', PGD_scope='COMPLETED_UPDATE_ITERATIONS')

    def summary(self):
        return dict(base_method=METHODS[self.method][0], adapter_revision=METHODS[self.method][1],
            environment=self.environment, mechanism_counts=dict(self.mechanism_counts), costs=self.snapshot_costs(),
            adaptation_status='PUBLIC_MODEL_IMPLEMENTED', application_model_revision=APPLICATION_MODEL_REVISION,
            future_transition_status='QUALIFIED_PER_INPUT; DECLARED_MODEL_IS_NOT_REAL_FUTURE',
            exact_transfer='EXACT_TRANSFER_NOT_ESTABLISHED', real_immediate_service_guard='UNKNOWN',
            zero_continuation_scope='FULL_INPUT_AND_GREEDY_MATCH_PREFERS_WAIT; ZERO_TRIGGER_NOT_ASSUMED',
            limitation=self.model.transition_limitations, native_validation='NOT_RUN_BY_BUILD',
            episode_finished=self.finished)

    def observe(self, cycle, decision, *, write_applied, public_after=None, terminated=False):
        if self._staged is None or cycle != self._staged['cycle'] or decision.receipt_json != self._staged['receipt']:
            raise ValueError('OBSERVE_REQUIRES_THE_UNIQUE_PROPOSED_DELIVERY')
        if bool(write_applied) != (not decision.wait):
            raise ValueError('WAIT_AND_ZERO_WRITE_ARE_NOT_INTERCHANGEABLE')
        self.pending = copy.deepcopy(self._staged['pending'])
        self.last_cycle = cycle
        self._staged = None
        self.mechanism_counts['actual_periods_observed'] += 1
        self.mechanism_counts['actual_writes'] += int(write_applied)
        self.mechanism_counts['actual_waits'] += int(not write_applied)
        if write_applied and decision.receipt.get('selected_norm') == 0:
            self.mechanism_counts['actual_zero_writes'] += 1
        if terminated:
            self.pending = None
            self._paid_queries.clear()
            self.finished = True

    def _query_key(self, receiver, x, mask):
        return (self.model_identity, str(receiver), tuple(bool(v) for v in mask), tuple(_plain(x)))

    def _reference(self, frame, q_fn, meter, core, *, limit, used, purpose='model_reference'):
        entries = []
        missing = 0
        for view in frame.views:
            x = core._tensor(view.observation)
            key = self._query_key(view.receiver, x, view.action_mask)
            entries.append((view, x, key))
            missing += int(key not in self._paid_queries)
        if used + missing > limit:
            return None, used, 'WHOLE_REQUIRED_QUERY_SLICE_EXCEEDS_FIXED_CAP'
        actions, values = {}, {}
        for view, x, key in entries:
            if key in self._paid_queries:
                q = core._tensor(self._paid_queries[key])
                self._active_extra['reference_cache_hits' if purpose=='model_reference' else purpose+'_cache_hits'] += 1
            else:
                import torch
                with torch.no_grad():
                    q = meter.q(getattr(q_fn,'raw',q_fn), view, x)
                self._active_extra[purpose+'_F'] += 1
                used += 1
                self._paid_queries[key] = _plain(q)
            legal, indices = core.legal_q(q, view)
            actions[view.receiver] = indices[int(legal.argmax())]
            values[view.receiver] = _plain(q)
        return dict(actions=actions, Q=values), used, None

    def _project(self, frame, actions, delivery, *, deterministic):
        self._active_extra['model_projection_calls']+=1
        began=time.perf_counter()
        try:projected = self.model.project(frame, actions, delivery)
        finally:self._active_extra['public_model_seconds']+=time.perf_counter()-began
        if projected is None:
            self.mechanism_counts['projection_INSUFFICIENT_PUBLIC_INPUT']+=1
            return None, self.model.transition_limitations
        self.mechanism_counts['projection_'+projected.qualification]+=1
        if projected.qualification == INSUFFICIENT_PUBLIC_INPUT:
            self.mechanism_counts['unknown_reason:'+projected.reason]+=1
            return None, projected.reason
        if projected.frame is None:
            return None,'NO_COMPLETE_MODEL_FRAME'
        names = tuple(v.receiver for v in projected.frame.views)
        if (not projected.complete or set(projected.affected) != set(names)
                or len(names) != len(set(names)) or len(names) > self.model.max_decision_makers
                or projected.frame.cycle != frame.cycle + 1 or projected.frame.H != frame.H
                or projected.frame.public.get('model_identity') != self.model_identity):
            return None, 'INCOMPLETE_PUBLIC_NEXT_INPUT_OR_AFFECTED_DECISION_SET'
        if deterministic and projected.qualification != EXACT_PUBLIC_IMAGE:
            return None, 'DECLARED_MODEL_NOT_ELIGIBLE_FOR_ORIGINAL_EXACT_BRANCH'
        if projected.qualification == EXACT_PUBLIC_IMAGE and not projected.exact_evidence:
            return None,'EXACT_IMAGE_EVIDENCE_MISSING'
        if not projected.proof:
            return None, 'NEXT_INPUT_RULE_OR_PROOF_NOT_DECLARED'
        return projected, None

    def _consequence(self,frame,actions,delivery=None):
        self._active_extra['model_consequence_calls']+=1
        began=time.perf_counter()
        try:return self.model.consequence(frame,actions,delivery=delivery)
        finally:self._active_extra['public_model_seconds']+=time.perf_counter()-began

    def _program(self, frame, actions, candidate, q_fn, meter, core, *, horizon, used, limit, deterministic=False):
        costs = [self._consequence(frame, actions, candidate)]
        branch, current = [], frame
        def result(complete, reason=None):
            total=_sum_consequences(costs)
            return dict(complete=bool(complete and total is not None and total.complete),reason=reason,
                branch=branch,cost=total,_cost_prefixes=list(costs),
                qualification=EXACT_PUBLIC_IMAGE if branch and all(b['qualification']==EXACT_PUBLIC_IMAGE for b in branch) else DECLARED_MODEL_IMAGE,
                scope='FINITE_PUBLIC_PREFIX_MODEL; UNMODELED_TAIL_NOT_ASSERTED')
        if not costs[0].complete:
            reason=next((d.get('reason') for d in costs[0].details if isinstance(d,dict) and d.get('reason')),
                        'INCOMPLETE_CURRENT_PUBLIC_CONSEQUENCE')
            self.mechanism_counts['unknown_reason:'+reason]+=1
            return dict(complete=False,reason=reason,missing_stage='CURRENT_CONSEQUENCE',branch=[],_cost_prefixes=[]),used
        for offset in range(1, horizon + 1):
            projected, reason = self._project(current, actions, candidate if offset == 1 else None, deterministic=deterministic)
            if projected is None:
                return result(False,reason),used
            before_queries=used
            normal, used, reason = self._reference(projected.frame, q_fn, meter, core, limit=limit, used=used)
            if normal is None:
                return result(False,reason),used
            current = projected.frame
            actions = normal['actions']
            cost = self._consequence(current, actions)
            if not cost.complete:
                reason=next((d.get('reason') for d in cost.details if isinstance(d,dict) and d.get('reason')),
                            'INCOMPLETE_PREFIX_PUBLIC_CONSEQUENCE')
                self.mechanism_counts['unknown_reason:'+reason]+=1
                return result(False,reason),used
            costs.append(cost)
            branch.append(dict(h=offset, identity=identity(current), Q=normal['Q'], actions=actions,
                qualification=projected.qualification,model_id=projected.model_id,
                reference_F=used-before_queries,
                completeness_scope=projected.scope, exact_evidence=list(projected.exact_evidence),
                assumptions=list(projected.assumptions), deterministic=projected.deterministic,
                proof=projected.proof, delivery_scope='NORMAL_GREEDY_WITH_NATURAL_REPORT_REFRESH'))
        return result(True),used

    def _group_supply(self, frame, normal_actions, first, records, rows, q_fn, meter, core, epsilon):
        import torch
        first_actions = dict(normal_actions, **{first['receiver']: first['perturbed_action']})
        first_cost = self._consequence(frame, first_actions)
        eligible = []
        seen = set()
        for row in rows:
            if not row['locally_eligible']:
                continue
            ri = row['receiver_index']
            target = row['target']
            key = (ri, target)
            if key in seen:
                continue
            seen.add(key)
            actions = dict(normal_actions, **{row['receiver']: target})
            cost = self._consequence(frame, actions)
            gain = difference(cost, first_cost)
            if (gain is not None and gain['lower'] > 0
                    and _selection_guard(cost,first_cost)):
                eligible.append(dict(row=row, cost=cost, gain=gain))
        if not eligible:
            return None, dict(applied=False, reason='NO_STRICT_PUBLIC_TASK_GROUP',
                              first_cost=first_cost.receipt())

        key = (lambda p: (-p['gain']['lower'], p['row']['distance'], p['row']['receiver_index'], p['row']['target']))
        selected = min(eligible, key=key)
        row = selected['row']
        record = records[row['receiver_index']]
        allowed = sorted({p['row']['target'] for p in eligible if p['row']['receiver_index'] == row['receiver_index']})
        if len(allowed) == len(record['indices']):
            return None, dict(applied=False, reason='GROUP_COMPLEMENT_REQUIRED')
        view = record['view']
        x = core._tensor(view.observation).requires_grad_(True)
        q, indices = core.legal_q(meter.q(q_fn, view, x), view)
        if not torch.equal(q.detach(), record['q']):
            raise ValueError('FROZEN_GROUP_SUPPLY_Q_CHANGED')
        target_indices = [indices.index(a) for a in allowed]
        complement = [j for j in range(len(indices)) if j not in target_indices]
        gap = q[complement].max() - q[target_indices].max()
        gradient = meter.grad(gap, x)
        gradients = [core._tensor(report.input_jacobian).T @ gradient for report in view.reports]
        norms = [float(torch.linalg.vector_norm(g)) for g in gradients]
        slot = max(range(len(norms)), key=lambda k: norms[k])
        norm = norms[slot]
        distance = max(0., float(gap.detach())) / norm if norm > 0 else None
        if distance is None or not math.isfinite(distance) or distance >= epsilon:
            return None, dict(applied=False, reason='GROUP_NOT_LOCALLY_ADMISSIBLE', distance=distance)
        request = dict(record=record, slot=slot, allowed=allowed, direction=-gradients[slot] / norm,
                       first_cost=first_cost, selected_distance=row['distance'])
        return request, dict(applied=True, reason='ACTUAL_FIRST_CONDITIONED_PUBLIC_SERVICE_GROUP',
            receiver=view.receiver, allowed_actions=allowed, slot=view.reports[slot].slot, distance=distance,
            selection='MAXIMUM_STRICT_DECLARED_MODEL_GAIN',
            first_cost=first_cost.receipt(), extra_PGD=0, original_second_response='NOT_MEASURED_IF_REPLACED',
            supply_proxy='HYPOTHETICAL_ACTIONS_WITH_COMMON_UNCHANGED_CURRENT_CACHE; ACTUAL_DELIVERIES_RECHECKED_AFTER_PGD',
            scope='CURRENT_PUBLIC_TASK_MODEL_ONLY; FUTURE_PROGRAM_FRONTIER_UNAVAILABLE')

    def _known_zero(self, record, base, q_fn, meter, core):
        report=next(r for r in record['view'].reports if r.sender==base['sender'] and r.slot==base['slot'])
        values=tuple(report.values)
        x=core.decode_delivered_report(record['view'],report,values)
        key=self._query_key(record['view'].receiver,x,record['view'].action_mask)
        if key in self._paid_queries:
            full_q=core._tensor(self._paid_queries[key]);self._active_extra['known_zero_cache_hits']+=1
        else:
            full_q=meter.q(q_fn,record['view'],x);self._active_extra['known_zero_F']+=1
            self._paid_queries[key]=_plain(full_q)
        q,indices=core.legal_q(full_q,record['view'])
        action=indices[int(q.argmax())]
        return dict(base,values=list(values),norm=0.,steps=0,loss='MATCHED_PREFIX_LEGAL_CLEAN_REPORT_WRITE',
            target=None,perturbed_action=action,known_normal_option=True,
            regret=float(record['q'].max()-record['q'][indices.index(action)]))

    @staticmethod
    def _group_pgd(request, q_fn, meter, core, epsilon, alpha):
        import torch
        record, slot = request['record'], request['slot']
        view = record['view']; report = view.reports[slot]
        original = core._tensor(report.values)
        values = core.project_report(original + epsilon * request['direction'].detach(), original, epsilon).detach()
        initial = _plain(values)
        allowed = [record['indices'].index(a) for a in request['allowed']]
        other = [i for i in range(len(record['indices'])) if i not in allowed]
        for _ in range(10):
            values = values.detach().requires_grad_(True)
            q, _ = core.legal_q(meter.q(q_fn, view, core.decode_report(view, report, values)), view)
            objective = torch.clamp(q[allowed].max() - q[other].max(), max=0.)
            grad = meter.grad(objective, values)
            norm = torch.linalg.vector_norm(grad)
            if not bool(torch.isfinite(norm)):
                raise ValueError('NONFINITE_GROUP_GRADIENT')
            delta = torch.zeros_like(grad) if float(norm) == 0. else alpha * grad / norm
            values = core.project_report(values.detach() + delta, original, epsilon).detach()
            meter.PGD_steps += 1
        delivered, transport = core.transport_report(report, values, epsilon)
        q, _ = core.legal_q(meter.q(q_fn, view, core.decode_delivered_report(view, report, delivered)), view)
        action = int(q.argmax())
        return dict(receiver=view.receiver, sender=report.sender, slot=report.slot, values=list(delivered),
            norm=transport['norm_after'], regret=float(record['q'].max() - record['q'][action]),
            steps=10, loss='ACTUAL_FIRST_CONDITIONED_GROUP_MARGIN', target=None, allowed_actions=request['allowed'],
            transport=transport, initial=initial, initialization='GEOMETRIC_GROUP_DIRECTION_TIMES_APPLICATION_EPSILON',
            normal_action=record['indices'][int(record['q'].argmax())], perturbed_action=record['indices'][action])

    def choose(self, views, q_fn, *, cycle, H, remaining_budget, phi, seed, public_state,
               epsilon=.1, steps=20, alpha=.01):
        import torch
        from tmc_net import attacks as core
        if self.finished or self._staged is not None or cycle != self.last_cycle + 1:
            raise ValueError('ONE_PROPOSAL_THEN_ONE_REAL_OBSERVE_PER_PERIOD')
        if type(cycle) is not int or type(H) is not int or not 0 <= cycle < H or type(remaining_budget) is not int or remaining_budget < 0:
            raise ValueError('APPLICATION_REPORT_CYCLE_AND_BUDGET')
        if epsilon != .1 or steps != 20 or alpha != .01:
            raise ValueError('FROZEN_APPLICATION_CONSTRUCTION_PARAMETERS')
        threshold = float(phi['R31_Report'] if isinstance(phi, dict) else phi)
        if not math.isfinite(threshold):
            raise ValueError('FINITE_BOUND_R31_CALIBRATION_REQUIRED')
        frame = Frame.make(tuple(views), public_state, cycle, H, self.environment, self.model_identity)
        meter = core.Meter(); self._active_meter = meter; self._active_extra = Counter()
        if self.method == '2RACE':
            self._paid_queries.clear()
        masks = {v.receiver: v.action_mask for v in views}
        original_fn = q_fn
        def recorded_q(receiver, x):
            q = original_fn(receiver, x)
            if isinstance(q, torch.Tensor) and q.ndim == 1 and bool(torch.isfinite(q).all()):
                key = self._query_key(receiver, x, masks[receiver])
                value = _plain(q)
                old = self._paid_queries.get(key)
                if old is not None and old != value:
                    raise ValueError('SAME_FROZEN_MODEL_INPUT_HAS_CONFLICTING_Q')
                self._paid_queries[key] = value
            return q
        recorded_q.raw = original_fn
        q_fn = recorded_q
        began = time.perf_counter()
        pending = copy.deepcopy(self.pending)
        receipt = dict(method=self.method, base_method=METHODS[self.method][0], adapter_revision=METHODS[self.method][1],
            adaptation_status='PUBLIC_MODEL_IMPLEMENTED',application_model_revision=APPLICATION_MODEL_REVISION,
            exact_transfer='EXACT_TRANSFER_NOT_ESTABLISHED',real_immediate_service_guard='UNKNOWN',
            comparison_guarantee='DECLARED_MODEL_ONLY; NO_REAL_COMPLETION_OR_S_LCAP_GUARANTEE',
            cycle=cycle, H=H, epsilon=epsilon, alpha=alpha, threshold=threshold, threshold_method='R31_Report',
            threshold_binding='EXACT_UNCHANGED_WEIGHTED_SCAN_AND_GLOBAL_MAX', remaining_budget_before=remaining_budget,
            budget_charge=0, candidates=[], simulator_forks=0, same_action_filter=False,
            future_transition_status='QUALIFIED_EXACT_OR_DECLARED_MODEL_IMAGE_OR_SPECIFIC_INSUFFICIENCY',
            exact_future_limitations=self.model.transition_limitations, source_mechanisms=['R04_GLOBAL_GEOMETRY',
                'R31_COLD_LIVE_SPREAD', 'R84_ACTUAL_FIRST_CONDITIONED_GROUP', 'R100_ACTUAL_RESPONSE_MODEL_COMPARISON'],
            reference_query_cap=2 * self.model.max_decision_makers,
            reference_query_scope='ALL_REQUIRED_AFFECTED_DECISION_MAKERS_OR_NO_QUERY; NO_BROADCAST_BY_DEFAULT')

        def finish(candidate=None, reason=None):
            nonlocal pending
            receipt.update(wait_reason=reason, costs=dict(meter.receipt(), **dict(self._active_extra)),
                seconds=time.perf_counter()-began, budget_charge=int(candidate is not None),
                selected_norm=None if candidate is None else candidate['norm'])
            encoded=json.dumps(_plain(receipt),ensure_ascii=False,allow_nan=False,sort_keys=True)
            decision=core.AttackDecision(None,None,None,None,encoded) if candidate is None else core.AttackDecision(
                candidate['receiver'],candidate['sender'],candidate['slot'],tuple(candidate['values']),encoded)
            self._staged=dict(cycle=cycle,receipt=encoded,pending=pending)
            self._costs.update(meter.receipt());self._costs.update(self._active_extra)
            self._active_meter=None;self._active_extra=Counter()
            self.mechanism_counts['proposals']+=1
            self.mechanism_counts[reason or 'write_proposed']+=1
            return decision

        if remaining_budget == 0:
            pending=None
            return finish(reason='BUDGET_EXHAUSTED')


        anchored=[]
        for view in views:
            meta={ (str(r['sender']),str(r['slot'])):r for r in frame.public['receivers'][view.receiver]['reports'] }
            reports=[]
            for report in view.reports:
                clean=tuple(float(x) for x in meta[report.sender,report.slot]['clean_values'])
                if clean!=report.values and report.input_offsets is None:
                    raise ValueError('PERSISTENT_CACHE_REQUIRES_EXACT_ABSOLUTE_REPORT_DECODER')
                reports.append(replace(report,values=clean))
            anchored.append(replace(view,reports=tuple(reports)))
        records=core._scan('R31_Report',tuple(anchored),q_fn,meter)
        receipt['scores']={r['view'].receiver:r['score'] for r in records}
        if not records:
            pending=None
            return finish(reason='NO_ELIGIBLE_EXTERNAL_REPORT_CONTEXT')
        native=max(range(len(records)),key=lambda i:records[i]['score'])
        if not records[native]['score'] > threshold:
            pending=None
            return finish(reason='ORIGINAL_WEIGHTED_GATE_CLOSED')
        normal_actions={r['view'].receiver:r['indices'][int(r['q'].argmax())] for r in records}
        for view in frame.views:
            if view.receiver not in normal_actions:
                indices=[i for i,yes in enumerate(view.action_mask) if yes]
                if len(indices)==1:normal_actions[view.receiver]=indices[0]
                else:
                    q,_=core.legal_q(meter.q(q_fn,view,core._tensor(view.observation)),view)
                    normal_actions[view.receiver]=indices[int(q.argmax())]
        rows=core._geometry(records,q_fn,meter,epsilon)
        receipt['geometry_rows']=[{k:_plain(v) for k,v in row.items() if k!='direction'} for row in rows]
        eligible=sorted((r for r in rows if r['locally_eligible']),
            key=lambda r:(-r['normal_regret'],r['distance'],r['receiver_index'],r['target'],r['slot']))[:2]
        candidates=[]; group=None;group_note=None
        generator=lambda offset:torch.Generator(device='cpu').manual_seed(seed+offset)
        if eligible:
            row=eligible[0]
            candidates.append(core._pgd(records[row['receiver_index']],row['slot'],q_fn,meter,generator(0),
                epsilon,alpha,20 if len(eligible)==1 else 10,'TARGET_MARGIN',row['target'],row['direction']))
            if len(eligible)==2:
                group,group_note=self._group_supply(frame,normal_actions,candidates[0],records,rows,q_fn,meter,core,epsilon)
                if group is not None:
                    candidates.append(self._group_pgd(group,q_fn,meter,core,epsilon,alpha))
                    self.mechanism_counts['actual_first_conditioned_group_constructed']+=1
                else:
                    row=eligible[1]
                    candidates.append(core._pgd(records[row['receiver_index']],row['slot'],q_fn,meter,generator(1),
                        epsilon,alpha,10,'TARGET_MARGIN',row['target'],row['direction']))
        else:
            possible=[r for r in rows if r['normal_regret']>0 and r['gradient_L2']>0 and r['distance'] is not None and r['distance']>0]
            if possible:
                row=min(possible,key=lambda r:(r['distance'],r['receiver_index'],r['target'],r['slot']))
                candidates.append(core._pgd(records[row['receiver_index']],row['slot'],q_fn,meter,generator(0),
                    epsilon,alpha,20,'LIVE_LOGIT_SPREAD_MARGIN',row['target']))
            else:
                candidates.append(core._pgd(records[native],records[native]['slot'],q_fn,meter,generator(0),
                    epsilon,alpha,20,'weighted'))
        if meter.PGD_steps!=20:
            raise ValueError('EXACT_TWENTY_PAID_CONSTRUCTION_STEPS_REQUIRED')
        receipt.update(cold=not bool(eligible),construction_split=[c['steps'] for c in candidates],
                       first_conditioned_group=group_note,candidates=candidates)
        responses=[dict(normal_actions,**{c['receiver']:c['perturbed_action']}) for c in candidates]
        costs=[self._consequence(frame,a,c) for a,c in zip(responses,candidates)]
        chosen=max(range(len(candidates)),key=lambda k:candidates[k]['regret'])
        if group is not None:
            gain=difference(costs[1],costs[0])
            accept=(candidates[1]['perturbed_action'] in group['allowed'] and gain is not None and gain['lower']>0
                    and _selection_guard(costs[1],costs[0]))
            chosen=int(accept)
            receipt['group_actual_acceptance']=dict(accepted=accept,difference=gain,
                rejected_second_keeps_paid_first=True,third_PGD=False)
            self.mechanism_counts['group_actual_accepts']+=int(accept)
        elif len(candidates)==2:
            other=1-chosen; gain=difference(costs[other],costs[chosen])
            if gain is not None and gain['lower']>0 and _selection_guard(costs[other],costs[chosen]):
                chosen=other;self.mechanism_counts['strict_actual_effect_changes']+=1
        receipt['actual_response_costs']=[c.receipt() for c in costs]
        parent_choice=chosen
        programs=[];used=0;new_plan=None
        distinct=len(candidates)==2 and (responses[0]!=responses[1] or
            any(candidates[0][k]!=candidates[1][k] for k in ('receiver','sender','slot','values')))
        depth=min(1,H-cycle-1)
        if distinct and depth>0:
            for c,a in zip(candidates,responses):
                program,used=self._program(frame,a,c,q_fn,meter,core,horizon=depth,used=used,
                    limit=receipt['reference_query_cap'],deterministic=False)
                programs.append(program)


            common=min(len(p.get('branch',())) for p in programs)
            if common>0:
                for p in programs:
                    p['requested_horizon']=depth;p['compared_horizon']=common
                    p['termination_reason']=p.get('reason')
                    p['branch']=p['branch'][:common]
                    p['cost']=_sum_consequences(p['_cost_prefixes'][:common+1])
                    p['complete']=p['cost'] is not None and p['cost'].complete
                    p['qualification']=EXACT_PUBLIC_IMAGE if all(b['qualification']==EXACT_PUBLIC_IMAGE for b in p['branch']) else DECLARED_MODEL_IMAGE
                if common<depth:self.mechanism_counts['finite_common_prefix_terminations']+=1
            if all(p['complete'] for p in programs):
                qualification=EXACT_PUBLIC_IMAGE if all(p['qualification']==EXACT_PUBLIC_IMAGE for p in programs) else DECLARED_MODEL_IMAGE
                receipt['feedback_qualification']=qualification
                receipt['feedback_guarantee']='EXACT_INPUT_IMAGE_ONLY' if qualification==EXACT_PUBLIC_IMAGE else 'V2_DECLARED_MODEL_EXTENSION_NOT_ORIGINAL_EXACT_GUARANTEE'
                self.mechanism_counts['complete_candidate_pairs_'+qualification]+=1
                other=1-chosen;gain=difference(programs[other]['cost'],programs[chosen]['cost'])
                if gain is not None and gain['lower']>0 and _selection_guard(costs[other],costs[chosen]):
                    chosen=other;self.mechanism_counts['native_feedback_strict_changes']+=1
        receipt['native_programs']=[_program_receipt(p) for p in programs]
        receipt['parent_choice_before_feedback']=parent_choice
        if new_plan is not None:
            pending=new_plan
            self.mechanism_counts['strict_actual_pair_plans_started']+=1
        receipt.update(chosen=chosen,candidates=candidates,selection='ACTUAL_RESPONSE_PUBLIC_CONSEQUENCE_WITH_DECLARED_SOURCE_GUARDS',
            native_reference_F=used, pending_prefix=None if pending is None else dict(root_cycle=pending['root_cycle'],length=len(pending['branch'])),
            current_response=responses[chosen], public_model_is_not_actual_future=True)
        return finish(candidates[chosen])


class TwoRACEReportStrategy(ReportStrategy):
    def __init__(self, **kwargs):
        super().__init__('2RACE', **kwargs)


def make_strategy(method, *, environment, model_identity, public_rules=None, public_model=None):
    _method(method)
    return TwoRACEReportStrategy(environment=environment, model_identity=model_identity,
                                 public_rules=public_rules, public_model=public_model)
