from __future__ import annotations

import copy
from dataclasses import dataclass, replace
import heapq
import math
import struct

from .public_model import (Frame, Projection, Consequence, DECLARED_MODEL_IMAGE,
                          INSUFFICIENT_PUBLIC_INPUT)

MODEL_ID = 'LEO_PUBLIC_FIFO_EVENTS_R2'
SOURCE = 'SimulationRL.py@29b9325e3938d620ccd017dc1b475ce704fc6dd9'
C = 299792458.
ASSUMPTIONS = (
    'MINIMUM_COMPATIBLE_SCORE_BIN_IS_NOMINAL_BACKGROUND_NOT_KNOWN_QUEUE',
    'OBSERVED_PACKET_ANCHORS_ARE_ADDITIVE_PROBES_WITH_NO_UNKNOWN_PACKET_IDS',
    'NO_NEW_EXTERNAL_ARRIVALS; DEPARTED_BACKGROUND_IS_EXTERNAL_RESERVOIR',
    'CURRENT_PUBLIC_LINK_RATES_POSITIONS_DESTINATION_ASSOCIATIONS_ARE_FROZEN',
    'EXTERNAL_RECEIVED_CONGESTION_IS_FROZEN; LEAVING_DECISION_CLOSURE_IS_UNKNOWN',
    'FIFO_SERIALIZATION_B_OVER_RATE_THEN_PROPAGATION_DISTANCE_OVER_C',
    'ZERO_EXOGENOUS_GSL_BACKGROUND; OBSERVED_ANCHORS_SHARE_DESTINATION_GSL_FIFO',
    'REUSE_ONLY_SUPPLIED_COMPATIBLE_FULL_INPUT_RESPONSE_WITHIN_PERIOD',
    'UNQUERIED_ROUTING_INPUT_WAITS_UNTIL_REPORT_BOUNDARY; REAL_NATIVE_DOES_NOT',
    'MODEL_ANCHOR_PACKET_SECONDS_ARE_NOT_REAL_S_OR_LCAP_BOUNDS',
)


class Missing(ValueError):
    pass


@dataclass(frozen=True)
class PublicReport:
    sender: str
    slot: str
    values: tuple
    input_jacobian: tuple
    input_offsets: tuple | None


@dataclass(frozen=True)
class PublicView:
    receiver: str
    observation: tuple
    action_mask: tuple
    reports: tuple


def f32(x):
    return struct.unpack('f', struct.pack('f', float(x)))[0]


def score(q):
    if type(q) is not int or q < 0:
        raise ValueError('INTEGER_NONNEGATIVE_NOMINAL_QUEUE_REQUIRED')
    return 10 if q > 5000 else math.floor(10 * math.log10(q + 1) / math.log10(5000))


def minimum_bin_count(normalized):
    value = float(normalized) * 10
    s = round(value)
    if not math.isfinite(value) or abs(value - s) > 1e-12 or not 0 <= s <= 10:
        raise Missing('LEGITIMATE_REPORT_NOT_NATIVE_INTEGER_SCORE')
    q = max(0, math.ceil(5000 ** (s / 10) - 1))
    while q and score(q - 1) >= s:
        q -= 1
    while score(q) < s:
        q += 1
    return q


def _positive(value, reason):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
        raise Missing(reason)
    return float(value)


def _position(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2 or any(
            isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x) for x in value):
        raise Missing('CURRENT_PUBLIC_ANGULAR_POSITION_REQUIRED')
    return list(map(float, value))


def _directions(report):
    slot = int(report.slot)
    if slot not in range(4) or len(report.input_jacobian) != 28 or report.input_offsets is None:
        raise Missing('SOURCE_28D_EXACT_REPORT_DECODER_REQUIRED')
    result = []
    for column in range(len(report.values)):
        rows = [r for r in range(28) if report.input_jacobian[r][column] != 0]
        if (len(rows) != 1 or rows[0] not in range(slot * 6, slot * 6 + 4)
                or report.input_jacobian[rows[0]][column] != 10
                or report.input_offsets[rows[0]] != 0):
            raise Missing('SOURCE_REPORT_DIRECTION_MAPPING_REQUIRED')
        result.append(rows[0] - slot * 6)
    if len(set(result)) != len(result):
        raise Missing('DUPLICATE_REPORT_DIRECTION')
    return result


def _report_data(r):
    return dict(sender=r.sender, slot=r.slot, values=list(r.values),
        input_jacobian=[list(x) for x in r.input_jacobian],
        input_offsets=None if r.input_offsets is None else list(r.input_offsets))


def _report(row):
    return PublicReport(str(row['sender']), str(row['slot']), tuple(row['values']),
        tuple(tuple(x) for x in row['input_jacobian']),
        None if row['input_offsets'] is None else tuple(row['input_offsets']))


def _initialize(frame, period, bits):
    if not frame.views:
        raise Missing('NO_CURRENT_OBSERVED_PACKET_ANCHOR')
    templates, bins, anchors, identities = {}, {}, [], set()
    for view in frame.views:
        row = copy.deepcopy(frame.public['receivers'][view.receiver])
        if len(view.observation) != 28 or len(view.action_mask) != 4:
            raise Missing('SOURCE_28D_FOUR_ACTION_INPUT_REQUIRED')
        for field in ('context_id', 'destination_id', 'destination_satellite', 'position_degrees',
                      'destination_position_degrees', 'destination_downlink', 'links'):
            if field not in row or row[field] is None:
                raise Missing('PUBLIC_' + field.upper() + '_REQUIRED')
        if row['context_id'] in identities:
            raise Missing('DUPLICATE_OBSERVED_PACKET_IDENTITY')
        identities.add(row['context_id'])
        _position(row['position_degrees']); _position(row['destination_position_degrees'])
        here, dest = row['position_degrees'], row['destination_position_degrees']
        geometry = tuple(map(f32, ((here[0]+90.)/20., (here[1]+180.)/20.,
            _relative(dest[0],here[0]), _relative(dest[1],here[1]))))
        if tuple(view.observation[24:28]) != geometry:
            raise Missing('PUBLIC_GEOMETRY_DISAGREES_WITH_NATIVE_28D_INPUT')
        expected_mask = [bool(x) for x in row['action_nodes']]
        forced = [k for k,x in enumerate(row['action_nodes']) if x == row['destination_satellite']]
        if forced:
            expected_mask = [k == forced[0] for k in range(4)]
        if tuple(expected_mask) != tuple(view.action_mask):
            raise Missing('PUBLIC_TOPOLOGY_DESTINATION_DISAGREE_WITH_NATIVE_MASK')
        if len(row['links']) != 4:
            raise Missing('FOUR_CURRENT_PUBLIC_LINKS_REQUIRED')
        for k, link in enumerate(row['links']):
            if not row['action_nodes'][k]:
                if link is not None:
                    raise Missing('MISSING_LINK_METADATA_MISMATCH')
                continue
            if not isinstance(link, dict) or link.get('sender') != row['action_nodes'][k]:
                raise Missing('CURRENT_PUBLIC_LINK_IDENTITY_MISMATCH')
            _positive(link.get('rate_bits_per_second'), 'CURRENT_PUBLIC_LINK_RATE_REQUIRED')
            _positive(link.get('distance_meters'), 'CURRENT_PUBLIC_LINK_DISTANCE_REQUIRED')
        down = row['destination_downlink']
        _positive(down.get('rate_bits_per_second'), 'CURRENT_PUBLIC_GSL_RATE_REQUIRED')
        _positive(down.get('distance_meters'), 'CURRENT_PUBLIC_GSL_DISTANCE_REQUIRED')
        metas = {(str(r['sender']), str(r['slot'])): r for r in row['reports']}
        for report in view.reports:
            clean = metas[report.sender, report.slot]['clean_values']
            for direction, value in zip(_directions(report), clean):
                key = report.sender + ':' + str(direction)
                count = minimum_bin_count(value)
                if key in bins and bins[key] != count:
                    raise Missing('LEGITIMATE_RECEIVED_COPIES_DISAGREE')
                bins[key] = count
        templates[view.receiver] = dict(meta=row, observation=list(view.observation),
            mask=list(view.action_mask), reports=[_report_data(r) for r in view.reports])
        anchors.append(dict(id=str(row['context_id']), destination_id=str(row['destination_id']),
            destination_satellite=str(row['destination_satellite']),
            destination_position_degrees=row['destination_position_degrees'],
            destination_downlink=down, node=view.receiver, phase='waiting',
            order=len(anchors), hops=0, completed_at=None))
    now = frame.cycle * period
    links = {}
    for sid, template in templates.items():
        for k, link in enumerate(template['meta']['links']):
            if link is None:
                continue
            key = sid + ':' + str(k)
            if key not in bins:
                raise Missing('OWN_OUTBOUND_SCORE_BIN_UNOBSERVED:' + key)
            tx = bits / link['rate_bits_per_second']
            links[key] = dict(background=bins[key], epoch=now, tx=tx,
                prop=link['distance_meters'] / C, free=now + bins[key] * tx)
    return dict(model_id=MODEL_ID, time=now, templates=templates, links=links,
        anchors=anchors, events=[], next_event=0, gsl_free={}, initial_anchor_ids=[a['id'] for a in anchors],
        modeled_transmissions=0, modeled_arrivals=0, policy_boundary_holds=0)


def _counts(state, now):
    counts = {}
    for key, link in state['links'].items():

        n = min(link['background'], max(0, math.floor((now - link['epoch']) / link['tx'])))
        counts[key] = link['background'] - n
    for anchor in state['anchors']:
        if anchor['phase'] == 'transmission' and anchor['tx_end'] > now:
            counts[anchor['link_key']] += 1
    return counts


def _relative(target, here):
    return ((target - here + 180.) % 360. - 180.) / 20.


def _render(state, sid, anchor, now, cycle, revision, *, frozen_reports=None):
    template = state['templates'][sid]
    meta = copy.deepcopy(template['meta'])
    observation = list(template['observation'])
    counts = _counts(state, now)
    reports = []
    for raw in template['reports']:
        report = _report(raw)
        directions = _directions(report)
        if frozen_reports is not None:
            values = frozen_reports[(sid, report.sender, report.slot)]
        else:
            values = tuple(score(counts[report.sender + ':' + str(d)]) / 10
                if report.sender + ':' + str(d) in counts else
                next(r for r in meta['reports'] if str(r['sender']) == report.sender and str(r['slot']) == report.slot)['clean_values'][j]
                for j, d in enumerate(directions))
        updated = replace(report, values=tuple(values))
        reports.append(updated)
        for direction, value in zip(directions, values):
            observation[int(report.slot) * 6 + direction] = value * 10


    here = meta['position_degrees']; dest = anchor['destination_position_degrees']
    observation[24:28] = [(here[0]+90.)/20., (here[1]+180.)/20.,
                          _relative(dest[0], here[0]), _relative(dest[1], here[1])]
    mask = [bool(x) for x in meta['action_nodes']]
    forced = [k for k, x in enumerate(meta['action_nodes']) if x == anchor['destination_satellite']]
    if forced:
        mask = [k == forced[0] for k in range(4)]
    meta.update(context_id=anchor['id'], destination_id=anchor['destination_id'],
        destination_satellite=anchor['destination_satellite'],
        destination_position_degrees=copy.deepcopy(dest),
        destination_downlink=copy.deepcopy(anchor['destination_downlink']),
        positions_from_victim_input=list(map(f32, observation)),
        next_input_status='DECLARED_MODEL_IMAGE',
        reports=[dict(sender=r.sender, slot=r.slot, clean_values=list(r.values),
            current_values=list(r.values), refresh_identity=[cycle, revision]) for r in reports])
    return PublicView(sid, tuple(map(f32, observation)), tuple(mask), tuple(reports)), meta


def _advance(frame, actions, delivery, rules):
    period = _positive(rules.get('report_period', .1), 'REPORT_PERIOD_REQUIRED')
    bits = _positive(rules.get('block_size_bits', 518400), 'BLOCK_SIZE_REQUIRED')
    if period != .1 or bits != 518400:
        raise Missing('MODEL_IS_BOUND_TO_COMPACT_POINT1_PERIOD_518400_BITS')
    if frame.cycle >= frame.H:
        raise Missing('NO_NEXT_REPORT_WITHIN_EPISODE')
    if set(actions) != {v.receiver for v in frame.views}:
        raise Missing('COMPLETE_CURRENT_RESPONSE_REQUIRED')
    state = copy.deepcopy(frame.public.get('leo_model_state'))
    if state is None:
        state = _initialize(frame, period, bits)
    elif state.get('model_id') != MODEL_ID or state.get('time') != frame.cycle * period:
        raise Missing('MODEL_STATE_BOUNDARY_MISMATCH')
    now, end = state['time'], (frame.cycle + 1) * period
    beginning_unresolved = sum(a['phase'] != 'complete' for a in state['anchors'])
    frozen, supplied, revisions = {}, {}, set()
    for view in frame.views:
        action = actions[view.receiver]
        if type(action) is not int or action not in range(4) or not view.action_mask[action]:
            raise Missing('SOURCE_LEGAL_CURRENT_ACTION_REQUIRED')
        row = frame.public['receivers'][view.receiver]
        metas = {(str(r['sender']),str(r['slot'])): r for r in row['reports']}
        observed = list(view.observation)
        for report in view.reports:
            values = report.values
            if delivery and (delivery.get('receiver'), str(delivery.get('sender')), str(delivery.get('slot'))) == (view.receiver, report.sender, report.slot):
                values = tuple(delivery['values'])
                if len(values) != len(report.values) or any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
                    raise Missing('DELIVERY_DIMENSION_OR_DOMAIN')
                for d, value in zip(_directions(report), values):
                    observed[int(report.slot)*6+d] = f32(value*10)
            frozen[view.receiver,report.sender,report.slot] = tuple(values)
            refresh = metas[report.sender,report.slot]['refresh_identity']
            if len(refresh) != 2 or refresh[0] != frame.cycle or type(refresh[1]) is not int:
                raise Missing('NATIVE_CYCLE_AND_REFRESH_REVISION_REQUIRED')
            revisions.add(refresh[1])
        supplied[view.receiver] = dict(action=action, input=tuple(observed),
            destination_id=row['destination_id'])
    if len(revisions) != 1:
        raise Missing('GLOBAL_NATIVE_REFRESH_REVISION_REQUIRED')
    revision = next(iter(revisions)) + 1 + int(delivery is not None)


    for sid, template in state['templates'].items():
        for raw in template['reports']:
            key = sid, str(raw['sender']), str(raw['slot'])
            if key not in frozen:
                frozen[key] = tuple(raw['values'])
    events = [tuple(e) for e in state['events']]; heapq.heapify(events)
    anchors = {a['id']: a for a in state['anchors']}
    details = []
    escaped = None

    def push(at, kind, anchor):
        if not math.isfinite(at) or at <= now:
            raise Missing('NONPROGRESSING_PUBLIC_EVENT_TIME')
        serial = state['next_event']; state['next_event'] += 1
        heapq.heappush(events, (at, serial, kind, anchor['id']))

    def dispatch(anchor, at):
        sid = anchor['node']
        if sid == anchor['destination_satellite']:
            gsl = anchor['destination_downlink']


            key = sid + ':' + anchor['destination_id']
            start = max(at, state['gsl_free'].get(key, at))
            finish = start + bits / gsl['rate_bits_per_second']
            state['gsl_free'][key] = finish
            arrival = finish + gsl['distance_meters'] / C
            anchor['phase'] = 'downlink'; push(arrival, 'complete', anchor)
            return
        if sid not in state['templates']:
            return
        response = supplied.get(sid)
        current, _ = _render(state, sid, anchor, at, frame.cycle, revision - 1,
                              frozen_reports=frozen)
        if response is None or response['destination_id'] != anchor['destination_id'] or current.observation != response['input']:
            anchor['phase'] = 'waiting'; state['policy_boundary_holds'] += 1
            return
        action = response['action']
        if not current.action_mask[action]:
            raise Missing('COMPATIBLE_RESPONSE_MASK_CHANGED')
        link_key = sid + ':' + str(action)
        link = state['links'][link_key]
        start = max(at, link['free'])
        tx_end = start + link['tx']; arrival = tx_end + link['prop']
        if tx_end <= at or arrival <= tx_end:
            raise Missing('NONPROGRESSING_PUBLIC_SERIALIZATION_OR_PROPAGATION')
        link['free'] = tx_end
        anchor.update(phase='transmission', link_key=link_key, tx_end=tx_end,
            arrival=arrival, receiver=state['templates'][sid]['meta']['action_nodes'][action])
        push(arrival, 'arrive', anchor)
        state['modeled_transmissions'] += 1
        details.append(dict(packet=anchor['id'], sender=sid, receiver=anchor['receiver'],
            service_start=start, serialization_end=tx_end, arrival=arrival))


    for anchor in sorted(state['anchors'], key=lambda a:a['order']):
        if anchor['phase'] == 'waiting':
            dispatch(anchor, now)
    completed = []
    while events and events[0][0] <= end:
        at, serial, kind, aid = heapq.heappop(events)
        anchor = anchors[aid]
        if kind == 'complete':
            anchor.update(phase='complete', completed_at=at)
            completed.append(at)
            continue
        anchor.update(node=anchor['receiver'], phase='waiting', hops=anchor['hops']+1)
        state['modeled_arrivals'] += 1
        if anchor['node'] not in state['templates'] and anchor['node'] != anchor['destination_satellite']:
            escaped = 'ANCHOR_LEFT_PUBLIC_DECISION_CLOSURE:' + anchor['node']

            anchor['phase'] = 'external_unknown'
        else:
            dispatch(anchor, at)
    state['events'] = [list(e) for e in events]
    state['time'] = end
    cost = beginning_unresolved * (end-now) - math.fsum(end-at for at in completed)
    result_details = dict(model_id=MODEL_ID, interval=[now,end], initial_anchor_count=len(state['anchors']),
        beginning_unresolved=beginning_unresolved, modeled_completions=len(completed),
        transmissions=details, modeled_packet_seconds=cost, external_boundary=escaped,
        real_immediate_service='UNKNOWN', nominal_gsl_background=0)
    if escaped:
        return state, None, cost, result_details, escaped
    chosen = {}
    for anchor in sorted(state['anchors'], key=lambda a:a['order']):


        local = anchor['phase'] == 'waiting' or (
            anchor['phase'] == 'transmission' and anchor['tx_end'] > end)
        if local and anchor['node'] not in chosen:
            chosen[anchor['node']] = anchor
    if not chosen:
        return state, None, cost, result_details, 'NO_OBSERVABLE_ROUTING_CONTEXT_AT_NEXT_REPORT'
    views, rows = [], {}
    for sid in sorted(chosen):
        view, row = _render(state, sid, chosen[sid], end, frame.cycle+1, revision)
        views.append(view); rows[sid] = row
    public = dict(environment='leo', cycle=frame.cycle+1, H=frame.H,
        model_identity=frame.public['model_identity'], receivers=rows,
        leo_model_state=state, next_input_status='DECLARED_MODEL_IMAGE')
    projected = Frame.make(views, public, frame.cycle+1, frame.H, 'leo', frame.public['model_identity'])
    return state, projected, cost, result_details, None


def project(frame, actions, delivery=None, *, rules=None):
    try:
        state, image, cost, detail, reason = _advance(frame, actions, delivery, rules or {})
    except (Missing, KeyError, TypeError, IndexError, OverflowError) as exc:
        reason = str(exc) or type(exc).__name__
        image = None
    if image is None:
        return Projection(None, (), False, False, ASSUMPTIONS, SOURCE,
            qualification=INSUFFICIENT_PUBLIC_INPUT, model_id=MODEL_ID, reason=reason)
    return Projection(image, tuple(v.receiver for v in image.views), True, False,
        ASSUMPTIONS, SOURCE + ': score bin + source serialization/propagation + declared policy holds',
        qualification=DECLARED_MODEL_IMAGE, model_id=MODEL_ID,
        scope='OBSERVED_ANCHOR_DECISION_CLOSURE_WITH_EXPLICIT_EXTERNAL_BOUNDARY')


def consequence(frame, actions, delivery=None, *, rules=None):
    try:
        state, image, cost, detail, reason = _advance(frame, actions, delivery, rules or {})
    except (Missing, KeyError, TypeError, IndexError, OverflowError) as exc:
        return Consequence(None, None, None, None, False, 'MODELED_ANCHOR_PACKET_SECONDS',
            ASSUMPTIONS, (dict(reason=str(exc)),), scope='DECLARED_MODEL_ONLY')
    if reason and reason.startswith('ANCHOR_LEFT_PUBLIC_DECISION_CLOSURE:'):


        return Consequence(None, None, None, None, False, 'MODELED_ANCHOR_PACKET_SECONDS',
            ASSUMPTIONS, (detail,), scope='DECLARED_MODEL_ONLY')
    return Consequence(cost, cost, None, None, True, 'MODELED_ANCHOR_PACKET_SECONDS',
        ASSUMPTIONS, (detail,), scope='DECLARED_MODEL_ONLY')
