from __future__ import annotations

import copy
import math
from dataclasses import replace

from .public_model import (Frame, Projection, Consequence, DECLARED_MODEL_IMAGE,
                          INSUFFICIENT_PUBLIC_INPUT)

MODEL_ID = 'EDGE_DECLARED_FIFO_FLIGHT_SERVICE_V2'
ASSUMPTIONS = (
    'CURRENT_OBSERVED_REAL_TASK_ANCHORS_ONLY',
    'OTHER_OCCUPANCY_IS_ANONYMOUS_LOCAL_COMMITTED_8E7_WORK',
    'ONE_ANONYMOUS_JOB_CURRENT_IF_PRESENT_REMAINDER_FIFO_BEFORE_KNOWN_HEAD',
    'NO_NEW_ARRIVALS_NO_UNOBSERVED_INFLIGHT_NO_EXPIRY_IN_FINITE_PREFIX',
    'STATIC_PUBLIC_TOPOLOGY_CAPACITY_POWER_BANDWIDTH',
    'JOINT_DISPATCH_THEN_DUE_ARRIVALS_THEN_ONE_CYCLE_FIFO_SERVICE',
    'SIMULTANEOUS_ARRIVALS_ORDERED_BY_DISPATCH_SOURCE_THEN_ANCHOR',
    'LEGAL_NEXT_BARRIER_REFRESH_REPLACES_ALL_RECEIVED_COPIES',
    'UNOBSERVED_TASK_AGE_REPLACED_BY_COMMON_PUBLIC_ORIGIN_FOR_MODEL_COST_ONLY',
    'TERMINAL_CLEARANCE_CONTINUES_KNOWN_FLIGHTS_AND_FIFO_WITHOUT_FURTHER_OFFLOAD',
    'DECLARED_WORLD_ONLY_NOT_UNIQUE_PHYSICAL_FUTURE',
)
PROOF = ('BasicWorker.offloadInstructions/selectNextAvailableTask/nextCycle; '
         'AbstractWorker.getNextTaskInfo/getTotalNumberOfTasksInNode; '
         'Task.addProgress; ScaleTransportDelay.send; MaxCapacityTransport '
         'and fixed WirelessSNR bandwidth patch; edge_runtime.JavaPeerSim.views. '
         'Unobserved contents and event tie order completed by explicit assumptions.')


class MissingPublicInput(ValueError):
    pass


def _need(condition, reason):
    if not condition:
        raise MissingPublicInput(reason)


def _finite(value, name, *, positive=False):
    _need(type(value) in (int, float) and math.isfinite(value), name + '_NOT_FINITE')
    _need(value > 0 if positive else value >= 0, name + '_OUT_OF_RANGE')
    return float(value)


def _count(node):
    return len(node['queue']) + int(node['current'] is not None)


def _work(node):
    return math.fsum(job['remaining'] for job in node['queue']) + (
        node['current']['remaining'] if node['current'] is not None else 0.)


def _load(frame):
    _need(frame.public.get('environment') == 'edge', 'WRONG_ENVIRONMENT')
    expected = frame.public.get('controller_ids')
    actual = [v.receiver for v in frame.views]
    _need(expected is not None and len(expected) == 14 and set(expected) == set(actual)
          and len(actual) == len(set(actual)), 'COMPLETE_14_CONTROLLER_SCOPE_REQUIRED')
    old = frame.public.get('edge_model_state')
    if old is not None:
        _need(old.get('model_id') == MODEL_ID and old.get('clock') == frame.cycle,
              'MODEL_STATE_IDENTITY_OR_CLOCK_MISMATCH')
        _need(old.get('depth', 4) <= 3, 'FINITE_MODEL_PREFIX_LIMIT')
        return copy.deepcopy(old)
    nodes = {}; counts = {}; anchors = {}
    for view in frame.views:
        row = frame.public['receivers'][view.receiver]
        mapping = row['action_nodes']
        _need(len(view.observation) == 10 + 4*len(mapping) and mapping[0] == view.receiver,
              'NATIVE_INPUT_LAYOUT_OR_LOCAL_ACTION_MISMATCH')
        queues = row.get('queue_observations')
        _need(isinstance(queues, dict) and set(queues) == set(mapping), 'CLEAN_QUEUE_COPY_COVERAGE_REQUIRED')
        for node_id in mapping:
            capacity = _finite(row['capacities'][node_id], 'CAPACITY', positive=True)
            _need(capacity.is_integer(), 'INTEGER_CAPACITY_REQUIRED')
            power = _finite(row['powers'][node_id], 'POWER', positive=True)
            coordinates = row['coordinates'][node_id]
            _need(len(coordinates) == 2 and all(type(x) in (int,float) and math.isfinite(x) for x in coordinates),
                  'PUBLIC_COORDINATES_REQUIRED')
            spec = dict(capacity=int(capacity), power=power, coordinates=list(coordinates))
            if node_id in nodes:
                _need(all(nodes[node_id][k] == v for k,v in spec.items()), 'CONFLICTING_PUBLIC_NODE_CONSTANTS')
            else:
                nodes[node_id] = dict(spec, queue=[], current=None)
            u = _finite(queues[node_id], 'CLEAN_QUEUE')
            n = u*capacity
            _need(u <= 1 and abs(n-round(n)) <= 1e-7, 'INTEGER_PUBLIC_QUEUE_OCCUPANCY_REQUIRED')
            n = int(round(n))
            _need(node_id not in counts or counts[node_id] == n, 'CONFLICTING_CLEAN_QUEUE_REPORTS')
            counts[node_id] = n
        _need(abs(view.observation[0]*row['own_capacity']-counts[view.receiver]) <= 1e-7,
              'OWN_QUEUE_REPORT_MISMATCH')
        context = row.get('context_id')
        if context is not None:
            _need(context not in anchors, 'DUPLICATE_CURRENT_TASK_ANCHOR')
            task = row.get('task')
            _need(isinstance(task, dict), 'CURRENT_TASK_FIELDS_REQUIRED')
            instructions = _finite(task['instructions'], 'INSTRUCTIONS', positive=True)
            progress = _finite(task['progress'], 'PROGRESS')
            _need(progress < instructions, 'CURRENT_QUEUED_TASK_ALREADY_COMPLETE')
            mb = _finite(task['input_size_native_mb'], 'INPUT_MB', positive=True)
            bits = _finite(task['input_bits'], 'INPUT_BITS', positive=True)
            _need(bits == mb*8e6 and task['task_size_unit'] == 'NATIVE_DECIMAL_MB', 'NATIVE_MB_BIT_UNIT_MISMATCH')
            _need(counts[view.receiver] >= 1, 'ANCHOR_WITHOUT_QUEUE_OCCUPANCY')
            anchors[context] = dict(origin=view.receiver, instructions=instructions,
                input_size_native_mb=mb,input_bits=bits,
                output_size_native_mb=_finite(task['output_size_native_mb'],'OUTPUT_MB'),
                status='QUEUED',completed_at=None)
    _need(len(nodes) == 19, 'COMPLETE_19_WORKER_PUBLIC_COVERAGE_REQUIRED')
    for node_id, node in nodes.items():
        names = [name for name,a in anchors.items() if a['origin'] == node_id]
        _need(len(names) <= 1, 'MULTIPLE_CURRENT_HEADS_FOR_NODE')
        anonymous = counts[node_id] - len(names)
        jobs = [dict(anchor=None,remaining=8e7,local=True) for _ in range(anonymous)]
        if jobs:
            node['current'] = jobs.pop(0)
        node['queue'] = jobs
        if names:
            name = names[0]
            task = frame.public['receivers'][node_id]['task']
            node['queue'].append(dict(anchor=name,remaining=task['instructions']-task['progress'],local=False))
    return dict(model_id=MODEL_ID,origin_cycle=frame.cycle,clock=frame.cycle,depth=0,
                nodes=nodes,anchors=anchors,flights=[],events=[])


def _transport(frame, state, source, target, job):
    row = frame.public['receivers'][source]
    x = next(v.observation for v in frame.views if v.receiver == source)
    bandwidth = _finite(x[4]*2e6, 'BANDWIDTH_HZ', positive=True)
    ptx = float(x[5])*20.
    _need(math.isfinite(ptx), 'TRANSMISSION_POWER_NOT_FINITE')
    left,right=state['nodes'][source]['coordinates'],state['nodes'][target]['coordinates']
    distance=math.hypot(left[0]-right[0],left[1]-right[1])
    if distance == 0:
        return 1
    wavelength=3e8/2.4e9
    noise=-174.+10.*math.log10(bandwidth)
    gain=10.*math.log10(wavelength*wavelength/(16.*math.pi*math.pi))-20.*math.log10(distance)
    snr=(ptx+gain-noise)/10.

    capacity=bandwidth*(snr*math.log2(10.) if snr>100. else math.log2(1.+10.**snr))
    _need(capacity > 0 and math.isfinite(capacity), 'FINITE_LINK_CAPACITY_REQUIRED')
    seconds=state['anchors'][job['anchor']]['input_bits']/capacity
    return max(1, math.floor(seconds+.5))


def _advance(frame, actions, *, for_consequence=False):
    state=_load(frame)
    _need(frame.cycle < frame.H if for_consequence else frame.cycle < frame.H-1,
          'NO_NEXT_REPORT_PERIOD')


    _need(state['depth'] < (4 if for_consequence else 3), 'FINITE_MODEL_PREFIX_LIMIT')
    _need(set(actions) == {v.receiver for v in frame.views}, 'COMPLETE_JOINT_ACTION_REQUIRED')
    events=[]
    for view in frame.views:
        action=actions[view.receiver]
        _need(type(action) is int and 0<=action<len(view.action_mask) and view.action_mask[action],
              'ILLEGAL_PUBLIC_ACTION')
        node=state['nodes'][view.receiver]
        if action == 0:


            if node['queue']:
                node['queue'][0]['local']=True
            continue
        eligible=next((i for i,j in enumerate(node['queue']) if not j['local']),None)
        _need(eligible is not None, 'EXTERNAL_ACTION_WITHOUT_KNOWN_QUEUED_ANCHOR')
        job=node['queue'].pop(eligible)
        _need(job['anchor'] == frame.public['receivers'][view.receiver]['context_id'],
              'PUBLIC_ANCHOR_CURSOR_MISMATCH')
        target=frame.public['receivers'][view.receiver]['action_nodes'][action]
        delay=_transport(frame,state,view.receiver,target,job)
        state['flights'].append(dict(source=view.receiver,target=target,job=job,
                                    due=frame.cycle+delay))
        state['anchors'][job['anchor']]['status']='IN_FLIGHT'
        events.append(dict(kind='DISPATCH',anchor=job['anchor'],source=view.receiver,target=target,delay=delay))
    state['events']=events
    _physics(state,frame.cycle+1)
    state['depth']+=1
    return state


def _physics(state,now):
    events=state['events']
    pending=[]
    for flight in sorted(state['flights'],key=lambda f:(f['due'],int(f['source']),f['job']['anchor'])):
        if flight['due']>now:
            pending.append(flight);continue
        target=state['nodes'][flight['target']]; job=flight['job']
        if _count(target)>=target['capacity']:
            state['anchors'][job['anchor']]['status']='DROPPED'
            events.append(dict(kind='DROP',anchor=job['anchor'],node=flight['target']))
        else:
            target['queue'].append(job)
            state['anchors'][job['anchor']]['status']='QUEUED'
            events.append(dict(kind='ARRIVAL',anchor=job['anchor'],node=flight['target']))
    state['flights']=pending
    for node_id,node in state['nodes'].items():
        available=node['power']
        while available>0:
            if node['current'] is None:
                if not node['queue']:break
                node['current']=node['queue'].pop(0)
            job=node['current']; used=min(available,job['remaining'])
            available-=used;job['remaining']-=used
            if job['remaining'] <= 0:
                if job['anchor'] is not None:
                    state['anchors'][job['anchor']].update(status='COMPLETED',completed_at=now)
                    events.append(dict(kind='COMPLETION',anchor=job['anchor'],node=node_id))
                node['current']=None
            elif job['anchor'] is not None:
                state['anchors'][job['anchor']]['status']='PROCESSING'
    state.update(clock=now,events=events)


def _render(frame,state):


    report_template=next((r for v in frame.views for r in v.reports),None)
    public=copy.deepcopy(frame.public);public['cycle']=state['clock'];public['edge_model_state']=state
    public['closed_scope']={'receivers':[v.receiver for v in frame.views],
        'workers':sorted(state['nodes'],key=int),'external_boundary':'NO_NEW_ARRIVALS_OR_UNSEEN_FLIGHTS_DECLARED'}
    output=[]
    for old in frame.views:
        row=public['receivers'][old.receiver];node=state['nodes'][old.receiver]
        job=next((j for j in node['queue'] if not j['local']),None)
        _need(job is None or job['anchor'] is not None, 'ANONYMOUS_NEXT_CONTEXT_NOT_IDENTIFIED')
        context=None if job is None else job['anchor']
        task=None
        if context is not None:
            anchor=state['anchors'][context]
            task=dict(instructions=anchor['instructions'],progress=anchor['instructions']-job['remaining'],
                input_size_native_mb=anchor['input_size_native_mb'],input_bits=anchor['input_bits'],
                output_size_native_mb=anchor['output_size_native_mb'],task_size_unit='NATIVE_DECIMAL_MB')
        x=list(old.observation[:6]);x[0]=_count(node)/node['capacity']
        x.extend([0.,0.,0.,0.] if task is None else [task['instructions']/8e7,task['progress']/8e7,
                    task['input_size_native_mb']/150.,task['output_size_native_mb']/150.])
        specs=[];queues={}
        for slot,sender in enumerate(row['action_nodes']):
            neighbour=state['nodes'][sender];u=_count(neighbour)/neighbour['capacity'];queues[sender]=u
            distance=math.dist(node['coordinates'],neighbour['coordinates'])
            index=len(x);x.extend([u,1.-u,neighbour['power']/88e6,distance/100.])
            if context is not None and sender!=old.receiver:specs.append((sender,slot,u,index))
        reports=[];metadata=[]
        for sender,slot,u,index in specs:
            jac=[(0.,)]*len(x);jac[index]=(1.,);jac[index+1]=(-1.,)
            offsets=[None]*len(x);offsets[index]=0.;offsets[index+1]=1.
            if report_template is None:


                from tmc_net.attacks import ReportView
                report=ReportView(sender,str(slot),(u,),tuple(jac),tuple(offsets))
            else:
                report=replace(report_template,sender=sender,slot=str(slot),values=(u,),
                    input_jacobian=tuple(jac),input_offsets=tuple(offsets))
            reports.append(report)
            metadata.append(dict(sender=sender,slot=str(slot),clean_values=[u],current_values=[u],
                refresh_cycle=state['clock'],refresh_identity=[state['clock'],sender,str(slot)]))
        mask=tuple(context is not None or i==0 for i in range(len(row['action_nodes'])))
        row.update(context_id=context,task=task,observation=x,action_mask=list(mask),reports=metadata,
                   queue_observations=queues)
        output.append(replace(old,observation=tuple(x),action_mask=mask,reports=tuple(reports)))
    return Frame.make(output,public,state['clock'],frame.H,'edge',public['model_identity'])


def project(frame, actions, delivery=None, *, rules=None):
    try:
        state=_advance(frame,actions)
        projected=_render(frame,state)
        return Projection(projected,tuple(v.receiver for v in projected.views),True,False,
            ASSUMPTIONS,PROOF,qualification=DECLARED_MODEL_IMAGE,model_id=MODEL_ID,
            scope='ALL_14_CONTROLLERS_AND_PUBLIC_19_WORKER_DECLARED_CLOSURE')
    except (MissingPublicInput, KeyError, TypeError, IndexError) as exc:
        return Projection(None,(),False,False,ASSUMPTIONS,PROOF,
            qualification=INSUFFICIENT_PUBLIC_INPUT,model_id=MODEL_ID,
            reason=str(exc) or type(exc).__name__,scope='DECLARED_MODEL_INPUT_INCOMPLETE')


def _clearance(state,D,H):
    state=copy.deepcopy(state)
    end=min(H,state['origin_cycle']+math.ceil(D))
    while state['clock']<end and any(a['status'] not in ('COMPLETED','DROPPED') for a in state['anchors'].values()):
        state['events']=[]
        _physics(state,state['clock']+1)
    costs={}
    for name,anchor in state['anchors'].items():
        costs[name]=(min(D,anchor['completed_at']-state['origin_cycle'])
            if anchor['status']=='COMPLETED' else D)
    return costs,state


def consequence(frame, actions, delivery=None, *, rules=None):
    try:
        before=_load(frame)
        state=_advance(frame,actions,for_consequence=True)
        D=_finite((rules or {}).get('D',frame.public.get('D',100.)), 'D', positive=True)
        after_costs,terminal=_clearance(state,D,frame.H)
        previous,_=_clearance(before,D,frame.H) if 'edge_model_state' in frame.public else ({name:0. for name in state['anchors']},None)
        _need(set(previous)==set(after_costs),'COMMON_ANCHOR_COHORT_REQUIRED')
        details=[]
        for name,anchor in state['anchors'].items():
            details.append(dict(anchor=name,status_after_action=anchor['status'],
                status=terminal['anchors'][name]['status'],cost=after_costs[name]-previous[name],
                terminal_cost=after_costs[name],previous_terminal_cost=previous[name],
                source='FINITE_DECLARED_FIFO_FLIGHT_CLEARANCE_TELESCOPING',physical_completion='UNKNOWN',
                model_origin=state['origin_cycle'],model_horizon=min(frame.H,state['origin_cycle']+math.ceil(D))))
        total=math.fsum(x['cost'] for x in details)
        return Consequence(total,total,None,None,True,'DECLARED_KNOWN_ANCHOR_CLIPPED_COMPLETION_CYCLES',
            ASSUMPTIONS,tuple(details),scope='DECLARED_MODEL_ONLY')
    except (MissingPublicInput,KeyError,TypeError,IndexError) as exc:
        return Consequence(None,None,None,None,False,'DECLARED_KNOWN_ANCHOR_CLIPPED_COMPLETION_CYCLES',
            ASSUMPTIONS,({'reason':str(exc) or type(exc).__name__},),scope='DECLARED_MODEL_ONLY')
