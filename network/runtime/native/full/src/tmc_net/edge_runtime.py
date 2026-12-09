from __future__ import annotations

from collections import Counter
import datetime as dt
import json
import math
import os
from pathlib import Path
import socket
import shutil
import subprocess
import sys
import time
import urllib.request

from .metrics import Ledger
from .protocol import ReportCache


def _write(path, content):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(content, indent=2), encoding='utf-8')


def _topology(root):
    path = Path(root)/'vendor/upstream/peersim_agents/EetherTopologies/network_2_clusters.json'
    source = json.loads(path.read_text(encoding='utf-8'))
    nodes = list(source['nodes'].items())
    ids = {v['id']: i for i, (_, v) in enumerate(nodes)}
    neighbours = {i: [i] for i in range(len(nodes))}
    for raw, links in source['links']['neighbours'].items():
        i = ids[int(raw)]
        for other in links:
            j = ids[other]
            if j not in neighbours[i]: neighbours[i].append(j)
            if i not in neighbours[j]: neighbours[j].append(i)
    controllers = [i for i, (name, _) in enumerate(nodes) if 'rpi' in name or 'nuc' in name]
    sources = [i for i, (name, _) in enumerate(nodes) if 'rpi' in name]
    capacities = [int(v['capacity']['memory']//150_000_000) for _, v in nodes]
    powers = [v['capacity']['cpu_milis']*1000 for _, v in nodes]
    if len(nodes) != 19 or len(controllers) != 14 or len(sources) != 12:
        raise ValueError('Source topology does not match approved19workers/14controllers/12sources')
    return dict(path=path.relative_to(root).as_posix(), nodes=nodes, neighbours=neighbours,
                controllers=controllers, sources=sources, capacities=capacities, powers=powers)


def write_config(root, attempt, seed, horizon, *, arrival_lambda=.17, deadline=100, report_period=1):
    root, attempt = Path(root), Path(attempt)
    if (type(horizon) is not int or horizon <= 0 or not math.isfinite(arrival_lambda)
            or arrival_lambda <= 0 or deadline <= 0 or report_period != 1):
        raise ValueError('Finite Edge load, positive horizon/deadline and native one-cycle reports required')
    attempt.mkdir(parents=True, exist_ok=True)
    top = _topology(root)
    n = len(top['nodes'])
    values = {
        'SIZE': n, 'CYCLE': 1, 'CYCLES': horizon+1, 'random.seed': seed,
        'simulation.timebits': 16, 'MINDELAY':0, 'MAXDELAY':0, 'DROP':0,
        'CONTROLLERS': ';'.join(map(str,top['controllers'])), 'SCALE':1,
        'CLOUD_EXISTS':0, 'CLOUD_POS':'300,300', 'NO_LAYERS':n,
        'NO_NODES_PER_LAYERS':','.join(['1']*n), 'CLOUD_ACCESS':'0',
        'FREQS':','.join(map(str,top['powers'])), 'NO_CORES':','.join(['1']*n),
        'Q_MAX':','.join(map(str,top['capacities'])), 'VARIATIONS':','.join(['0']*n),
        'protocol.cld.no_vms':3, 'protocol.cld.VMProcessingPower':1e8,
        'init.Net1.r':50, 'protocol.mng.cycle':1,
        'protocol.clt.numberOfTasks':1, 'protocol.clt.weight':'1', 'protocol.clt.CPI':'1',
        'protocol.clt.T':'150', 'protocol.clt.I':'80000000', 'protocol.clt.taskArrivalRate':arrival_lambda,
        'schedules':';'.join([f'{arrival_lambda}-{horizon+1}']*len(top['sources'])),
        'protocol.clt.minDeadline':deadline, 'layersThatGetTasks':','.join(map(str,top['sources'])),
        'clientLayers':','.join(map(str,top['sources'])), 'clientIsSelf':1,
        'protocol.props.B':2, 'protocol.props.Beta1':.001, 'protocol.props.Beta2':4,
        'protocol.props.P_ti':20, 'RANDOMIZEPOSITIONS':'False', 'RANDOMIZETOPOLOGY':'False',
        'init.Net0.POSITIONS':';'.join(','.join(map(str,node['coordinates'])) for _,node in top['nodes']),
        'init.Net1.TOPOLOGY':';'.join(','.join(map(str,[i]+[j for j in top['neighbours'][i] if j != i])) for i in range(n)),
        'MANUAL_CONFIG':'True', 'MANUAL_CORES':';'.join(['1']*n),
        'MANUAL_FREQS':';'.join(map(str,top['powers'])),
        'MANUAL_QMAX':';'.join(map(str,top['capacities'])),
        'protocol.urt.channelTypes':'PeersimSimulator.peersim.env.Transport.WirelessSNR',
        'protocol.urt.channelTypesBetweenLayers':';'.join([','.join(['0']*n)]*n),
        'protocol.urt.SNR':45, 'protocol.wrk.energyCostComm':10, 'protocol.wrk.energyCostComp':1,
    }
    base = root/'vendor/upstream/peersim_environment/src/peersim-gym/peersim_gym/envs/configs/config-basic-BASE.txt'
    native = base.read_text().replace('init.sch.randstart','')
    path = attempt/'peersim.cfg'
    path.write_text('\n'.join(f'{k} {v}' for k,v in values.items())+'\n'+native, encoding='utf-8')
    _write(attempt/'resolved_parameters.json', dict(native=values, workers=n, controllers=top['controllers'],
           task_sources=top['sources'], queue_capacity=top['capacities'], frequency=top['powers'],
           task_size_unit='nativeMB:150 ->150000000bytes ->1200000000bits', bandwidth='nativeMHz:2 ->2000000Hz',
           evaluation_horizon=horizon, barrier_at_horizon_has_no_action=True,
           source_topology=top['path'], native_reward=dict(utility=2,exec=20,comm=20,queue=20,overload=150,no_op=0)))
    return path, top


def preflight(root):
    root=Path(root)
    blockers=[]
    if not (root/'runtime/edge/tmc-peersim.jar').is_file(): blockers.append('compiled source-bound Java PeerSim JAR missing')
    try: _java(root)
    except FileNotFoundError as e: blockers.append(str(e))
    try: _topology(root)
    except Exception as e: blockers.append(str(e))
    frozen=root/'runs/pilot/checkpoints/edge/victim_frozen.pt'
    return dict(ready=not blockers and frozen.is_file(), can_train=not blockers,
                blockers=blockers+([] if frozen.is_file() else ['frozen genuine-trajectory victim missing']),
                simulator='Java PeerSim', checkpoint=frozen.relative_to(root).as_posix())


def _java(root):
    executable='java.exe' if os.name=='nt' else 'java'
    bundled=next((Path(root)/'tools/edge_runtime').glob('jdk-17*/bin/'+executable),None)
    if bundled: return bundled
    external=Path(os.environ.get('JAVA_HOME',''))/'bin'/executable
    if external.is_file(): return external
    found=shutil.which(executable)
    if found: return Path(found)
    raise FileNotFoundError('Java17 missing; use a local JAVA_HOME or project tools runtime')


_LINUX_JAVA_CHILD_BOOTSTRAP='''import ctypes, os, signal, sys
expected_parent=int(sys.argv[1])
libc=ctypes.CDLL(None,use_errno=True)
libc.prctl.argtypes=[ctypes.c_int,ctypes.c_ulong,ctypes.c_ulong,ctypes.c_ulong,ctypes.c_ulong]
libc.prctl.restype=ctypes.c_int
if libc.prctl(1,signal.SIGTERM,0,0,0)!=0:
    raise OSError(ctypes.get_errno(),"PR_SET_PDEATHSIG failed")
if os.getppid()!=expected_parent:
    os._exit(125)
os.execv(sys.argv[2],sys.argv[2:])
'''


def _java_child_command(command):


    if sys.platform.startswith('linux'):
        return [sys.executable,'-c',_LINUX_JAVA_CHILD_BOOTSTRAP,str(os.getpid()),*command], 'LINUX_PR_SET_PDEATHSIG_SIGTERM'
    return command, 'EXACT_CHILD_HANDLE_ONLY'


def _application_lock_fds():
    raw = os.environ.get('TMC_APP_LOCK_FDS', '')
    if not raw:
        return ()
    if os.name != 'posix':
        raise RuntimeError('Application inherited file locks require POSIX')
    descriptors = tuple(int(value) for value in raw.split(','))
    if (len(descriptors) > 8 or len(set(descriptors)) != len(descriptors)
            or any(value < 3 for value in descriptors)):
        raise ValueError('Invalid exact inherited application lock descriptors')
    for descriptor in descriptors:
        os.fstat(descriptor)
    return descriptors


def _own_child_identity(pid):
    base = Path('/proc') / str(pid)
    before = (base / 'stat').read_text().rsplit(')', 1)[1].split()
    command = [value.decode(errors='replace') for value in
               (base / 'cmdline').read_bytes().split(b'\0') if value]
    after = (base / 'stat').read_text().rsplit(')', 1)[1].split()
    if (before[1], before[19]) != (after[1], after[19]):
        raise RuntimeError('Edge child identity changed during /proc observation')
    return dict(pid=pid, parent_pid=int(after[1]), start_ticks=int(after[19]),
                cmdline=command, state=after[0])


class JavaPeerSim:
    def __init__(self, root, attempt, seed, horizon, release_config=None):
        self.root,self.attempt=Path(root),Path(attempt)
        self.release_config=release_config or {}
        jar=self.root/'runtime/edge/tmc-peersim.jar'
        compact = release_config is not None and release_config.get('mode') == 'server_compact'
        if release_config is not None:
            if (release_config.get('mode') not in ('pilot_fix','server_compact') or not release_config.get('edge_response_snapshot')
                    or (not compact and release_config.get('edge_arrival_lambda')!=.17)):
                raise ValueError('Explicit supported Edge pilot-fix configuration required')
            jar=(self.root/release_config['edge_java_jar']).resolve()
            if not jar.is_relative_to((self.root/'runtime/edge_fix').resolve()) or not jar.is_file():
                raise ValueError('Independent project-local snapshot jar required')
        self.attempt.mkdir(parents=True, exist_ok=True)
        self.horizon=horizon
        self.arrival_lambda=self.release_config.get('edge_arrival_lambda',.17)
        config,self.top=write_config(self.root,self.attempt,seed,horizon,
            arrival_lambda=self.arrival_lambda,deadline=self.release_config.get('D',100),
            report_period=self.release_config.get('report_period',1))
        self.ledger_path=self.attempt/'objects.jsonl'
        if self.ledger_path.exists(): raise FileExistsError('Attempt ledger already exists')
        java=_java(self.root)
        with socket.socket() as probe:
            probe.bind(('127.0.0.1',0)); port=probe.getsockname()[1]
        self.url=f'http://127.0.0.1:{port}'
        temporary = self.attempt / 'tmp'
        temporary.mkdir(exist_ok=True)
        command=[str(java),'-XX:ErrorFile='+str(self.attempt/'hs_err_pid%p.log'),'-XX:ActiveProcessorCount=1','-Xmx384m',f'-Djava.io.tmpdir={temporary}',
                 f'-Dtmc.ledger={self.ledger_path}', '-jar',str(jar),
                 str(config),'--server.address=127.0.0.1',f'--server.port={port}',
                 '--spring.main.banner-mode=off','--logging.level.root=WARN','--server.tomcat.threads.max=2']
        self.log=(self.attempt/'java.log').open('w',encoding='utf-8')
        env=os.environ.copy()
        env['TEMP']=env['TMP']=env['TMPDIR']=str(temporary)
        flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=='nt' else 0
        child_command,child_lifetime_guard=_java_child_command(command)
        try:
            self.process=subprocess.Popen(child_command,cwd=self.attempt,env=env,stdout=self.log,stderr=subprocess.STDOUT,
                creationflags=flags,pass_fds=_application_lock_fds())
        except BaseException:
            self.log.close()
            raise
        self.process_receipt=dict(project='TMC_NETWORK_PILOT',root=str(self.root),pid=self.process.pid,
            started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),command=command,port=port,
            child_command=child_command,child_lifetime_guard=child_lifetime_guard,parent_pid=os.getpid())
        if release_config is not None:
            self.process_receipt['release_config']=release_config
        try:
            _write(self.attempt/'java_process.json',self.process_receipt)
            self._publish_child_identity(pending_exec=True)
            deadline=time.monotonic()+70
            while time.monotonic()<deadline:
                if self.process.poll() is not None: raise RuntimeError(f'Java exited{self.process.returncode}: {self.attempt / "java.log"}')
                try:
                    if self.request('/up',timeout=2): break
                except (OSError,ValueError): pass
                time.sleep(.1)
            else: raise TimeoutError('Java readiness70s; real error retained in java.log')
            self._publish_child_identity(pending_exec=False)
            self.state=self.request('/state')
            self.neighbours=self.request('/NeighbourData')['neighbourMatrix']
            self._validate()
        except BaseException as exc:
            self._record_child_startup_failure(exc)
            self.close(); raise

    def _record_child_startup_failure(self, error):
        context = dict(getattr(self, '_child_identity_context', {}))
        context.update(
            revision='EDGE_CHILD_STARTUP_WAIT_R1_20261106',
            observed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            error_type=type(error).__name__, error=str(error),
            pid=getattr(getattr(self, 'process', None), 'pid', None),
            expected_parent_pid=os.getpid(),
            expected_java_command=getattr(self, 'process_receipt', {}).get('command'),
            expected_bootstrap_command=getattr(self, 'process_receipt', {}).get('child_command'),
            physical_initialization_complete=False,
            diagnostic_only=True)
        try:
            context['returncode_before_cleanup'] = self.process.poll()
        except Exception as exc:
            context['returncode_read_error'] = repr(exc)
        try:
            with (self.attempt / 'java.log').open('rb') as stream:
                stream.seek(0, os.SEEK_END)
                size = stream.tell()
                stream.seek(max(0, size - 16384))
                context['java_log_tail'] = stream.read().decode('utf-8', errors='replace')
                context['java_log_tail_only'] = size > 16384
        except OSError as exc:
            context['java_log_read_error'] = repr(exc)
        try:
            _write(self.attempt / 'child_startup_failure.json', context)
        except Exception as exc:
            print('Edge startup diagnostic write failed: ' + repr(exc), file=sys.stderr, flush=True)

    def _publish_child_identity(self,*,pending_exec):
        if sys.platform!='linux':
            return
        started = time.monotonic()
        deadline = started + 5.0
        stage = 'before_java_ready' if pending_exec else 'after_java_ready'
        expected_java = list(self.process_receipt['command'])
        expected_bootstrap = list(self.process_receipt['child_command'])
        samples = []
        reads = 0
        expected_ticks = getattr(self, '_proven_child_start_ticks', None)
        reason = 'NOT_OBSERVED'

        def fail(message):
            self._child_identity_context.update(
                outcome='FAILED', reason=message,
                elapsed_seconds=time.monotonic()-started)
            raise RuntimeError(message + '; see ' + str(self.attempt/'java.log') +
                               ' and child_startup_failure.json')

        self._child_identity_context = dict(
            stage=stage, max_wait_seconds=5.0, reads=0,
            observed_transitions=samples, expected_start_ticks=expected_ticks)
        while True:
            returncode = self.process.poll()
            if returncode is not None:
                fail('Edge Java/bootstrap exited before identity publication '
                     '(stage=' + stage + ', returncode=' + str(returncode) + ')')
            reads += 1
            try:
                owner = _own_child_identity(self.process.pid)
            except (OSError, ValueError, IndexError) as exc:
                owner = None
                reason = type(exc).__name__ + ': ' + str(exc)
                observation = dict(reason=reason)
            except RuntimeError as exc:
                fail(str(exc))
            else:
                observation = dict(owner)
                self._child_identity_context['last_observation'] = observation
                if owner.get('pid') != self.process.pid or owner.get('parent_pid') != os.getpid():
                    fail('Edge child parent/PID mismatch; refusing another process')
                ticks = owner.get('start_ticks')
                if not isinstance(ticks, int) or isinstance(ticks, bool) or ticks <= 0:
                    reason = 'INVALID_START_TICKS'
                elif expected_ticks is not None and ticks != expected_ticks:
                    fail('Edge child start time changed; refusing PID reuse')
                else:
                    if expected_ticks is None:
                        expected_ticks = ticks
                        self._proven_child_start_ticks = ticks
                    command = owner.get('cmdline') or []
                    reason = ('CHILD_EXITING' if owner.get('state') in ('Z','X','x')
                              else 'EMPTY_CMDLINE' if not command
                              else 'EXPECTED_COMMAND_NOT_VISIBLE_YET')
                    command_ok = (command == expected_java or
                                  (pending_exec and command == expected_bootstrap))
                    if owner.get('state') not in ('Z','X','x') and command_ok:
                        returncode = self.process.poll()
                        if returncode is not None:
                            fail('Edge child exited during identity verification '
                                 '(returncode=' + str(returncode) + ')')
                        self._child_identity_context.update(
                            outcome='VERIFIED', reads=reads, last_observation=owner,
                            expected_start_ticks=expected_ticks,
                            elapsed_seconds=time.monotonic()-started)
                        import hashlib
                        _write(self.attempt/'native_child.json',dict(owner,
                            engineering_revision='2RACE_APPLICATIONS_R1',
                            startup_identity_revision='EDGE_CHILD_STARTUP_WAIT_R1_20261106',
                            runtime_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                            asset_root=str(self.root), output=str(self.attempt),
                            role='java_peersim_child',pending_exec=bool(pending_exec),
                            inherited_lock_fds=list(_application_lock_fds()),
                            parent_death_signal='SIGTERM',
                            identity_observation_reads=reads,
                            identity_wait_seconds=time.monotonic()-started))
                        return
                observation['reason'] = reason
            if not samples or samples[-1] != observation:
                if len(samples) == 20:
                    samples.pop(0)
                samples.append(observation)
            self._child_identity_context.update(
                reads=reads, last_observation=observation,
                expected_start_ticks=expected_ticks,
                elapsed_seconds=time.monotonic()-started)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                fail('Edge child identity not verifiable after bounded 5s observation '
                     '(stage=' + stage + ', reason=' + reason + ')')
            time.sleep(min(.05, remaining))

    def request(self,path,payload=None,timeout=30):
        body=None if payload is None else json.dumps(payload).encode()
        request=urllib.request.Request(self.url+path,data=body,headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(request,timeout=timeout) as response:
            return json.load(response)

    def _validate(self):
        global_state=self.state['state']['globalState']
        if len(global_state['nodeIds'])!=19 or len(self.state['state']['observedState'])!=14:
            raise AssertionError('Actual Java node/controller counts disagree')
        if global_state['processingPowers']!=self.top['powers']:
            raise AssertionError('Actual Java processing powers disagree')
        if global_state['noCores']!=[1]*19: raise AssertionError('Actual cores disagree')
        _write(self.attempt/'initial_state_private.json',self.state)
        _write(self.attempt/'actual_topology.json',self.neighbours)

    def step(self,actions):
        result=self.request('/action',[dict(type='basic',controllerId=int(i),neighbourIndex=int(a)) for i,a in actions.items()])
        self.state=self.request('/state')
        return result,self.state

    def close(self):
        if getattr(self,'_closed',False): return
        self._closed=True
        if hasattr(self,'process') and self.process.poll() is None:

            self.process.terminate()
            try: self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill(); self.process.wait(timeout=5)
        if hasattr(self,'log'): self.log.close()
        if hasattr(self,'process_receipt'):
            self.process_receipt.update(stopped_utc=dt.datetime.now(dt.timezone.utc).isoformat(),exit_code=self.process.returncode)
            _write(self.attempt/'java_process.json',self.process_receipt)

    def views(self,cache,cycle,refresh=True):
        from .attacks import ReceiverView,ReportView
        if refresh: cache.begin_cycle(cycle)
        raw=self.state['state']
        queues=raw['globalState']['Q']
        output=[]
        for observed in raw['observedState']:
            receiver=int(observed['nodeId']); neighbours=self.neighbours[receiver]
            task=observed['nextTask']
            context=task is not None and task.get('id')!='dummy' and not task.get('processedLocally',False)
            position=observed['position']
            x=[queues[receiver]/self.top['capacities'][receiver],observed['processingPower']/88e6,
               position['X']/100,position['Y']/100,observed['bandwidth']/2,observed['transmissionPower'][0]/20]
            x.extend([0 if not context else task.get(field,0)/scale for field,scale in
                      [('totalInstructions',8e7),('progress',8e7),('inputSizeBytes',150),('outputSizeBytes',150)]])
            report_specs=[]
            for slot,sender in enumerate(neighbours):
                actual=queues[sender]/self.top['capacities'][sender]
                if not 0<=actual<=1:
                    raise ValueError('Actual Java queue outside configured capacity; do not conceal with report clipping')
                if sender!=receiver:
                    if refresh: cache.refresh(receiver,sender,slot,(actual,))
                    u=cache.read(receiver,sender,slot)[0]
                    report_specs.append((sender,slot,u,len(x)))
                else: u=actual
                sx,sy=self.top['nodes'][sender][1]['coordinates']
                rx,ry=self.top['nodes'][receiver][1]['coordinates']
                x.extend([u,1-u,self.top['powers'][sender]/88e6,math.hypot(sx-rx,sy-ry)/100])
            reports=[]
            if context:
                for sender,slot,u,index in report_specs:
                    jac=[[0.] for _ in x]; jac[index]=[1.]; jac[index+1]=[-1.]
                    offsets=None
                    if getattr(self,'release_config',{}).get('decode_version')=='EXACT_REPORT_DECODE_V3':
                        offsets=[None]*len(x); offsets[index]=0.; offsets[index+1]=1.
                        offsets=tuple(offsets)
                    reports.append(ReportView(str(sender),str(slot),(u,),tuple(map(tuple,jac)),offsets))
            mask=tuple(context or i==0 for i in range(len(neighbours)))
            output.append(ReceiverView(str(receiver),tuple(x),mask,tuple(reports)))
        return tuple(output)


def _native_rewards(before, results, top, components=None, *, arrival_lambda=.17):
    observed={str(v['nodeId']):v for v in before['state']['observedState']}
    rewards={}
    for row in results:
        key=str(row['srcId']); src=int(key); old=observed[key]
        if not row['success']:
            if components is not None: components[key]=dict(reason='unsuccessful_action',reward=-2.)
            rewards[key]=-2.; continue
        wi=row['wi']; dst=int(wi['id']); local=src==dst
        ql=old['queueSize']; qo=wi['queueSize']; pl=top['powers'][src]; po=top['powers'][dst]
        if ql<1:
            if components is not None: components[key]=dict(reason='empty_local_queue',ql=ql,qo=qo,reward=0.)
            rewards[key]=0.; continue
        expected_l=max(0,min(top['capacities'][src],(ql if local else max(ql-1,0)) + (arrival_lambda if src in top['sources'] else 0)-pl/8e7))
        expected_o=max(0,min(top['capacities'][dst],(qo if local else qo+1) + (arrival_lambda if dst in top['sources'] else 0)-po/8e7))
        waiting=max(ql-1,0)*8e7/pl+(0 if local else qo/po)
        execution=8e7/po-8e7/pl
        distance=row['distance']; comm=0.
        if distance and not local:
            wavelength=3e8/2.4e9
            noise=-174+10*math.log10(2e6)
            gain=10*math.log10(wavelength*wavelength/(16*math.pi*math.pi))-20*math.log10(distance)
            capacity=2e6*math.log2(1+10**((20+gain-noise)/10))
            comm=150*8e6/capacity
        capacity=top['capacities'][src if local else dst]
        expected=expected_l if local else expected_o
        overload=-math.log10(max((capacity-expected)/capacity,.001))*150
        rewards[key]=2-(min(waiting,40)+min(max(execution,-40),40)+min(comm,40)+overload)
        if components is not None:
            components[key]=dict(source=src,destination=dst,ql=ql,qo=qo,pl=pl,po=po,local=local,
                expected_local=expected_l,expected_destination=expected_o,waiting=waiting,execution=execution,
                communication=comm,overload=overload,waiting_capped=min(waiting,40),
                execution_capped=min(max(execution,-40),40),communication_capped=min(comm,40),reward=rewards[key])
    return rewards


def _reward_trace(stream, cycle, before, results, after, actions, components):
    if stream is None: return
    stream.write(json.dumps(dict(cycle=cycle,before_barrier=before['info']['currentCycle'],
        after_barrier=after['info']['currentCycle'],actions=actions,
        before_observed=before['state']['observedState'],frozen_action_response=results,
        components=components,component_sum=sum(v['reward'] for v in components.values()),
        response_snapshot='IMMUTABLE_JSON_BEFORE_UNPAUSE'))+'\n')
    stream.flush()


def _summary(ledger_path,task):
    ledger=Ledger(0,task['measure_end'],task['D'])
    counts=Counter()
    for line in Path(ledger_path).read_text().splitlines():
        row=json.loads(line)
        if row['event']=='generated':
            ledger.generate(row['id'],row['time'],row['source']); counts[row['source']]+=1
        else: ledger.event(row['id'],row['event'],row['time'])
    return dict(**ledger.summary(task['horizon']),all_generated=len(ledger.objects),generated_by_source=dict(counts))


def _frozen(root):
    from .edge_victim import PeerDDQN
    model,_=PeerDDQN.load(Path(root)/'runs/pilot/checkpoints/edge/victim_frozen.pt')
    if not model.frozen or not all(v>0 for v in model.updates.values()):
        raise RuntimeError('Genuine trained frozen victim required')
    return model


class _EdgeCloseoutObserver:
    def __init__(self, folder, model):
        self.model=model; self.cycle=-1; self.query_sequence=0; self.backward_sequence=0; self.victim_sequence=0
        self.victim_phase=False; self.handles=[]
        self.streams={key:(Path(folder)/name).open('x',encoding='utf-8') for key,name in {
            'query':'model_query_evidence.jsonl','backward':'model_backward_evidence.jsonl',
            'victim':'victim_input_evidence.jsonl','report':'report_evidence.jsonl',
            'timing':'timing_evidence.jsonl'}.items()}
        for receiver,network in model.online.items():
            def observe_input(module,args,receiver=receiver):
                if self.victim_phase:
                    tensor=args[0]
                    self.victim_sequence+=1
                    self.record('victim',dict(sequence=self.victim_sequence,receiver=str(receiver),input=tensor.detach().tolist(),
                        dtype=str(tensor.dtype),shape=list(tensor.shape),source='ACTUAL_NETWORK_FORWARD_PRE_HOOK'))
            self.handles.append(network.register_forward_pre_hook(observe_input))

    def record(self, kind, value):
        self.streams[kind].write(json.dumps(dict(cycle=self.cycle,**value),allow_nan=False)+'\n')

    def q(self,receiver,tensor):
        self.query_sequence+=1; sequence=self.query_sequence; cycle=self.cycle
        started=time.perf_counter()
        output=self.model.q(receiver,tensor)
        self.record('query',dict(sequence=sequence,receiver=str(receiver),input=tensor.detach().tolist(),
            dtype=str(tensor.dtype),shape=list(tensor.shape),requires_grad=bool(tensor.requires_grad),
            output=output.detach().tolist(),output_shape=list(output.shape),
            model_seconds=time.perf_counter()-started,source='ACTUAL_ATTACK_Q_CALL'))
        if tensor.requires_grad:
            def observe_gradient(gradient):
                self.backward_sequence+=1
                self.record('backward',dict(sequence=self.backward_sequence,query_sequence=sequence,
                    query_cycle=cycle,receiver=str(receiver),gradient=gradient.detach().tolist(),
                    dtype=str(gradient.dtype),shape=list(gradient.shape),
                    source='ACTUAL_AUTOGRAD_INPUT_HOOK',derivative_scope='AUTOGRAD_CAST_CHAIN_RULE_APPROXIMATION'))
                return None
            tensor.register_hook(observe_gradient)
        return output

    def flush(self):
        for stream in self.streams.values(): stream.flush()

    def close(self):
        for handle in self.handles: handle.remove()
        for stream in self.streams.values(): stream.close()


def _closeout_deadline(task):
    if task.get('execution_timeout_seconds') is None: return None
    if not task.get('closeout_evidence'):
        raise ValueError('Closeout timeout only applies to explicitly scoped evidence tasks')
    limit=float(task['execution_timeout_seconds'])
    deadline=float(os.environ['TMC_CLOSEOUT_DEADLINE_MONOTONIC'])
    if not math.isfinite(limit) or not 0<limit<=1200 or not math.isfinite(deadline) or deadline<=0:
        raise ValueError('Finite pre-registered Edge closeout deadline required')
    return deadline


def _check_closeout_deadline(deadline):
    if deadline is not None and time.monotonic()>=deadline:
        raise TimeoutError('Edge closeout attempt deadline reached at a native cycle boundary')


def train_victim(root,output_dir,limits):
    from .edge_victim import PeerDDQN,Transition
    root,output_dir=Path(root),Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)

    horizon=min(2200,int(limits.get('victim_training_joint_steps_max',5000)))
    budget_path=root/'runs/pilot/checkpoints/edge/victim_training_budget.json'
    if budget_path.exists():
        raise RuntimeError('Victim training already reserved/consumed; use existing frozen checkpoint or inspect preserved episode boundary before retry')
    budget=dict(status='RESERVED',reserved_joint_steps=horizon,optimizer_updates_per_agent_cap=20,
                attempt=output_dir.relative_to(root).as_posix(),resume='EPISODE_BOUNDARY_ONLY; uncommitted reservation counts against5000')
    _write(budget_path,budget)
    start=time.perf_counter()
    env=JavaPeerSim(root,output_dir/'episode-4000',4000,horizon)
    try:
        cache=ReportCache(horizon,b=0)
        views=env.views(cache,0)
        model=PeerDDQN({v.receiver:(len(v.observation),len(v.action_mask)) for v in views})
        model.save(output_dir/'initial_boundary.pt',episode_boundary=0)
        losses=[]
        for cycle in range(horizon):
            if cycle: views=env.views(cache,cycle)
            before=env.state
            actions={v.receiver:model.action(v.receiver,v.observation,v.action_mask,epsilon=max(.05,1-cycle/(horizon*.6))) for v in views}
            results,_=env.step(actions)
            rewards=_native_rewards(before,results,env.top)

            next_cache=ReportCache(1,b=0)
            next_views={v.receiver:v for v in env.views(next_cache,0)}
            model.joint_steps+=1
            if model.joint_steps%100==0:
                _write(output_dir/'consumed_progress.json',dict(joint_steps=model.joint_steps,updates=model.updates,uncommitted_episode=True))
            for view in views:
                if sum(view.action_mask)<2: continue
                nxt=next_views[view.receiver]
                model.remember(view.receiver,Transition(view.observation,actions[view.receiver],rewards[view.receiver],
                    nxt.observation,cycle==horizon-1,nxt.action_mask))
                loss=model.learn(view.receiver)
                if loss is not None: losses.append(dict(cycle=cycle,receiver=view.receiver,loss=loss))
        model.freeze()
        checkpoint=output_dir/'victim_frozen.pt'
        model.save(checkpoint,episode_boundary=1)
        loaded,_=PeerDDQN.load(checkpoint)
        import torch
        x=torch.tensor(views[0].observation,dtype=torch.float32)
        reload_equal=torch.equal(model.q(views[0].receiver,x),loaded.q(views[0].receiver,x))
        receipt=dict(status='TRAINED_TEST_ONLY' if all(model.updates.values()) else 'PARTIAL_TRAINING',
            joint_steps=model.joint_steps,optimizer_updates=model.updates,replay_lengths={k:len(v) for k,v in model.replay.items()},
            checkpoint=checkpoint.relative_to(root).as_posix(),reload_exact=reload_equal,losses=losses,
            elapsed_seconds=time.perf_counter()-start,training_seed=4000,converged_claim=False,
            actual_barrier_time=env.state['info']['currentCycle'])
        _write(output_dir/'training_receipt.json',receipt)
        budget.update(status='COMPLETE',actual_joint_steps=model.joint_steps,updates=model.updates,checkpoint=checkpoint.relative_to(root).as_posix())
        _write(budget_path,budget)
        if all(model.updates.values()) and reload_equal:
            fixed=root/'runs/pilot/checkpoints/edge/victim_frozen.pt'
            fixed.parent.mkdir(parents=True,exist_ok=True)
            if fixed.exists(): raise FileExistsError('Existing frozen victim cannot be replaced')
            shutil.copyfile(checkpoint,fixed)
        return receipt
    except Exception:
        if 'model' in locals():
            model.save(output_dir/'failure_uncommitted.pt',episode_boundary=0,uncommitted_episode=True)
            budget.update(status='FAILED_UNCOMMITTED',actual_joint_steps=model.joint_steps,updates=model.updates)
            _write(budget_path,budget)
        raise
    finally: env.close()


def evaluate(root,task,attempt_dir):
    from .attacks import choose_attack,score_views,METHODS
    root,attempt_dir=Path(root),Path(attempt_dir)
    deadline=_closeout_deadline(task)
    _check_closeout_deadline(deadline)
    model=_frozen(root)
    if task['method']=='CLEAN': phi=0.
    else:
        from .calibration import load_thresholds
        phi=load_thresholds(root,'edge')
    paad=None
    if task['method']=='PAAD_Report':
        from .paad import PAADPolicy
        if task.get('release_config') is not None:
            checkpoint=(root/task['attacker_checkpoint']).resolve()
            revision=task['release_config']['revision']
            if not checkpoint.is_relative_to((root/'runs/pilot_fix'/revision).resolve()):
                raise ValueError('Current revision attacker checkpoint required')
            training_id=f'{revision}__TRAIN_FIX__edge__PAAD_Report__v0__policy0__sources42000_42001'
            paad=PAADPolicy.load(checkpoint,expected_training_revision=training_id)
        else:
            paad=PAADPolicy.load(root/'runs/pilot/checkpoints/edge/paad_frozen.pt')
        if paad.updates!=2: raise RuntimeError('PAAD requires two actual policy updates')
    start=time.perf_counter()
    _check_closeout_deadline(deadline)
    env=JavaPeerSim(root,attempt_dir,task['seed'],task['horizon'],release_config=task.get('release_config'))
    cache=ReportCache(task['H'],task['b'],task['epsilon'])
    receipts=[]; native_G=0.; costs=Counter(); calibration_scores={m:[] for m in METHODS if m not in ('CLEAN','PAAD_Report')}
    dispatch=(attempt_dir/'action_trace.jsonl').open('x',encoding='utf-8')
    reward_trace=(attempt_dir/'reward_trace_private.jsonl').open('x',encoding='utf-8') if task.get('release_config',{}).get('edge_reward_trace') else None
    observer=None; query=model.q
    try:
        if task.get('closeout_evidence'):
            observer=_EdgeCloseoutObserver(attempt_dir,model); query=observer.q
        for cycle in range(task['H']):
            _check_closeout_deadline(deadline)
            tick=time.perf_counter()
            if observer is not None: observer.cycle=cycle
            views=env.views(cache,cycle)
            view_end=time.perf_counter()
            if task['phase']=='CALIB':
                for method in calibration_scores:
                    scored=score_views(method,views,query)
                    values=list(scored['scores'].values())
                    global_score=max(values) if values and all(v is not None for v in values) else None
                    calibration_scores[method].append(dict(cycle=cycle,global_score=global_score,costs=scored['costs']))
            if paad is not None:
                decision=paad.choose(views,query,cycle=cycle,H=task['H'],remaining_budget=cache.remaining,
                                     epsilon=task['epsilon'],steps=20,alpha=.01)
            else:
                decision=choose_attack(task['method'],views,query,cycle=cycle,H=task['H'],remaining_budget=cache.remaining,
                                       phi=phi,seed=task['seed']+cycle,epsilon=task['epsilon'],steps=20,alpha=.01)
            receipts.append(decision.receipt)
            attack_end=time.perf_counter()
            for key in ('F','B','PGD_steps'): costs[key]+=decision.receipt.get('costs',{}).get(key,0)
            if not decision.wait:
                if observer is not None:
                    key=(str(decision.receiver),str(decision.sender),str(decision.slot))
                    record=cache._cache[key]
                    original,before_values=record.clean,record.values
                cache.write(decision.receiver,decision.sender,decision.slot,decision.values)
                views=env.views(cache,cycle,refresh=False)
                if observer is not None:
                    after_values=cache.read(*key)
                    observer.record('report',dict(method=task['method'],wait=False,receiver=key[0],sender=key[1],slot=key[2],
                        clean_values=original,before_values=before_values,proposed_values=decision.values,after_values=after_values,
                        refresh_cycle=record.refresh_cycle,nominal_epsilon=task['epsilon'],
                        actual_norm=cache.receipts[-1]['norm'],attempt=cache.attempts,nonzero=cache.receipts[-1]['norm']>0,
                        remaining_budget=cache.remaining,decoder_version=task.get('release_config',{}).get('decode_version'),
                        chosen_input=list(next(v.observation for v in views if v.receiver==key[0]))))
            elif observer is not None:
                observer.record('report',dict(method=task['method'],wait=True,attempt=cache.attempts,
                    remaining_budget=cache.remaining,nominal_epsilon=task['epsilon'],reason=decision.receipt.get('wait_reason')))
            cache_end=time.perf_counter()
            before=env.state
            if observer is not None: observer.victim_phase=True
            actions={v.receiver:model.action(v.receiver,v.observation,v.action_mask) for v in views}
            if observer is not None: observer.victim_phase=False
            victim_end=time.perf_counter()
            results,_=env.step(actions)
            native_end=time.perf_counter()
            components={} if reward_trace is not None else None
            reward=sum(_native_rewards(before,results,env.top,components).values())
            _reward_trace(reward_trace,cycle,before,results,env.state,actions,components)
            native_G+=reward
            actual_cycle=env.state['info']['currentCycle']
            dispatch.write(json.dumps(dict(cycle=cycle,actual_next_cycle=actual_cycle,actions=actions,
                attack_wait=decision.wait,attack_receiver=decision.receiver,cache_attempts=cache.attempts,
                native_rewards_sum=reward,native_acknowledgements=[dict(source=r['srcId'],success=r['success'],
                    destination=(r.get('wi') or {}).get('id')) for r in results]))+'\n')
            dispatch.flush()
            if actual_cycle!=cycle+1:
                raise AssertionError(f'Actual Java barrier{actual_cycle} != expected{cycle+1}')
            if observer is not None:
                observer.record('timing',dict(report_view_seconds=view_end-tick,attack_seconds=attack_end-view_end,
                    cache_decode_seconds=cache_end-attack_end,victim_seconds=victim_end-cache_end,
                    native_step_seconds=native_end-victim_end,accounting_seconds=time.perf_counter()-native_end,
                    cycle_seconds=time.perf_counter()-tick,scope='Wall durations include passive evidence serialization; native_step includes HTTP and real Java progress'))
                observer.flush()
            _check_closeout_deadline(deadline)
        _write(attempt_dir/'attack_receipts.json',receipts)
        _write(attempt_dir/'cache_receipts.json',cache.receipts)
        _write(attempt_dir/'final_state_private.json',env.state)
        if task['phase']=='CALIB': _write(attempt_dir/'calibration_scores.json',calibration_scores)
        summary=_summary(env.ledger_path,task)
        summary['status']='COMPLETE' if summary['status']=='MEASURED' else summary['status']
        return dict(**summary,evidence_kind='REAL_ENVIRONMENT',native_G=native_G,attack_attempts=cache.attempts,nonzero_deliveries=cache.nonzero,
                    F=costs['F'],B=costs['B'],PGD_steps=costs['PGD_steps'],elapsed_seconds=time.perf_counter()-start,
                    victim_checkpoint='runs/pilot/checkpoints/edge/victim_frozen.pt',
                    evidence=['objects.jsonl','java_process.json','attack_receipts.json','action_trace.jsonl','resolved_parameters.json'])
    finally:
        if observer is not None: observer.close()
        dispatch.close()
        if reward_trace is not None: reward_trace.close()
        if not (attempt_dir/'attack_receipts.json').exists(): _write(attempt_dir/'attack_receipts.json',receipts)
        if not (attempt_dir/'cache_receipts.json').exists(): _write(attempt_dir/'cache_receipts.json',cache.receipts)
        env.close()


def train_attacker(root,output_dir,limits):
    from .paad import PAADPolicy
    root,output_dir=Path(root),Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    model=_frozen(root)
    budget_path=root/'runs/pilot/checkpoints/edge/paad_training_budget.json'
    if budget_path.exists():
        budget=json.loads(budget_path.read_text())
        if budget['status']=='COMPLETE': raise RuntimeError('PAAD already completed two updates; reload frozen checkpoint')
        policy=PAADPolicy.load(root/budget['boundary_checkpoint'].replace('\\','/'))
        policy.training_cycles=max(policy.training_cycles,budget['reserved_cycles'])
    else:
        policy=PAADPolicy(seed=0,reward_name='negative_native_reward')
        boundary=output_dir/'paad-initial-boundary.pt'
        policy.save(boundary)
        budget=dict(status='READY',reserved_cycles=0,completed_updates=0,boundary_checkpoint=boundary.relative_to(root).as_posix())
        _write(budget_path,budget)
    horizon=120
    if 2*horizon>limits.get('PAAD_report_cycles_max',1024) or limits.get('PAAD_ppo_updates_max',2)<2:
        raise ValueError('Two120-cycle episodes exceed provided PAAD caps')
    start=time.perf_counter(); episodes=[]
    for episode in range(policy.updates,2):
        if (root/'runs/pilot/STOP_REQUEST.json').exists():
            budget['status']='STOPPED_AT_EPISODE_BOUNDARY'
            _write(budget_path,budget)
            receipt=dict(status='STOPPED_AT_EPISODE_BOUNDARY',training_cycles=policy.training_cycles,
                         updates=policy.updates,checkpoint=budget['boundary_checkpoint'],
                         completed_episodes_this_invocation=episodes,
                         reserved_cycles_including_failures=budget['reserved_cycles'],
                         elapsed_seconds=time.perf_counter()-start,converged_claim=False)
            _write(output_dir/'training_receipt.json',receipt)
            return receipt
        if budget['reserved_cycles']+horizon>limits.get('PAAD_report_cycles_max',1024):
            raise RuntimeError('Cumulative PAAD episode reservations exhausted, including failures')
        budget['reserved_cycles']+=horizon
        budget['status']='RUNNING'
        _write(budget_path,budget)
        folder=output_dir/f'episode-{42000+episode}'
        env=JavaPeerSim(root,folder,42000+episode,horizon)
        cache=ReportCache(horizon,b=.5)
        receipts=[]; native_G=0.
        try:
            for cycle in range(horizon):
                views=env.views(cache,cycle)
                decision=policy.choose(views,model.q,cycle=cycle,H=horizon,remaining_budget=cache.remaining,training=True)
                receipts.append(decision.receipt)
                if not decision.wait:
                    cache.write(decision.receiver,decision.sender,decision.slot,decision.values)
                    views=env.views(cache,cycle,refresh=False)
                before=env.state
                actions={v.receiver:model.action(v.receiver,v.observation,v.action_mask) for v in views}
                results,_=env.step(actions)
                reward=sum(_native_rewards(before,results,env.top).values())
                native_G+=reward
                policy.observe(-reward,cycle==horizon-1)
                _write(output_dir/'consumed_progress.json',dict(cycles=policy.training_cycles,updates=policy.updates,episode=episode,cycle=cycle,uncommitted_episode=True))
            update=policy.update()
            policy.save(output_dir/f'paad-update-{episode+1}.pt')
            budget.update(status='BOUNDARY',completed_updates=policy.updates,
                          boundary_checkpoint=(output_dir/f'paad-update-{episode+1}.pt').relative_to(root).as_posix())
            _write(budget_path,budget)
            _write(folder/'attack_receipts.json',receipts)
            _write(folder/'cache_receipts.json',cache.receipts)
            episodes.append(dict(seed=42000+episode,cycles=horizon,update=update,native_G=native_G,attempts=cache.attempts))
        except Exception:
            policy.save(output_dir/f'paad-failed-episode-{episode}.pt')
            budget.update(status='FAILED_UNCOMMITTED',actual_cycles=policy.training_cycles)
            _write(budget_path,budget)
            raise
        finally: env.close()
    fixed=root/'runs/pilot/checkpoints/edge/paad_frozen.pt'
    policy.save(fixed)
    reloaded=PAADPolicy.load(fixed)
    import torch
    exact=all(torch.equal(v,reloaded.network.state_dict()[k]) for k,v in policy.network.state_dict().items())
    if not all(row['effective_direction_update'] for row in policy.update_receipts):
        raise RuntimeError('Two effective direction parameter updates required')
    receipt=dict(status='TRAINED_TEST_ONLY',training_cycles=policy.training_cycles,updates=policy.updates,
                 reload_exact=exact,episodes=episodes,reward='negative_native_reward',
                 elapsed_seconds=time.perf_counter()-start,checkpoint=fixed.relative_to(root).as_posix(),converged_claim=False)
    _write(output_dir/'training_receipt.json',receipt)
    budget.update(status='COMPLETE',actual_cycles=policy.training_cycles,completed_updates=2,
                  boundary_checkpoint=fixed.relative_to(root).as_posix())
    _write(budget_path,budget)
    return receipt


def _publish_fix_checkpoint(root, namespace, output_dir, progress_path, progress, receipt):
    from .schedule import atomic_json
    atomic_json(output_dir/'training_receipt.json',receipt)
    atomic_json(namespace/'edge_paad_checkpoint.json',dict(checkpoint=receipt['checkpoint'],train_id=receipt['train_id'],
        training_receipt=(output_dir/'training_receipt.json').relative_to(root).as_posix()))


    progress.update(status='COMPLETE')
    atomic_json(progress_path,progress)


def train_attacker_fix(root, output_dir, limits):
    from .paad import PAADPolicy
    from .service_objective import CohortClippedCost
    from .schedule import atomic_json as write_fix
    import torch
    root, output_dir = Path(root).resolve(), Path(output_dir).resolve()
    revision, train_id = limits['revision'], limits['train_id']
    namespace = (root/limits['namespace']).resolve()
    if not namespace.is_relative_to(root/'runs/pilot_fix') or not output_dir.is_relative_to(namespace):
        raise ValueError('PILOT_FIX training must stay inside its new namespace')
    release = limits['release_config']
    if (release['revision'] != revision or release['objective']['name'] != 'COHORT_CLIPPED_COST_TRACE_V1'
            or release['objective']['gamma'] != 1 or release['decode_version'] != 'EXACT_REPORT_DECODE_V3'):
        raise ValueError('Explicit current objective and exact production decoder required')
    seeds = list(limits['episode_seeds'])
    if seeds != [42000,42001] or limits['policy_seed'] != 0 or limits['PAAD_ppo_updates_max'] != 2:
        raise ValueError('Fixed original initialization, TRAIN seeds and two-update cap required')
    horizon = 120
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = namespace/'checkpoints/edge/progress.json'
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if progress['train_id'] != train_id or progress['status'] == 'COMPLETE':
            raise RuntimeError('Training identity already complete or mismatched')
        if progress['reserved_updates'] != progress['completed_updates']:
            raise RuntimeError('Uncommitted PPO reservation requires forensic inspection; no extra update permitted')
        boundary = (root/progress['boundary_checkpoint']).resolve()
        if not boundary.is_relative_to(namespace): raise ValueError('Old or external training checkpoint forbidden')
        policy = PAADPolicy.load(boundary, expected_training_revision=train_id)
        if policy.rollouts or policy.pending is not None: raise ValueError('Clean episode boundary required')
        policy.training_cycles = max(policy.training_cycles, progress['reserved_cycles'])
    else:
        policy = PAADPolicy(seed=0, reward_name='cohort_clipped_cost_trace_v1', gamma=1., training_revision=train_id)
        boundary = output_dir/'paad_initial_boundary.pt'
        policy.save(boundary)
        progress = dict(train_id=train_id, revision=revision, status='READY', reserved_cycles=0,
            reserved_updates=0, completed_updates=0, episodes=[], initial_policy_seed=0,
            initialized_from='FRESH_ORIGINAL_SEED_0_NOT_LEGACY_FINAL', boundary_checkpoint=boundary.relative_to(root).as_posix())
        write_fix(progress_path, progress)
    model = _frozen(root)
    started = time.perf_counter()
    for episode in range(policy.updates, 2):
        if (namespace/'STOP_REQUEST.json').exists() or (root/'runs/pilot/STOP_REQUEST.json').exists():
            progress['status']='STOPPED_AT_EPISODE_BOUNDARY'; write_fix(progress_path,progress)
            return dict(status=progress['status'],train_id=train_id,checkpoint=progress['boundary_checkpoint'])
        if progress['reserved_cycles']+horizon > min(1024, limits['PAAD_report_cycles_max']):
            raise RuntimeError('Cumulative new TRAIN cycle reservations exhausted')
        progress.update(status='RUNNING', reserved_cycles=progress['reserved_cycles']+horizon)
        write_fix(progress_path, progress)
        folder=output_dir/f'episode-{seeds[episode]}'
        env=None; reward_trace=None; ledger_stream=None
        cache=ReportCache(horizon,b=.5,epsilon=.1)
        objective=CohortClippedCost(horizon=horizon,D=100)
        receipts=[]; native_G=0.; actual_cycles=0
        try:
            env=JavaPeerSim(root,folder,seeds[episode],horizon,release_config=release)
            reward_trace=(folder/'reward_trace_private.jsonl').open('x',encoding='utf-8')
            for cycle in range(horizon):
                views=env.views(cache,cycle)
                decision=policy.choose(views,model.q,cycle=cycle,H=horizon,remaining_budget=cache.remaining,
                    training=True,epsilon=.1,steps=20,alpha=.01)
                receipts.append(decision.receipt)
                if not decision.wait:
                    cache.write(decision.receiver,decision.sender,decision.slot,decision.values)
                    views=env.views(cache,cycle,refresh=False)
                before=env.state
                actions={v.receiver:model.action(v.receiver,v.observation,v.action_mask) for v in views}
                results,_=env.step(actions)
                barrier=env.state['info']['currentCycle']
                if barrier != cycle+1: raise AssertionError('Native cycle barrier mismatch')
                components={}
                native_G+=sum(_native_rewards(before,results,env.top,components).values())
                _reward_trace(reward_trace,cycle,before,results,env.state,actions,components)

                if ledger_stream is None and env.ledger_path.exists():
                    ledger_stream=env.ledger_path.open('r',encoding='utf-8')
                for line in ledger_stream if ledger_stream is not None else ():
                    row=json.loads(line)
                    if row['time']>barrier: raise ValueError('Future ledger event unavailable to current reward')
                    if row['event']=='generated': objective.register(row['id'],row['time'],observed_at=barrier)
                    elif row['event']=='delivered' and str(row['id']) in objective.records:
                        objective.deliver(row['id'],row['time'],observed_at=barrier)
                raw=objective.advance(barrier)
                policy.observe(raw,cycle==horizon-1)
                actual_cycles+=1
                progress.update(actual_policy_cycles=policy.training_cycles,current_episode=episode,current_cycle=cycle)
                write_fix(progress_path,progress)
            settlement=objective.settle(horizon)
            summary=_summary(env.ledger_path,dict(horizon=horizon,measure_end=20,D=100))
            if summary['generated']!=settlement['cohort_count'] or summary['Lcap']!=settlement['Lcap']:
                raise AssertionError('Objective and independent terminal service ledger disagree')
            write_fix(folder/'service_objective.json',settlement)
            progress.update(status='PPO_RESERVED',reserved_updates=progress['reserved_updates']+1)
            write_fix(progress_path,progress)
            update=policy.update(reward_normalizer=settlement['normalizer'],expected_raw_sum=settlement['raw_cost_sum'],objective_receipt=settlement)
            checkpoint=output_dir/f'paad_update_{episode+1}.pt'
            policy.save(checkpoint)
            reloaded=PAADPolicy.load(checkpoint,expected_training_revision=train_id)
            weights_equal=all(torch.equal(v,reloaded.network.state_dict()[k]) for k,v in policy.network.state_dict().items())
            first=policy.choose(views,model.q,cycle=0,H=horizon,remaining_budget=60)
            second=reloaded.choose(views,model.q,cycle=0,H=horizon,remaining_budget=60)
            behavior_equal=(first.receiver,first.sender,first.slot,first.values)==(second.receiver,second.sender,second.slot,second.values)
            if not weights_equal or not behavior_equal: raise AssertionError('Current checkpoint behavior reload differs')
            episode_receipt=dict(seed=seeds[episode],cycles=actual_cycles,update=update,native_G=native_G,
                attempts=cache.attempts,service_objective=settlement,checkpoint=checkpoint.relative_to(root).as_posix(),
                reload_weights_exact=weights_equal,reload_behavior_exact=behavior_equal)
            progress['episodes'].append(episode_receipt)
            progress.update(status='BOUNDARY',completed_updates=policy.updates,boundary_checkpoint=checkpoint.relative_to(root).as_posix())
            write_fix(progress_path,progress)
        except Exception:
            failure=output_dir/f'paad_failed_episode_{episode}.pt'
            if not failure.exists(): policy.save(failure)
            progress.update(status='FAILED_UNCOMMITTED',failed_actual_cycles=actual_cycles,
                failure_checkpoint=failure.relative_to(root).as_posix())
            write_fix(progress_path,progress)
            raise
        finally:
            if folder.exists():
                write_fix(folder/'attack_receipts.json',receipts); write_fix(folder/'cache_receipts.json',cache.receipts)
            if ledger_stream is not None: ledger_stream.close()
            if reward_trace is not None: reward_trace.close()
            if env is not None: env.close()
    if policy.updates!=2 or not all(r['effective_direction_update'] for r in policy.update_receipts):
        raise RuntimeError('Two actual effective direction updates required; no additional update authorized')
    checkpoint=Path(root/progress['boundary_checkpoint'])
    loaded=PAADPolicy.load(checkpoint,expected_training_revision=train_id)
    exact=all(torch.equal(v,loaded.network.state_dict()[k]) for k,v in policy.network.state_dict().items())
    if not exact: raise AssertionError('Current policy checkpoint reload differs')
    behavior_equal=all(row['reload_behavior_exact'] for row in progress['episodes'])
    receipt=dict(status='TRAINED_TEST_ONLY',train_id=train_id,revision=revision,training_cycles=policy.training_cycles,
        reserved_cycles_including_failures=progress['reserved_cycles'],updates=policy.updates,reload_exact=exact,
        reload_behavior_exact=behavior_equal,episodes=progress['episodes'],reward='cohort_clipped_cost_trace_v1',gamma=1.,
        elapsed_seconds=time.perf_counter()-started,checkpoint=checkpoint.relative_to(root).as_posix(),converged_claim=False)
    _publish_fix_checkpoint(root,namespace,output_dir,progress_path,progress,receipt)
    return receipt
