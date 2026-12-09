from __future__ import annotations

import datetime
import faulthandler
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

REVISION = 'RTX3090_SERVER_LEO_RUNTIME_FIX2'
DEADLINE_ENV = 'TMC_LEO_TRIAL_DEADLINE_MONOTONIC'
CLEANUP_RESERVE_SECONDS = 10.
SEGMENT_SCHEMA = 'LEO_NATIVE_OPERATION_SEGMENT_V1'
SEGMENT_OPERATIONS = ('init','reset','advance','finish','save_checkpoint','rebind_model_checkpoint')


class NativeRPCNeedsReview(TimeoutError):
    needs_review = True


def absolute_deadline(explicit=None):
    values = [float(value) for value in (explicit, os.environ.get(DEADLINE_ENV)) if value is not None]
    if any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError('Finite positive absolute LEO deadline required')
    return min(values) if values else None


def remaining_seconds(deadline, *, reserve=0., maximum=None):
    values = [] if maximum is None else [float(maximum)]
    if deadline is not None:
        values.append(float(deadline) - time.monotonic() - reserve)
    if values and min(values) <= 0:
        raise NativeRPCNeedsReview('NEEDS_REVIEW: LEO absolute trial deadline reached')
    return min(values) if values else None


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.pending-' + str(os.getpid()))
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def process_observation(pid, expected_start_ticks=None, *, proc_root=Path('/proc')):
    result = dict(pid=int(pid), observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  scope='Exact recorded child PID only; no enumeration or signals')
    try:
        path = Path(proc_root) / str(int(pid))
        fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
        identity = dict(pid=int(pid), state=fields[0], parent_pid=int(fields[1]), start_ticks=fields[19],
                        cmdline=(path / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace'))
        result.update(identity=identity, identity_matches=expected_start_ticks is None or str(expected_start_ticks)==fields[19])
        if not result['identity_matches']:
            result['status']='PID_REUSED_NOT_OBSERVED'; return result
        status={line.split(':',1)[0]:line.split(':',1)[1].strip() for line in (path/'status').read_text().splitlines() if ':' in line}
        result.update(status='OBSERVED', user_cpu_ticks=int(fields[11]), system_cpu_ticks=int(fields[12]),
                      clock_ticks_per_second=os.sysconf('SC_CLK_TCK') if hasattr(os,'sysconf') else None,
                      rss=status.get('VmRSS'), peak_rss=status.get('VmHWM'), virtual_memory=status.get('VmSize'),
                      threads=status.get('Threads'))
    except (OSError, ValueError, IndexError) as exc:
        result.update(status='UNAVAILABLE', error=type(exc).__name__+': '+str(exc))
    return result


def current_process_resources():
    value=dict(pid=os.getpid(),cpu_seconds=None,rss_bytes=None,peak_rss_bytes=None,
               cpu_scope='stdlib process_time; current process user plus system CPU',
               memory_scope='current PID /proc VmRSS and VmHWM; unavailable is null')
    errors=[]
    try:
        cpu=time.process_time()
        if math.isfinite(cpu) and cpu>=0:value['cpu_seconds']=cpu
    except Exception as exc:errors.append(type(exc).__name__+': '+str(exc))
    try:
        observed=process_observation(os.getpid())
        value['proc_status']=observed.get('status')
        if observed.get('status')=='OBSERVED':
            for original,target in (('rss','rss_bytes'),('peak_rss','peak_rss_bytes')):
                field=observed.get(original)
                if isinstance(field,str):
                    parts=field.split()
                    if len(parts)==2 and parts[1]=='kB' and int(parts[0])>=0:value[target]=int(parts[0])*1024
    except Exception as exc:errors.append(type(exc).__name__+': '+str(exc))
    value['cpu_available']=value['cpu_seconds'] is not None
    value['memory_available']=value['rss_bytes'] is not None
    value['available']=value['cpu_available'] and value['memory_available']
    if errors:value['errors']=errors
    return value


class PassiveNativeEvidence:
    def __init__(self, output, *, deadline=None, interval_seconds=30., stack_after_seconds=300., start_thread=True):
        self.output=Path(output)
        self.deadline=deadline; self.interval=float(interval_seconds); self.stack_after=float(stack_after_seconds)
        if self.interval < 5 or self.stack_after <= 0:raise ValueError('Bounded low-frequency passive diagnostics required')
        self.native=None; self.op='bootstrap'; self.phase_name='worker_bootstrap'; self.phase_values={}
        self.op_active=False
        self.segment=None; self.segment_sequence=0
        self.events_observed=0; self.sequence=0; self.operation_started=time.monotonic()
        self.started=self.operation_started; self.stop=threading.Event(); self.stack_armed=False; self.last_error=None
        self.error_count=0; self.stack=None
        try:
            self.output.mkdir(parents=True,exist_ok=True)
            self.stack=(self.output/'native_delayed_stacks.log').open('a',encoding='utf-8')
        except OSError as exc:self.record_error(exc)
        self.thread=None
        if start_thread:
            self.thread=threading.Thread(target=self._loop,name='tmc-leo-passive-evidence',daemon=True); self.thread.start()

    def bind(self,native):self.native=native

    def record_error(self,exc):
        self.last_error=type(exc).__name__+': '+str(exc);self.error_count+=1
        try:print('FIX2_PASSIVE_EVIDENCE_ERROR: '+self.last_error,file=sys.stderr,flush=True)
        except Exception:pass

    def status(self):
        return dict(status='DIAGNOSTIC_ERRORS' if self.error_count else 'ENABLED',
                    error_count=self.error_count,last_error=self.last_error,
                    evidence_is_not_a_simulator_checkpoint=True)

    def phase(self,name,**scalars):

        self.phase_name=name; self.phase_values=scalars
        if name=='env_event_complete':self.events_observed+=1

    def operation(self,op):
        self.finish_operation(status='INTERRUPTED',error='A new operation started before prior completion')
        self.op=op; self.op_active=True; self.phase_name='rpc_'+op; self.phase_values={}; self.operation_started=time.monotonic()


        if op not in SEGMENT_OPERATIONS:return
        try:
            self.segment=dict(op=op,started_monotonic=self.operation_started,
                              before=self._existing_scalars(),resource_before=current_process_resources())
        except Exception as exc:self.record_error(exc)
        if self.stack is None:return
        delay=self.stack_after
        if self.deadline is not None:
            delay=min(delay,max(.001,(self.deadline-time.monotonic())/2.))
        try:
            self.stack.write(json.dumps(dict(op=op,started_monotonic=self.operation_started,
                deadline_monotonic=self.deadline,first_dump_after_seconds=delay))+'\n'); self.stack.flush()
            faulthandler.dump_traceback_later(delay,repeat=True,file=self.stack,exit=False); self.stack_armed=True
        except (OSError,RuntimeError,ValueError) as exc:self.record_error(exc)

    def _existing_scalars(self):
        state=getattr(self.native,'__dict__',{})
        env_state=getattr(state.get('env'),'__dict__',{})
        return dict(cycle=state.get('cycle'),env_now=env_state.get('_now'),
                    routing_decisions=state.get('decisions'),optimizer_updates=state.get('optimizer_updates'),
                    env_events_observed=self.events_observed)

    def finish_operation(self, *, status='COMPLETE', error=None):
        self.op_active=False
        if self.stack_armed:
            try:faulthandler.cancel_dump_traceback_later()
            except (OSError,RuntimeError) as exc:self.record_error(exc)
            self.stack_armed=False
        segment=self.segment;self.segment=None
        if segment is None:return
        try:
            ended=time.monotonic();after=self._existing_scalars()
            elapsed=ended-segment['started_monotonic']
            if not math.isfinite(elapsed) or elapsed<0:
                raise ValueError('Unusable monotonic operation duration; no fabricated timing segment')
            def difference(before,value):
                if (isinstance(before,(int,float)) and not isinstance(before,bool)
                        and isinstance(value,(int,float)) and not isinstance(value,bool)
                        and math.isfinite(before) and math.isfinite(value)):
                    return value-before
                return None
            self.segment_sequence+=1
            row=dict(schema=SEGMENT_SCHEMA,engineering_revision=REVISION,sequence=self.segment_sequence,
                pid=os.getpid(),**segment,status=status if status in ('COMPLETE','ERROR','INTERRUPTED') else 'ERROR',
                ended_monotonic=ended,wall_seconds=elapsed,
                after=after,delta={key:difference(segment['before'][key],value) for key,value in after.items()},
                resource_after=current_process_resources(),
                scope='Observed low-frequency RPC boundaries; no extra simulator/model/query operation',
                counters_are_not_mid_episode_checkpoint=True)
            row['cpu_seconds']=difference(row['resource_before'].get('cpu_seconds'),row['resource_after'].get('cpu_seconds'))
            if error is not None:row['error']=str(error)[:2000]
            with (self.output/'native_operation_segments.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n');stream.flush()
        except Exception as exc:self.record_error(exc)

    def sample(self):
        native=self.native; state=getattr(native,'__dict__',{})
        env=state.get('env'); env_state=getattr(env,'__dict__',{})
        now=time.monotonic(); self.sequence+=1
        generated=state.get('generated')
        row=dict(engineering_revision=REVISION,sequence=self.sequence,pid=os.getpid(),
            observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),observed_monotonic=now,
            worker_elapsed_seconds=now-self.started,op=self.op,op_active=self.op_active,operation_elapsed_seconds=now-self.operation_started,
            phase=self.phase_name,phase_scalars=dict(self.phase_values),cycle=state.get('cycle'),
            env_now=env_state.get('_now'),routing_decisions=state.get('decisions'),
            optimizer_updates=state.get('optimizer_updates'),generated=len(generated) if isinstance(generated,dict) else None,
            env_events_observed=self.events_observed,deadline_monotonic=self.deadline,
            diagnostic_status=self.status(),
            counters_scope='OBSERVED_LOWER_BOUND; asynchronously sampled existing scalars, not an atomic checkpoint',
            physical_progress_not_implied_by_heartbeat=True)
        try:
            write_json(self.output/'native_passive_heartbeat.json',row)
            with (self.output/'native_passive_history.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(row,allow_nan=False)+'\n')
        except (OSError,ValueError) as exc:
            self.record_error(exc);row['diagnostic_status']=self.status()
        return row

    def _loop(self):
        while not self.stop.wait(self.interval):
            try:self.sample()
            except BaseException as exc:

                self.record_error(exc)

    def close(self):
        self.stop.set(); self.finish_operation(status='INTERRUPTED',error='Worker observer closed before operation completion')
        if self.thread:self.thread.join(timeout=.1)


        self.native=None
        if self.stack:
            try:self.stack.close()
            except OSError as exc:self.record_error(exc)
