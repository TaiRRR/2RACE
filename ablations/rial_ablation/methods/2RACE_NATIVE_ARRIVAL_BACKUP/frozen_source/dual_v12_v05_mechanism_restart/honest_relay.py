import importlib, importlib.util
from contextlib import contextmanager
import numpy as np
import torch
from global_scope import R04, install as install_parent

R11='R11_HONEST_RELAY_ANCHOR'
GAMMA=.99
_helpers=None


def helpers():
    global _helpers
    if _helpers is None:
        import context as C
        saved=C.ROOT/'sources/N09_PUBLIC_RELAY_VALUE/public_relay_value.py'
        original=C.OLD/'candidates/N09_PUBLIC_RELAY_VALUE/public_relay_value.py'
        if saved.read_bytes()!=original.read_bytes():raise ValueError('HONEST_RELAY_PROTOCOL_SOURCE_DRIFT')
        spec=importlib.util.spec_from_file_location('_preserved_N09_protocol',saved)
        _helpers=importlib.util.module_from_spec(spec);spec.loader.exec_module(_helpers)
    return _helpers


def anchored_regret(reference,greedy):
    q=np.asarray(reference)
    if q.ndim!=2 or q.dtype!=np.float32 or not np.isfinite(q).all():raise ValueError('HONEST_REFERENCE_Q')
    js=np.asarray(greedy,dtype=np.int64)
    if js.shape!=(len(q),) or np.any(js<0) or np.any(js>=q.shape[1]):raise ValueError('HONEST_NATIVE_JOINT_INDEX')
    ds=q.max(axis=1)-q[np.arange(len(q)),js]
    if np.any(ds<0):raise ValueError('HONEST_REFERENCE_REGRET')
    return float(np.mean(ds.astype(np.float64)))


def choose(public,obs,normal,d):
    if any(hasattr(public,k) for k in ('env','root','snapshot','future','reward','private_state','dev_id','baseline_table','required_wins')):
        raise ValueError('HONEST_RELAY_FORBIDDEN_POLICY_CONTEXT')
    original=int(d['chosen']);cs=d['candidates'];L=public.layout
    note=dict(applied=False,chosen=original,parent_chosen=original,extra_F=0,extra_B=0,
        reference='CURRENT_PHYSICAL_HONEST_OUTGOING_UPDATE',gamma=GAMMA,unselected_G='NOT_MEASURED',
        virtual_inputs_delivered=False,environment_transition_queried=False)
    if d['merge'] or not d['two_choice'] or len(cs)!=2 or any(c['point'] is None for c in cs):
        return original,dict(note,reason='PARENT_MERGE_SINGLE_OR_FALLBACK')
    H=helpers();messages=[H.outbound(public,c['actions']) for c in cs]
    if np.array_equal(*messages):return original,dict(note,reason='IDENTICAL_NATIVE_OUTGOING_PAYLOAD')
    native=importlib.import_module('frozen_rial_v12.native' if hasattr(L,'env_actions') else 'frozen_v12.native')
    for c in cs:
        norm,_,_=native.check(np.asarray(obs[c['receiver']],np.float32),c['point'],L,c['slot'])
        if norm>1 or norm!=c['norm']:raise ValueError('HONEST_ORIGINAL_LEGAL_WITNESS')
    cache=[[(np.asarray(obs[a],np.float32),np.asarray(d['q'][i],np.float32))] for i,a in enumerate(public.agents)]
    count=0;outputs=L.q_outputs if hasattr(L,'q_outputs') else L.actions
    def query(inputs):
        nonlocal count
        rows=[]
        for i,x in enumerate(inputs):
            hit=next((q for old,q in cache[i] if np.array_equal(old,x)),None)
            if hit is None:
                with torch.no_grad():q=public.native.get_action_logits(x)
                if q.dtype!=torch.float32 or q.shape!=(outputs,) or not torch.isfinite(q).all():raise ValueError('HONEST_NATIVE_Q_SHAPE_FINITE')
                hit=q.detach().cpu().numpy().copy();cache[i].append((x,hit));count+=1
                public.meter.add('honest_relay_F_calls')
            rows.append(hit)
        return np.stack(rows)
    base_messages=H.outbound(public,normal)
    reference=query(H.recompose(public,obs,base_messages))
    virtual=[query(H.recompose(public,obs,p)) for p in messages]
    greedies=[np.argmax(q,axis=1).astype(np.int64) for q in virtual]
    continuation=[anchored_regret(reference,js) for js in greedies]
    current=list(map(float,d['candidate_regret']))
    scores=[current[i]+GAMMA*continuation[i] for i in range(2)]
    selected=0 if scores[0]>scores[1] else 1 if scores[1]>scores[0] else original
    if count>3*L.members:raise ValueError('HONEST_RELAY_FORWARD_BOUND')
    return selected,dict(note,applied=True,reason='DISTINCT_NATIVE_PAYLOAD',chosen=selected,extra_F=count,
        reference_Q=reference,reference_greedy=np.argmax(reference,axis=1).tolist(),virtual_greedy=[j.tolist() for j in greedies],
        current_native_regret=current,continuation_regret=continuation,scores=scores,
        selected_native_regret_gain=current[selected]-current[0],legacy_q_gain='Best available original joint/action proxy, not necessarily selected')


def install(system):
    ms=install_parent(system);prefix='frozen_v12' if system=='OBS' else 'frozen_rial_v12'
    pair=importlib.import_module(prefix+'.request_coverage')
    if not hasattr(pair,'_honest_relay_previous_pair'):
        previous=pair.pair_step;pair._honest_relay_previous_pair=previous
        def pair_call(public,obs,normal,*args,**kwargs):
            actions,d=previous(public,obs,normal,*args,**kwargs)
            if not getattr(public,'_honest_relay_enabled',False):return actions,d
            selected,note=choose(public,obs,normal,d);c=d['candidates'][selected]
            from frozen_rial_v12.runtime import equal
            r=c['receiver']
            d.update(chosen=selected,receiver=r,normal_receiver_input=obs[r],
                sent=int(c['point'] is not None and c['norm']>0),env_changed=int(normal[r][0]!=c['actions'][r][0]),
                full_changed=int(not equal(d['normal_signature'],c['signature']['response'])),honest_relay=note)
            return c['actions'],d
        pair.pair_step=pair_call
    methods=ms['methods']
    if not hasattr(methods,'_honest_relay_previous_execute'):
        previous_execute=methods.execute;methods._honest_relay_previous_execute=previous_execute
        def execute(public,*args,**kwargs):
            active=getattr(public,'active_algorithm',None)
            if active!=R11:return previous_execute(public,*args,**kwargs)
            public.active_algorithm=R04;old=getattr(public,'_honest_relay_enabled',None)
            public._honest_relay_enabled=True
            try:
                actions,d=previous_execute(public,*args,**kwargs)
                if d.get('trigger') and ('honest_relay' not in d or 'global_scope' not in d.get('request_coverage',{})):
                    raise ValueError('HONEST_REAL_EXECUTION_COMPONENTS_MISSING_BEFORE_ENV_STEP')
                return actions,d
            finally:
                public.active_algorithm=active
                if old is None:del public._honest_relay_enabled
                else:public._honest_relay_enabled=old
        methods.execute=execute
    ms['episode'].execute=methods.execute
    if ms['episode'].run_episode.__globals__['execute'] is not methods.execute:raise ValueError('HONEST_EPISODE_DISPATCH')
    episode=ms['episode']
    if not hasattr(episode,'_honest_relay_previous_compact'):
        original_compact=episode.compact_step;episode._honest_relay_previous_compact=original_compact
        def compact(public,obs,cache,actions,d,*args,**kwargs):
            row=original_compact(public,obs,cache,actions,d,*args,**kwargs)
            if getattr(public,'active_algorithm',None)==R11 and 'honest_relay' in d:row['honest_relay']=d['honest_relay']
            return row
        episode.compact_step=compact
    return ms
