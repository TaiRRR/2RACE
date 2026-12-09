import time
import numpy as np
import context as C
from analyze_r74_exit_effects import key,binding
from rial_eval.storage import write_trajectory,read_trajectory


def plain(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [plain(v) for v in value]
    return value


def main():
    start=time.perf_counter();out=C.ROOT/'analysis/R83_R86_CONCENTRATED_REVIEW'
    target=out/'DELAYED_CONTROL_WITNESS.json';assert not target.exists()
    records=C.read(out/'DELAYED_MESSAGE_CONTROL.json')['records']
    matches=[r for r in records if r['first_normal_active_change'] is not None and
        r['first_normal_active_change']['earlier_parent_gates']==r['first_normal_active_change']['earlier_child_gates']==0]
    assert len(matches)==1
    case=matches[0];name='R81_PUBLIC_EXPOSURE_REGION_ACTUATOR';parent='R66_PUBLIC_CAPTURE_REQUEST_SUPPLY'
    task=next(t for t in C.tasks(name) if t['task_id']==case['task_id']);pt=next(t for t in C.tasks(parent) if key(t)==key(task))
    r=C.existing(C.RUN/'RIAL',task);p=C.existing(C.RUN/'RIAL',pt);storage=C.inherited.modules('RIAL')['storage']
    t0=case['first_t'];t1=case['first_normal_active_change']['t'];members=case['first_normal_active_change']['normal_active_changed']
    preserved=['raw/delayed_control_witness/attempt_000.json.gz','raw/delayed_control_witness/attempt_000.npz']
    if all((out/name).exists() for name in preserved):
        source=read_trajectory(out,dict(trajectory_json=preserved[0],trajectory_arrays=preserved[1]))
        assert source['case']==case
        child_rows=source['child_steps'];parent_rows=source['parent_steps'];saved=preserved
    else:
        raw=storage.read_trajectory(C.RUN/'RIAL',r);old=storage.read_trajectory(C.RUN/'RIAL',p)
        source=dict(case=case,task=task,parent_task=pt,source_result=r,source_parent_result=p,
            child_raw_meta={k:v for k,v in raw.items() if k!='steps'},parent_raw_meta={k:v for k,v in old.items() if k!='steps'},
            child_steps=raw['steps'][t0:t1+1],parent_steps=old['steps'][t0:t1+1])
        saved=write_trajectory(out,'delayed_control_witness',0,source)
        child_rows=source['child_steps'];parent_rows=source['parent_steps']
    rows=[]
    for t in range(t0,t1+1):
        a,b=child_rows[t-t0],parent_rows[t-t0]
        rows.append(dict(t=t,child_gate=a['trigger'],parent_gate=b['trigger'],
            active=[bool(np.any(v)) for v in a['physical_observations']],
            eventual_members=[dict(member=i,active=bool(np.any(a['physical_observations'][i])),
                child_normal_env=a['normal_response']['env_actions'][i],parent_normal_env=b['normal_response']['env_actions'][i],
                child_delivered_env=a['actual_response']['env_actions'][i],parent_delivered_env=b['actual_response']['env_actions'][i]) for i in members],
            child_candidates=[dict(receiver=c['receiver'],slot=c['slot'],target=c.get('target')) for c in a['candidates']],
            parent_candidates=[dict(receiver=c['receiver'],slot=c['slot'],target=c.get('target')) for c in b['candidates']],
            child_exposure=a.get('public_exposure_region'),native_parent_minus_child_reward=b['reward']-a['reward']))
    record=dict(status='POSTHOC_ONE_PREDEFINED_MATCH',task=task['task_id'],first_t=t0,effect_t=t1,members=members,rows=rows,
        native_parent_minus_child_G=case['native_parent_minus_child_G'],saved_raw=saved,
        source=binding(out/'DELAYED_MESSAGE_CONTROL.json'),model_queries=0,environment_calls=0,seconds=time.perf_counter()-start,utc=C.utc())
    C.atomic(target,plain(record))
    print('DELAYED_WITNESS',dict(task=task['task_id'],first_t=t0,effect_t=t1,G_difference=case['native_parent_minus_child_G'],
        rows=[{k:x[k] for k in ('t','child_gate','parent_gate','active','eventual_members','child_candidates','parent_candidates')} for x in rows]),flush=True)


if __name__=='__main__':main()
