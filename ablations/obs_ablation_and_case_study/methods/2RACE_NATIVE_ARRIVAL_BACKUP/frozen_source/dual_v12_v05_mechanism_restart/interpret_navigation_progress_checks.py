import hashlib,time
import context as C
import navigation_progress_priority as S
from anchor_evidence import inputs,normal_signature,signature,equal
from public_navigation_arrival import next_goal_flags
from rial_eval.storage import read_trajectory

def main():
    began=time.perf_counter();out=C.ROOT/'diagnostics/PUBLIC_NAVIGATION_PROGRESS_REQUESTS'
    assert not (out/'FIXED_EFFECTS.json').exists()
    receipt=C.read(out/'TECHNICAL_RECEIPT.json');assert receipt['status']=='PASS'
    rows=[]
    for i in range(2):
        rec=C.read(out/f'case_{i:02d}.json');paths=rec['saved_raw']
        data=read_trajectory(out,dict(trajectory_json=paths[0],trajectory_arrays=paths[1]))
        case=data['case'];meta=data['public_source']['raw_meta'];p=data['public_source']['parent_step'];child=data['child'];r=child['compact'];system=case['task']['system']
        x=inputs(meta,p);physical=[v[:27] for v in x];normal=normal_signature(system,meta,p,x)
        old=[signature(system,meta,p,c,normal) for c in p['candidates']];new=[signature(system,meta,r,c,normal) for c in r['candidates']]
        oldflags=[next_goal_flags(physical,s['env_actions']) for s in old];newflags=[next_goal_flags(physical,s['env_actions']) for s in new]
        a,b=p['chosen'],r['chosen'];rows.append(dict(case=i,task=case['task'],t=case['actual_t'],
            normal_next_goal_flags=next_goal_flags(physical,normal['env_actions']),
            parent_choice=a,child_choice=b,parent_candidate_next_goal_flags=oldflags,child_candidate_next_goal_flags=newflags,
            parent_delivered_next_goal_flags=oldflags[a],child_delivered_next_goal_flags=newflags[b],
            parent_delivered=old[a],child_delivered=new[b],actual_delivery_changed=not equal(old[a],new[b]),
            predicted_current_goal_count_difference=sum(newflags[b])-sum(oldflags[a]),
            reference='Exact public one-step goal flags for actual delivered actions; no step or future rollout executed.',
            wholeG='NOT_MEASURED',costs=rec['costs']))
    result=dict(status='SAVED_FIXED2_ACTUAL_RESPONSE_INTERPRETATION',cases=rows,
        new_model_F=0,new_model_B=0,new_PGD=0,new_environment_calls=0,seconds=time.perf_counter()-began,utc=C.utc())
    C.atomic(out/'FIXED_EFFECTS.json',result)
    C.append(C.ROOT/'TIMING.jsonl',dict(kind='NAV_PROGRESS_SAVED_FIXED_INTERPRETATION',seconds=result['seconds'],model_calls=0,environment_calls=0))
    print('SAVED_NAV_PROGRESS_FIXED_EFFECTS',rows,flush=True)
if __name__=='__main__':main()
