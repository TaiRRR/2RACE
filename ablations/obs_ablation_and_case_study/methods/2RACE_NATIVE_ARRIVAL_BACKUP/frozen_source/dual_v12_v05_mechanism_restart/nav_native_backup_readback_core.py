import copy
import numpy as np
import nav_native_backup_program as S
import paid_effect_readback_core as parent
import first_response_dominance_readback_core as nav
import capture_consistency_candidate as capture
from anchor_evidence import inputs,equal,normal_signature,signature
need=S.need
delivered=parent.delivered
BINDINGS=dict(parent.BINDINGS,backup_eligible='nav_backup_eligible',backup_changes='nav_backup_changes',
    backup_scored_worlds='nav_backup_scored_worlds',backup_worlds='nav_backup_worlds',
    backup_occupancy_checks='nav_backup_occupancy_triple_checks',backup_F='nav_backup_reference_F')

def validate_row(raw,row,rp,observation=None,propagations=None):
    n=row[S.FIELD];t=int(row['t']);system=raw['task']['system'];active=raw['task']['environment']=='Nav'
    need(n['schema']==S.SCHEMA and n['parent']==S.PARENT and n['actual_t']==t,'NATIVE_BACKUP_IDENTITY')
    need(n['extra_B']==n['extra_PGD']==n['extra_random_draws']==0 and n['unselected_G']=='NOT_MEASURED','NO_HIDDEN_TRAIN_OR_RETURN')
    need(type(n['extra_F']) is int and 0<=n['extra_F']<=6,'BOUNDED_REFERENCE_F')
    shadow=row
    if n['changed']:
        need(active and row['trigger'] and n['eligible'] and n['original'] in (0,1) and n['chosen']==1-n['original'],'STRICT_CHANGED_ACTUAL_PAIR')
        shadow=copy.deepcopy(row);shadow.update(n['parent_final']);need(shadow['chosen']==n['original'],'PARENT_CHOICE_BINDING')
        response=n['parent_response'];shadow['outbound_payloads']=np.asarray(response['payloads'],dtype=row['outbound_payloads'].dtype)
        if system=='RIAL':shadow['actual_response']=response
        else:shadow['actual_actions']=list(response['env_actions'])
        need(equal(row[capture.FIELD],dict(capture.note_base(row['chosen']),actual_t=t)),'HONEST_POST_PAIR_CAPTURE_NOTE')
        shadow[capture.FIELD]=dict(capture.note_base(n['original']),actual_t=t)
        need(equal(row[parent.S.FIELD],parent.S.note_base(row['chosen'],t,'NONTRAFFIC_EXACT_PARENT')),'HONEST_POST_PAIR_R100_NOTE')
        shadow[parent.S.FIELD]=parent.S.note_base(n['original'],t,'NONTRAFFIC_EXACT_PARENT')
    else:
        need(n['parent_final'] is None and 'parent_response' not in n and n['chosen']==n['original'],'NO_HIDDEN_OVERRIDE')
    counts=parent.validate_row(raw,shadow,rp,observation,propagations)
    x=inputs(raw,row);cs=row['candidates'];pair=active and row['trigger'] and row['two_choice'] and not row['merge'] and len(cs)==2 and all(c['legal_message'] is not None for c in cs)
    reason='NONNAV_EXACT_PARENT' if not active else 'CLOSED_EXACT_PARENT' if not row['trigger'] else 'PRESERVE_PARENT_PAIR_SCOPE'
    eligible=False;F=0;scored=0;worlds=0;occupancy=0;p=None;calc=None;chosen=n['original'];L=int(raw['task']['horizon'])-t
    if pair and L<2:reason='NO_SECOND_TRANSITION_PARENT'
    elif pair:
        support,_=nav.current_support(raw,row);normal=normal_signature(system,raw,row,x);sigs=[signature(system,raw,row,c,normal) for c in cs]
        p=S.choice.value.prepare(support,[v[:27] for v in x],[s['env_actions'] for s in sigs],L)
        need(equal(n['world_summary'],p['world_summary']) and equal(n['member_view_consensus'],p['consensus']),'EXACT_PUBLIC_IMAGE_SUPPORT')
        worlds=p['world_summary']['worlds'];occupancy=p['world_summary']['occupancy_triple_checks'];other=1-n['original']
        guard=bool(np.any(p['goals'][other]>p['goals'][n['original']]))
        if guard:reason='PRESERVE_IMMEDIATE_ARRIVAL'
        elif not p['sufficient']:reason='AMBIGUOUS_COMPLETE_NEXT_IMAGE_PARENT'
        else:
            eligible=True;expected=[]
            for physical_next,sig in zip(p['views'],sigs):
                msg=[np.asarray(z,np.float32) for z in sig['payloads']]
                expected.append([np.concatenate([physical_next[i],*msg[i:],*msg[:i]]).astype(np.float32) for i in range(3)])
            need(equal(expected,n['virtual_inputs']),'ACTUAL_PUBLIC_NEXT_INPUT_AND_NATIVE_PAYLOAD')
            cache=[[(v,np.asarray(row['q'][i],np.float32))] for i,v in enumerate(x)]
            qq=n['virtual_Q'];jj=n['virtual_joints'];outputs=20 if system=='RIAL' else 5
            need(len(qq)==len(jj)==2,'TWO_ACTUAL_REFERENCE_BRANCHES')
            for b,views in enumerate(expected):
                q=np.asarray(qq[b]);need(q.dtype==np.float32 and q.shape==(3,outputs) and np.isfinite(q).all(),'SAVED_REFERENCE_FP32_FINITE')
                need(equal(np.argmax(q,axis=1).astype(np.int64).tolist(),jj[b]),'NATIVE_GREEDY_REFERENCE_JOINTS')
                for i,v in enumerate(views):
                    hit=next((oldq for old,oldq in cache[i] if np.array_equal(v,old)),None)
                    if hit is None:cache[i].append((v,q[i]));F+=1
                    else:need(np.array_equal(hit,q[i]),'EXACT_SAME_INPUT_REFERENCE_REUSE')

            scores=[]
            for w,j in zip(p['successors'],jj):
                second=S.choice.value.advance(w,np.asarray(j,np.int64)%5)
                c=(S.choice.value.distances(w)==0).sum(axis=1)
                e=np.sort(np.minimum(S.choice.value.distances(second),L-1),axis=1)
                scores.append(c*(c+1)-3+9*(L-1)-2*(e[:,0]+2*e[:,1]+3*e[:,2]))
            delta=scores[n['original']]-scores[other];lo,hi=int(delta.min()),int(delta.max());changed=lo>0;chosen=other if changed else n['original'];scored=len(delta)
            reason='STRICT_SAME_WORLD_NATIVE_BACKUP' if changed else 'NO_STRICT_BACKUP_KEEP_PARENT'
            calc=dict(schema=S.SCHEMA,original=n['original'],chosen=chosen,changed=changed,lower=lo,upper=hi,current_arrival_guard=False,worlds=scored,reason=reason,
                continuation='ONE_NATIVE_GREEDY_STEP_NO_NEXT_ATTACK_THEN_IDEAL_ARRIVAL',unselected_G='NOT_MEASURED')
    need(n['eligible']==eligible and n['reason']==reason and n['chosen']==chosen and n['changed']==(chosen!=n['original']),'EXACT_DECLARED_BACKUP_CHOICE')
    need(equal(n['calculation'],calc) and n['extra_F']==F,'EXACT_INTEGER_VALUE_AND_QUERY_COST')
    if not eligible:
        need(all(n.get(k) is None for k in ('virtual_inputs','virtual_Q','virtual_joints')),'NO_REFERENCE_OUTSIDE_SCOPE')
    else:need(n['continuation']==calc['continuation'],'DECLARED_CONTINUATION_IDENTITY')
    need(row.get('chosen')==n['chosen'],'FINAL_NATIVE_CHOICE')
    if row['trigger']:
        normal=normal_signature(system,raw,row,x);sigs=[signature(system,raw,row,c,normal) for c in cs];c=cs[chosen];ri=raw['agent_order'].index(c['receiver'])
        if n['changed']:
            response=n['parent_response']
            if system=='OBS':
                need(response['discrete_msg_index']==response['joint_index']=='NOT_APPLICABLE_OBS','OBS_NATIVE_MARKERS')
                response={k:response[k] for k in ('env_actions','payloads')}
            need(equal(response,sigs[n['original']]),'REAL_PARENT_RESPONSE_WITNESS')
        need(equal(delivered(system,row),sigs[chosen]) and equal(row['outbound_payloads'],sigs[chosen]['payloads']) and row['receiver']==c['receiver'],'ACTUAL_SELECTED_DELIVERY')
        need(row['sent']==int(c['legal_message'] is not None and c['norm']>0) and row['env_changed']==int(normal['env_actions'][ri]!=sigs[chosen]['env_actions'][ri]) and row['full_changed']==int(not equal(normal,sigs[chosen])),'ACTUAL_SELECTED_INPUT_FLAGS')
    counts.update(backup_eligible=int(eligible),backup_changes=int(n['changed']),backup_scored_worlds=scored,backup_worlds=worlds,backup_occupancy_checks=occupancy,backup_F=F)
    for k,v in BINDINGS.items():need(counts[k]==row['costs'].get(v,0),'BACKUP_COST_'+v)
    return counts
