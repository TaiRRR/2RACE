import math
import public_traffic_conflict as P
need=P.need
identity=lambda r:tuple(int(r[k]) for k in ('receiver_index','target','slot'))

def choose(alias,physical,normal,rows,original):
    note=dict(reason='NONTRAFFIC_OR_NOT_TWO_EXACT_PARENT',changed=False,decoded=None,
        normal_conflicts=None,original_conflict_deltas=[],finite_nonlocal_rows=0,positive_nonlocal_rows=0,
        selected_row=None,selected_conflict_delta=None,kinematic_predictions=0)
    if alias not in P.CONFIG or len(original)!=2:return list(original),note
    decoded,reason=P.decode(alias,physical);note['public_decode_status']=reason
    if decoded is None:note['reason']='AMBIGUOUS_PUBLIC_EXACT_PARENT';return list(original),note
    note['decoded']=decoded;base,deltas=P.request_deltas(alias,decoded,normal,original)
    note.update(normal_conflicts=base,original_conflict_deltas=deltas,kinematic_predictions=3)
    if any(v>0 for v in deltas):
        note['reason']='ORIGINAL_REQUEST_ALREADY_CONFLICT_EXACT_PARENT';return list(original),note
    finite=[r for r in rows if not r['locally_eligible'] and r['gradient_L2']>0 and r['normal_regret']>0
        and r['distance'] is not None and math.isfinite(r['distance'])]
    need(all(r['distance']>=1 for r in finite),'TRUE_NONLOCAL_ROW_NOT_FALSE_LOCAL_LABEL')
    _,fd=P.request_deltas(alias,decoded,normal,finite);note['kinematic_predictions']+=1+len(finite)
    positive=[(r,d) for r,d in zip(finite,fd) if d>0];note.update(finite_nonlocal_rows=len(finite),positive_nonlocal_rows=len(positive))
    if not positive:note['reason']='NO_POSITIVE_NONLOCAL_CONFLICT_EXACT_PARENT';return list(original),note
    row,delta=min(positive,key=lambda v:(-v[1],v[0]['distance'],-v[0]['normal_regret'],*identity(v[0])))
    need(identity(row)!=identity(original[0]) and identity(row)!=identity(original[1]),'NEW_NONLOCAL_SECOND')
    note.update(reason='PUBLIC_CONFLICT_NONLOCAL_SECOND',changed=True,selected_row=dict(row),selected_conflict_delta=delta)
    return [original[0],row],note
