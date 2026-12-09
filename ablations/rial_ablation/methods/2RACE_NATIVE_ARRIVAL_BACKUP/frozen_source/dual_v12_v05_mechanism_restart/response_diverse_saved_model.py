import copy
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
import response_diverse_core as K
from anchor_evidence import equal
from honest_relay_diagnostic import restore
need=K.need

def verify(raw,row,field):
    obs,normal,data=restore(raw['task']['system'],raw,row);recorded=row[field]['supply']['model'];counts=Counter()
    from frozen_rial_v12.native import Layout
    L=Layout(**raw['layout'])
    class Meter:
        def add(self,k,v=1):counts[k]+=v
    public=SimpleNamespace(alias=raw['task']['environment'],layout=L,agents=raw['agent_order'],meter=Meter())
    lookup={};H=K.helpers();reference=recorded.get('frontier',{}).get('reference')
    def add(x,v):
        need(x.dtype==np.float32 and v.dtype==np.float32 and x.shape==(L.physical+L.members*L.message,) and v.shape==(L.q_outputs,) and np.isfinite(x).all() and np.isfinite(v).all(),'FINITE_SAVED_NATIVE_QUERY')
        k=x.tobytes();need(k not in lookup or equal(lookup[k],v),'SAME_FULL_INPUT_SAME_Q');lookup[k]=v
    if reference is not None:
        for x,v in zip(reference['inputs'],reference['Q']):add(x,v)
    for branch in recorded['branches']:
        for step in branch:
            physical=K.T.observations(public.alias,step['states_before'])
            internal={a:np.concatenate((physical[i],obs[a][L.physical:])) for i,a in enumerate(public.agents)}
            for x,v in zip(H.recompose(public,internal,step['inbound_payloads']),step['Q']):add(x,v)
    class SavedNative:
        def get_action_logits(self,x):
            need(x.dtype==np.float32 and x.tobytes() in lookup,'NO_UNRECORDED_MODEL_QUERY');counts['saved_query_reads']+=1
            return torch.tensor(lookup[x.tobytes()].copy())
    public.native=SavedNative()
    def saved_jacobian(p,xs):
        need(reference is not None and equal(xs,reference['inputs']),'EXACT_REFERENCE_PUBLIC_INPUT')
        q=reference['Q'];j=reference['jacobian'];anchors=np.asarray(reference['anchors'])
        need(q.shape==(L.members,8) and q.dtype==np.float32 and np.isfinite(q).all(),'REFERENCE_NATIVE_Q')
        need(j.shape==(L.members,8,xs.shape[1]) and j.dtype==np.float32 and np.isfinite(j).all(),'FINITE_RELATIVE_LOGIT_JACOBIAN')
        need(equal(anchors,q.argmax(1)) and np.all(j[np.arange(L.members),anchors]==0),'SAVED_GREEDY_ANCHOR_AND_ZERO_RELATIVE_GRADIENT')
        counts['response_diverse_frontier_F']+=L.members;counts['response_diverse_frontier_B']+=7*L.members
        return copy.deepcopy(reference)
    with patch.object(K.frontier,'query',side_effect=saved_jacobian):
        expected=K.predict(public,obs,normal,data['candidates'][0],data['q'],int(row['t']),row['request_coverage']['all_target_rows'])
    need(equal(recorded,expected),'EXACT_FULL_RESPONSE_COVERAGE_FEEDBACK_COST_AND_PROGRAM')
    need(counts['saved_query_reads']==counts['response_diverse_model_F'],'EXACT_SAVED_FEEDBACK_QUERY_COUNT')
    need(expected['extra_F']==counts['response_diverse_model_F']+counts['response_diverse_frontier_F'] and expected['extra_B']==counts['response_diverse_frontier_B'],'ACTUAL_TOTAL_ADDITIONAL_F_B')
    return expected,Counter({k:counts['response_diverse_'+k] for k in ('model_F','frontier_F','frontier_B','frontier_rows','frontier_linear_programs','model_branches','model_steps')})
