from collections import Counter
from unittest.mock import patch
import bounded_age_candidate as S
import response_diverse_readback_core as parent
from anchor_evidence import equal
need=S.need
delivered=parent.delivered
BINDINGS=dict(parent.BINDINGS,age_comparisons='bounded_age_public_comparisons',age_propagations='bounded_age_public_propagations',age_choice_changes='bounded_age_choice_changes')

def validate_row(raw,row,rp,observation=None,propagations=None):
    n=row[S.FIELD];t=row['t'];active=raw['task']['system']=='RIAL' and raw['task']['environment'] in S.age.P.CONFIG
    need(n['schema']==S.SCHEMA and n['parent']==S.PARENT and n['actual_t']==t and n['active']==active,'CAUSAL_AGE_METHOD_IDENTITY')
    need(n['extra_F']==n['extra_B']==n['extra_PGD']==n['extra_random_draws']==0 and n['complete_G']=='NOT_MEASURED','NO_NEW_QUERIES_OR_G')
    comparisons=[];original=S.parent.core.terminal.choose
    if active:
        need(observation is not None and propagations is not None,'INDEPENDENT_COMPLETE_PUBLIC_HISTORY_REQUIRED')
        need(equal(n['observation'],observation) and n['public_propagations']==propagations,'SAVED_CAUSAL_SUPPORT_AND_ACTIONS')
    else:
        need(observation is None and propagations is None and 'observation' not in n,'PRESERVED_NONTRAFFIC_SCOPE')
    def choose(alias,programs,branches,at,horizon):
        need(active and at==t and alias==raw['task']['environment'],'SAME_CAUSAL_MODEL_ROOT')
        old=original(alias,programs,branches,at,horizon);new=S.choose(old,observation['bounds'])
        comparisons.append(dict(old=old['selected_index'],new=new['selected_index'],choice_changed=old['selected_index']!=new['selected_index']))
        return new
    if active:
        with patch.object(S.parent.core.terminal,'choose',side_effect=choose):counts=parent.validate_row(raw,row,rp)
    else:counts=parent.validate_row(raw,row,rp)
    need(equal(n['model_comparisons'],comparisons) and len(comparisons)<=1,'EXACT_BOUNDED_CHOICE_AND_ORIGINAL_REFERENCE')
    counts.update(age_comparisons=0 if not active else observation['support_comparisons'],
        age_propagations=0 if not active else propagations,age_choice_changes=sum(d['choice_changed'] for d in comparisons))
    for k,v in BINDINGS.items():need(counts[k]==row['costs'].get(v,0),'CAUSAL_AGE_COST_'+v)
    return counts
