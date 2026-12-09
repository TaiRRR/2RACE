import ast,hashlib
import context as C
OUT=C.ROOT/'diagnostics/PUBLIC_AGE_BOUNDED_PROGRAM_COST'

def main():
    source=(C.ROOT/'check_response_diverse.py').read_text('utf-8')
    start=source.index('def run():');stop=source.index("if __name__=='__main__':")
    run=source[start:stop]
    run=run.replace("'response_diverse_program'","'bounded_age_program'").replace("'response_diverse_program.py'","'bounded_age_program.py'")
    run=run.replace("note=data[S.FIELD];model=note.get", "note=data[S.parent.FIELD];model=note.get")
    run=run.replace("assert 0<len(plan['cases'])<=2", "assert len(plan['cases'])==1")
    run=run.replace("loaded=True;p=public_from_saved", "loaded=True;p=public_from_saved")
    at="assert p.phis['weighted']==result['phi'];obs="
    replacement="""support=S.age.AgeSupport(p.alias)
                for prior in raw['steps'][:t]:
                    xs=inputs(raw,prior);support.observe([x[:p.layout.physical] for x in xs],int(prior['t']))
                    support.advance(list(map(int,prior['actual_response']['env_actions'])),int(prior['t']))
                setattr(p,S.MEMORY,support)
                assert p.phis['weighted']==result['phi'];obs="""
    assert at in run;run=run.replace(at,replacement)
    at="assert model is not None,'PREDECLARED_DOMAIN_MUST_REACH_MODEL'"
    replacement=at+"""
                original_model=old[S.parent.FIELD]['supply']['model']
                assert equal(model['choice']['costs'],original_model['choice']['costs'])
                assert equal(model['branches'],original_model['branches'])
                assert model['choice']['selected_index']==case['history_choice']!=case['old_choice']
                assert equal(model['choice']['public_age_bounds'],case['public_age_bounds'])
                assert data[S.FIELD]['model_comparisons']==[dict(old=case['old_choice'],new=case['history_choice'],choice_changed=True)]
                assert getattr(p,S.MEMORY).next_t==t+1
                assert note['applied'],'FIXED_CHANGED_PROGRAM_MUST_USE_ORIGINAL_SECOND10'
"""
    assert at in run;run=run.replace(at,replacement)
    run=run.replace('PASS_TWO_FIXED_PRODUCTION_CALLS','PASS_ONE_FIXED_PRODUCTION_CALL')
    run=run.replace('RESPONSE_DIVERSE','BOUNDED_AGE').replace('response_diverse_fixed','bounded_age_fixed')

    run=run.replace('COMPLETE_PREDECLARED_TWO_RESPONSE_DIVERSE_INPUTS','COMPLETE_ONE_PUBLIC_AGE_INPUT')
    header='''"""One source-bound full production call; <=20PGD, no environment or TRAIN."""
import copy,hashlib,os,random,sys,time,traceback
from collections import Counter
import numpy as np
import torch
import context as C
import bounded_age_program as S
from anchor_evidence import inputs,equal
from scope_diagnostic import public_from_saved
from inspect_delayed_control_witness import plain
from rial_eval.storage import write_trajectory
from dispatch_guard import verify
OUT=C.ROOT/'diagnostics/PUBLIC_AGE_BOUNDED_PROGRAM_COST'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def bind(p):return dict(path=str(p),sha256=sha(p))
'''
    dest=C.ROOT/'check_bounded_age_program.py';assert not dest.exists()
    full=header+run+"\nif __name__=='__main__':run()\n";ast.parse(full);dest.write_text(full,encoding='utf-8')
    print('BOUNDED_AGE_CHECKER_CREATED_NOT_EXECUTED',flush=True)

if __name__=='__main__':main()
