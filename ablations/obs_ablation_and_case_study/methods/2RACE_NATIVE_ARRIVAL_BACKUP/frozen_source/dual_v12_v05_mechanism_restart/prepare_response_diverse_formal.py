import ast,hashlib,re
from pathlib import Path
import context as C
ROOT=C.ROOT;OUT=ROOT/'diagnostics/PUBLIC_RESPONSE_DIVERSE_PROGRAM'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
ids=[int(re.match(r'R(\d+)',p.name)[1]) for p in (ROOT/'candidates').iterdir() if p.is_dir() and re.match(r'R\d+',p.name)]
assert max(ids)==93
paid=C.read(OUT/'TECHNICAL_RECEIPT.json');plan=C.read(OUT/'CASE_PLAN.json');assert paid['status']=='PASS_TWO_FIXED_PRODUCTION_CALLS'
for n,h in plan['sources'].items():assert sha(ROOT/n)==h
name='R94_PREDICTED_RESPONSE_DIVERSITY';src=ROOT/'response_diverse_program.py';dest=ROOT/'response_diverse_candidate.py';assert not dest.exists()
s=src.read_text('utf-8').replace("PROPOSAL='UNREGISTERED_RESPONSE_DIVERSE_PROGRAM'",f"PROPOSAL='{name}'");assert s!=src.read_text('utf-8');ast.parse(s);dest.write_text(s,encoding='utf-8')
C.atomic(OUT/'FORMAL_IDENTITY_BINDING.json',dict(candidate=name,parent='R84_FIRST_RESPONSE_DOMINANCE_PROGRAM',prototype_sha256=sha(src),formal_sha256=sha(dest),difference='Candidate identity only; no algorithm or parameter changes.',goal_revision='USER_GOAL_OBS12_RIAL11_20261026'))
C.atomic(OUT/'PROMOTION_DECISION.json',dict(status='PROMOTE_RESPONSE_DIVERSE_ORIGINAL594',candidate=name,
    evidence='22 synthetic checks; two paid native checks PASS. TJ-S desired class6/7 realized and actual delivery changed vsR84; TJ-L no accepted program and exact parent fallback.',
    limits='No environment or future G in fixed checks. R89 source witnesses are development technical evidence, not independent efficacy validation. No claim that local diversity improves full return.',
    main_factor='Allocate finite feedback to predicted downstream full-response diversity; whole R84 base, reused R89 public feedback/cost and actual program actuator.',
    own_technical=paid['costs'],environment_calls=0,TRAIN=False,not_registered_until_freeze=True,utc=C.utc()))
s=(ROOT/'broadcast_adjoint_readback_core.py').read_text('utf-8').replace('broadcast_adjoint','response_diverse').replace('BROADCAST_ADJOINT','RESPONSE_DIVERSE')
s=s.replace("'model_B':'response_diverse_model_B',", "'frontier_F':'response_diverse_frontier_F','frontier_B':'response_diverse_frontier_B','frontier_rows':'response_diverse_frontier_rows','frontier_linear_programs':'response_diverse_frontier_linear_programs','model_branches':'response_diverse_model_branches','model_steps':'response_diverse_model_steps',")
s=s.replace("for field in ('model_F','model_B')", "for field in ('model_F','frontier_F','frontier_B','frontier_rows','frontier_linear_programs','model_branches','model_steps')")
p=ROOT/'response_diverse_readback_core.py';assert not p.exists();p.write_text(s,encoding='utf-8')
print('R94_FORMAL_IDENTITY_BOUND_NOT_YET_FROZEN',flush=True)
