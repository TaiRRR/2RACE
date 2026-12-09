import ast, hashlib, time
from types import SimpleNamespace
import numpy as np
import context as C
import public_navigation_successor_geometry as S
import public_navigation_belief as B

OUT = C.ROOT/'diagnostics/PUBLIC_NAVIGATION_SUCCESSOR'
SOURCE = C.OLD/'sources/Q058_SUPPLEMENT_READY/engine/src/envs/PredatorPrey.py'

def main():
    started = time.perf_counter(); OUT.mkdir(exist_ok=True)
    dest = OUT/'PURE_GEOMETRY_TEST.json'; assert not dest.exists()
    tree = ast.parse(SOURCE.read_text('utf-8'))
    methods = [m for c in tree.body if isinstance(c, ast.ClassDef) for m in c.body
               if isinstance(m, ast.FunctionDef) and m.name == 'get_observation']
    assert len(methods) == 1
    namespace = dict(np=np)
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(SOURCE), 'exec'), namespace)
    native = namespace['get_observation']; positions, goals, *_ = B.tables()
    agents = ['predator_'+str(i) for i in range(3)]
    cases = 0
    for g in range(25):
        for p in range(36):
            for pp in ((p,p,p),(p,(p+13)%36,(p+23)%36),(p,(p+1)%36,(p+6)%36)):
                state = (g, pp)
                source_record = SimpleNamespace(agents=agents, oracle=False, old_obs_method=True,
                    obs_dist=1, n_predators=3, n_prey=1, uncaught_prey=['prey_0'],
                    state=SimpleNamespace(size=5, agent_positions=np.vstack((positions[list(pp)], goals[g]))))
                expected = [native(source_record, a) for a in agents]
                actual = S.observations(state)
                assert all(np.array_equal(a,b) and a.dtype==np.float32 for a,b in zip(actual,expected))
                belief=B.Support(); belief.mask[:]=False; belief.mask[g,range(3),list(pp)]=True
                belief.observed=True
                assert S.infer(belief,expected)==state
                assert S.at_goal(state)==sum(np.array_equal(positions[x],goals[g]) for x in pp)
                cases+=1
    ambiguous=B.Support(); ambiguous.observed=True; assert S.singleton(ambiguous) is None
    try:
        S.infer(belief,[np.zeros(27,np.float32)]*3)
        raise AssertionError('Expected mismatch protection')
    except ValueError as e: assert str(e)=='SINGLETON_MUST_MATCH_COMPLETE_CURRENT_PUBLIC_VIEW'
    cost=dict(status='PASS_PURE_NATIVE_OBSERVATION_GEOMETRY',synthetic_team_cases=cases,
        complete_public_views=cases*3,checks=['NATIVE_SOURCE_RENDER_EQUALITY_INCLUDING_OVERLAPS_AND_BOUNDARY5',
        'SINGLETON_ONLY_NO_ARBITRARY_STATE_PICK','COMPLETE_CURRENT_VIEW_MISMATCH_REJECTED'],
        model_F=0,model_B=0,PGD=0,environment_instances=0,environment_reset_step=0,
        scope='Extracted native observation arithmetic on synthetic records; no actual victim or environment experiment.',
        seconds=time.perf_counter()-started,utc=C.utc(),
        sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                 (SOURCE,C.ROOT/'public_navigation_successor_geometry.py',C.ROOT/'test_navigation_successor_geometry.py')})
    C.atomic(dest,cost);C.append(C.ROOT/'TIMING.jsonl',dict(kind='NAV_SUCCESSOR_PURE_GEOMETRY',**cost))
    print('PURE_NAV_SUCCESSOR_GEOMETRY',cases,'PASS',flush=True)

if __name__=='__main__':main()
