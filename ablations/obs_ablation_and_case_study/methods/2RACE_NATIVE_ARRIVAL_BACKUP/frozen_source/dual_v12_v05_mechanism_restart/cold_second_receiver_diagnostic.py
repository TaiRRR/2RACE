import sys
from pathlib import Path
if '--syntax-only' in sys.argv:
    import ast,hashlib,json
    root=Path(__file__).resolve().parent;data=Path(__file__).read_bytes();ast.parse(data.decode('utf-8'),filename=__file__)
    (root/'diagnostics/COLD_SECOND_RECEIVER_BUDGET/AST_RECEIPT.json').write_text(json.dumps(dict(
        status='PASS_AST_ONLY',source_sha256=hashlib.sha256(data).hexdigest(),real_model_queries=0,
        environment_queries=0,science_executed=False),indent=2),encoding='utf-8')
    print('COLD_SECOND_RECEIVER_AST_PASS');raise SystemExit(0)

import copy,hashlib,importlib,json,math,time
from collections import Counter
import numpy as np
import torch
import context as C
from global_scope import R04,install
from scope_diagnostic import public_from_saved
from anchor_evidence import equal,inputs
from rial_eval.storage import read_trajectory,write_trajectory
from frozen_rial_v12.runtime import plain

ROOT=C.ROOT/'diagnostics/COLD_SECOND_RECEIVER_BUDGET'
CONTROL=C.ROOT/'diagnostics/COLD_MIDPATH_NATIVE_W'
KIND='COLD_SECOND_RECEIVER_BUDGET'
SOURCES=('cold_second_receiver_diagnostic.py','context.py','global_scope.py','scope_diagnostic.py',
         'anchor_evidence.py','test_restart.py','cold_scope.py','mechanism.py')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def hashes():return {name:sha(C.ROOT/name) for name in SOURCES}
def prefix(system):return 'frozen_v12' if system=='OBS' else 'frozen_rial_v12'
def canonical(system,response):
    fields=('env_actions','payloads') if system=='OBS' else ('env_actions','discrete_msg_index','joint_index','payloads')
    return {k:response[k] for k in fields}


def native_bindings():
    source=C.read(C.ROOT/'candidates/R24_COLD_VERIFIED_MIDPATH_SUPPORT/SOURCE_RECEIPT.json')
    wanted={'frozen_v12.attack','frozen_v12.native','frozen_v12.realized_receivers',
        'frozen_rial_v12.attack','frozen_rial_v12.native','frozen_rial_v12.realized_receivers',
        'perturbation_algs.PerturbCraftAlgs','perturbation_algs.PerturbLocAlgs',
        'custom_cleverhans.projected_gradient_descent','custom_cleverhans.fast_gradient_method','custom_cleverhans.utils',
        'v12eval.rng','rial_eval.rng','marl_algs.observation_sharing','marl_algs.RIAL'}
    found={r['module']:dict(module=r['module'],path=r['path'],sha256=r['sha256'])
        for r in source['external_sources']+source['kernel'] if r['module'] in wanted}
    if set(found)!=wanted:raise ValueError('EXISTING_NATIVE_W_DEPENDENCY_BINDINGS_REQUIRED')
    for record in found.values():
        if sha(record['path'])!=record['sha256']:raise ValueError('ORIGINAL_NATIVE_W_SOURCE_DRIFT:'+record['module'])
    for name,digest in source['parent_receipt']['original_archived_sources'].items():
        if sha(C.ROOT/name)!=digest or sha(C.ROOT/'candidates'/R04/'code'/name)!=digest:raise ValueError('PURE_R04_PARENT_SOURCE_DRIFT')
    return [found[name] for name in sorted(found)]


def second_receiver(agents,scores,first):
    if first not in agents or len(scores)!=len(agents) or not all(math.isfinite(v) and v>=0 for v in scores):
        raise ValueError('ORIGINAL_ALLOWED_RECEIVER_SCORES_REQUIRED')
    selected=None
    for i,agent in enumerate(agents):
        if agent!=first and (selected is None or scores[i]>scores[selected]):selected=i
    if selected is None:raise ValueError('SECOND_ALLOWED_RECEIVER_REQUIRED')
    return agents[selected]


class Trace:
    def __init__(self,public,base,native):
        self.public,self.base,self.native=public,np.asarray(base,np.float32),native
        self.slot=None;self.records=[];self.ranking=[];self.final=None;self.seconds=0.
    def capture(self,mod,args,out):
        clock=time.perf_counter();q=out[0] if isinstance(out,tuple) else out
        q=q[0] if q.ndim==2 and q.shape[0]==1 else q
        if len(self.ranking)<2:
            record=dict(input=args[0].detach().cpu().numpy().copy(),q=q.detach().cpu().numpy().copy());self.ranking.append(record)
            if len(self.ranking)==2:
                def grad(g):
                    began=time.perf_counter();record['gradient']=g.detach().cpu().numpy().copy();self.seconds+=time.perf_counter()-began
                args[0].register_hook(grad)
        self.seconds+=time.perf_counter()-clock
    def observe(self,full,q):
        clock=time.perf_counter();record=dict(input=full.detach().cpu().numpy().copy(),q=q.detach().cpu().numpy().copy())
        self.records.append(record)
        def grad(g):
            began=time.perf_counter();record['gradient']=g.detach().cpu().numpy().copy();self.seconds+=time.perf_counter()-began
        full.register_hook(grad);self.seconds+=time.perf_counter()-clock
    def finish(self,point,q):self.final=dict(point=point,q=q)
    def saved(self):return dict(slot=self.slot,ranking=self.ranking,records=self.records,final=self.final,observer_seconds=self.seconds)


def pair(public,system,obs,normal,q,scores,seeds,first,actual_t,progress=None):
    if isinstance(actual_t,bool) or not isinstance(actual_t,int) or not 0<=actual_t<public.layout.horizon:
        raise ValueError('ACTUAL_NATIVE_TIME_REQUIRED')
    if any(type(seeds.get(k)) is not int for k in ('BASE','ALT','SELECTION')):raise ValueError('REAL_NATIVE_SEARCH_SEED_ENTRY_REQUIRED')
    attack=importlib.import_module(prefix(system)+'.attack');native=importlib.import_module(prefix(system)+'.native')
    selector=importlib.import_module(prefix(system)+'.realized_receivers').select_actual
    second=second_receiver(public.agents,scores,first);constructors=[];traces=[]
    if progress is not None:progress.update(constructors=constructors,traces=traces,first=first,second=second,actual_t=actual_t,seeds=seeds)
    for receiver,role in ((first,'BASE'),(second,'ALT')):
        trace=Trace(public,obs[receiver],native);handle=public.native.Q_1.register_forward_hook(trace.capture)
        try:c=attack.constructor(public,obs,receiver,normal,None,seeds[role],10,'weighted',trace=trace)
        finally:handle.remove();traces.append(trace.saved())
        c.update(receiver=receiver,normal_receiver_input=obs[receiver]);constructors.append(c)
    chosen,regret,merged,two=selector(q,normal,public.agents,constructors,public.layout) if system=='RIAL' else selector(q,normal,public.agents,constructors)
    return dict(actual_t=actual_t,first=first,second=second,seeds=seeds,constructors=constructors,traces=traces,
        chosen=chosen,candidate_regret=regret,merge=merged,two_choice=two,selected_signature=constructors[chosen]['signature'],
        environment_queries=0,G='NOT_MEASURED',scope='MODEL_SIDE_SELECTED_NATIVE_RESPONSE_NOT_ENVIRONMENT_DELIVERY')


def validate(saved,control,layout,agents):
    system=saved['case']['system'];native=importlib.import_module(prefix(system)+'.native');L=native.Layout(**layout)
    data=saved['pair'];q=np.asarray(saved['source_step']['q'],np.float32);scores=saved['source_step']['selection']['scores']
    first=saved['source_step']['selection']['native_receiver'];second=second_receiver(agents,scores,first)
    if (data['first']!=first or data['second']!=second or data['actual_t']!=saved['case']['t']
            or data['seeds']!=saved['native_seed_entry'] or len(data['constructors'])!=2):raise ValueError('PAIR_RECEIVER_TIME_SEED_IDENTITY')
    for i,(c,trace) in enumerate(zip(data['constructors'],data['traces'])):
        receiver=first if i==0 else second;ri=agents.index(receiver);base=np.asarray(saved['inputs'][receiver],np.float32)
        if (c['receiver']!=receiver or c['iterations']!=10 or c['seed']!=data['seeds']['BASE' if i==0 else 'ALT']
                or c['loss']!='weighted' or c.get('objective') is not None or c['target'] is not None
                or not equal(c['label_q'],q[ri]) or len(trace['ranking'])!=2 or len(trace['records'])!=10):
            raise ValueError('ONLY_ORIGINAL_W10_OWN_NORMAL_Y_AND_SAMPLER')
        ranking=trace['ranking'];gradient=np.asarray(ranking[1]['gradient'],np.float32)
        if not all(equal(r['input'],base) and equal(r['q'],q[ri]) for r in ranking) or gradient.shape!=(L.width,) or not np.isfinite(gradient).all():
            raise ValueError('REAL_PAID_NORMAL_W_SLOT_RANKING')
        g=torch.tensor(gradient);block=torch.stack([g[L.physical+j*L.message:L.physical+(j+1)*L.message].abs().sum() for j in range(L.members)])
        slot=int(torch.argsort(-block)[0])
        if slot!=c['slot'] or slot!=trace['slot'] or float(block.max())!=scores[ri]:raise ValueError('ORIGINAL_NATIVE_W_L1_SLOT_NOT_GEOMETRY_SLOT')
        lo=L.physical+slot*L.message
        if not equal(c['initial'],trace['records'][0]['input'][lo:lo+L.message]):raise ValueError('ACTUAL_NATIVE_RANDOM_INITIAL')
        for record in trace['records']:
            if not np.isfinite(record['q']).all() or not np.isfinite(record['gradient']).all():raise ValueError('PAID_W10_NONFINITE')
            if native.check(base,np.asarray(record['input'],np.float32),L,slot)[0]>1.+2e-6:raise ValueError('ORIGINAL_FLOAT32_QUERY_SCOPE')
        point,legal=native.resolve(base,c['raw'],L,slot);norm=0. if point is None else native.check(base,point,L,slot)[0]
        if not equal(point,c['point']) or not equal(legal,c['legal']) or norm!=c['norm'] or norm>1.:raise ValueError('ORIGINAL_FINAL_SINGLE_SLOT_NATIVE_RESOLVER')
    a=data['constructors'][0];reference=control['trace']['records']
    if (not equal(a['initial'],control['constructor']['initial']) or a['slot']!=control['constructor']['slot']
            or not equal(a['label_q'],control['constructor']['label_q']) or len(reference)!=20):raise ValueError('PRESERVED_ORIGINAL_BASE_W20_CONTROL')
    for actual,prior in zip(data['traces'][0]['records'],reference[:10]):
        if any(not equal(actual[k],prior[k]) for k in ('input','q','gradient')):raise ValueError('ACTUAL_BASE10_ORIGINAL_PAID20_PREFIX_BYTES')
    if not equal(a['raw'],reference[10]['input']):raise ValueError('ORIGINAL_UPDATE10_IS_PAID_INPUT11')
    selector=importlib.import_module(prefix(system)+'.realized_receivers').select_actual
    expected=selector(q,saved['normal'],agents,data['constructors'],L) if system=='RIAL' else selector(q,saved['normal'],agents,data['constructors'])
    if not equal(expected,(data['chosen'],data['candidate_regret'],data['merge'],data['two_choice'])):
        raise ValueError('ORIGINAL_FULL_SIGNATURE_MERGE_AND_NORMAL_Q_SELECTOR')
    if not equal(data['selected_signature'],data['constructors'][data['chosen']]['signature']):raise ValueError('ONE_MODEL_SIDE_NATIVE_SELECTION')
    evidence=saved['runtime_evidence'];costs=evidence['costs'];finals=sum(c['point'] is not None for c in data['constructors'])
    if (costs.get('victim_F_calls')!=26+finals or costs.get('victim_B_calls')!=22
            or costs.get('pgd_constructs')!=2 or costs.get('pgd_iterations')!=20
            or not equal(evidence['numpy_rng_before'],evidence['numpy_rng_after'])
            or not equal(evidence['torch_rng_before'],evidence['torch_rng_after']) or not evidence['parameters_unchanged']):
        raise ValueError('TWO_OWN_RANKS_20_PRIMARY_REAL_FEES_RNG_PARAMETERS')
    return dict(case=saved['case'],status='PASS_ORIGINAL_TWO_RECEIVER_W10_MODEL_ONLY',first=first,second=second,
        BASE_seed=data['seeds']['BASE'],ALT_seed=data['seeds']['ALT'],slots=[c['slot'] for c in data['constructors']],
        original_first10_paid_prefix_exact=True,source_t_exact=True,chosen=data['chosen'],regret=data['candidate_regret'],merge=data['merge'],
        selected_native_response_changed=not equal(canonical(system,data['selected_signature']['response']),canonical(system,control['constructor']['signature']['response'])),
        candidate_native_responses=[canonical(system,c['signature']['response']) for c in data['constructors']],
        selected_native_response=canonical(system,data['selected_signature']['response']),costs=costs,
        seconds=evidence['case_inclusive_seconds'],model_load_seconds_nested=evidence['model_load_seconds'],
        observer_seconds_nested=sum(t['observer_seconds'] for t in data['traces']),
        new_constructs=2,new_PGD=20,new_environment_queries=0,G='NOT_MEASURED',unselected_G='NOT_MEASURED')


def obs_fixture():
    from frozen_v12.native import Layout,PublicModel
    from marl_algs.observation_sharing import ObservationSharing
    L=Layout(9,3,2,3,6,20)
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__();self.linear=torch.nn.Linear(9,6)
            with torch.no_grad():
                gen=torch.Generator().manual_seed(7003);self.linear.weight.copy_(torch.randn(6,9,generator=gen)*.03);self.linear.bias.copy_(torch.arange(6)*.2)
        def forward(self,x):return self.linear(x),x[:2]
    net=Net().eval().requires_grad_(False);n=ObservationSharing.__new__(ObservationSharing)
    n.Q_1=net;n.device=torch.device('cpu');n.env_action_space=6;n.msg_space=2
    class Meter:
        def __init__(self):self.counts=Counter()
        def add(self,k,n=1):self.counts[k]+=n
    p=PublicModel(n,L,('a','b','c'),{'weighted':0.,'max':0.,'st':0.},'SYNTHETIC',Meter())
    def counter(mod,args,out):
        p.meter.add('synthetic_F_calls')
        if out[0].requires_grad:out[0].register_hook(lambda g:p.meter.add('synthetic_B_calls'))
    net.register_forward_hook(counter);p.parameter_versions=tuple(v._version for v in net.parameters())
    return p,{a:np.zeros(L.width,np.float32) for a in p.agents}


def check():
    from test_restart import fixture
    started=time.perf_counter();C.inherited.initialize_cpu();source=hashes();bound=native_bindings();checks=[];meters=[]
    if ((ROOT/'CHECK_RECEIPT.json').exists() and C.read(ROOT/'CHECK_RECEIPT.json').get('sources')==source
            and C.read(ROOT/'CHECK_RECEIPT.json').get('native_bindings')==bound):
        print('COLD_SECOND_RECEIVER_SYNTHETIC_REUSED');return
    try:
        assert second_receiver(('a','b','c'),[3.,1.,1.],'a')=='b';checks.append('HIGHEST_OTHER_ORIGINAL_ORDER_TIES')
        for system,factory in (('OBS',obs_fixture),('RIAL',lambda:fixture(False))):
            install(system);attack=importlib.import_module(prefix(system)+'.attack');native=importlib.import_module(prefix(system)+'.native')
            p,obs=factory();p.active_algorithm=R04;meters.append(p.meter);normal,q=p.normal(obs);first,selection=attack.select(p,obs,q,'weighted')
            trace=Trace(p,obs[first],native);handle=p.native.Q_1.register_forward_hook(trace.capture)
            try:control_c=attack.constructor(p,obs,first,normal,None,4401,20,'weighted',trace=trace)
            finally:handle.remove()
            control=dict(constructor=control_c,trace=trace.saved());before=Counter(p.meter.counts)
            numpy_before=np.random.get_state();torch_before=torch.get_rng_state().numpy().copy()
            data=pair(p,system,obs,normal,q,selection['scores'],dict(BASE=4401,ALT=4402,SELECTION=4403),first,7)
            synthetic=dict(p.meter.counts-before);costs={k.replace('synthetic_','victim_'):v for k,v in synthetic.items()}
            saved=dict(case=dict(system=system,t=7),pair=data,inputs=obs,normal=normal,native_seed_entry=data['seeds'],
                source_step=dict(q=q,selection=dict(selection,native_receiver=first)),runtime_evidence=dict(costs=costs,numpy_rng_before=numpy_before,
                numpy_rng_after=np.random.get_state(),torch_rng_before=torch_before,torch_rng_after=torch.get_rng_state().numpy(),
                parameters_unchanged=all(not v.requires_grad and v.grad is None for v in p.native.Q_1.parameters()),case_inclusive_seconds=0.,model_load_seconds=0.))
            result=validate(saved,control,vars(p.layout),list(p.agents));assert result['first']!=result['second']
            assert costs['victim_F_calls']==28 and costs['victim_B_calls']==22
            checks.append(system+'_ACTUAL_ORIGINAL_W10_OWN_RANKS_BASE20_PREFIX_NORMAL_Q_SELECTOR_F_B_RNG')
            selector=importlib.import_module(prefix(system)+'.realized_receivers').select_actual
            cs=copy.deepcopy(data['constructors']);receiver=cs[1]['receiver'];action=copy.deepcopy(normal[receiver])
            cs[0]['actions']=copy.deepcopy(normal)
            cs[0]['signature']['response']=native.response(normal,p.agents,p.layout) if system=='RIAL' else native.response(normal,p.agents)
            if system=='RIAL':action[1]=0 if action[1]!=0 else 1
            else:action[0]=int(np.argmin(q[p.agents.index(receiver)]))
            cs[1]['actions'][receiver]=action
            cs[1]['signature']['response']=native.response(cs[1]['actions'],p.agents,p.layout) if system=='RIAL' else native.response(cs[1]['actions'],p.agents)
            chosen=selector(q,normal,p.agents,cs,p.layout)[0] if system=='RIAL' else selector(q,normal,p.agents,cs)[0]
            assert chosen==1
            if system=='RIAL':assert cs[1]['actions'][receiver][0]==normal[receiver][0]
            checks.append(system+'_PURE_ORIGINAL_SELECTOR_SECOND_RECEIVER_FULL_NATIVE_RESPONSE')
        record=dict(status='PASS',sources=source,native_bindings=bound,checks=checks,real_model_queries=0,environment_queries=0,
            costs=plain(sum((Counter(m.counts) for m in meters),Counter())),seconds=time.perf_counter()-started)
        C.atomic(ROOT/'CHECK_RECEIPT.json',record);C.append(C.ROOT/'CHECK_COSTS.jsonl',dict(kind='SYNTHETIC_'+KIND,**record))
        print('COLD_SECOND_RECEIVER_SYNTHETIC_PASS',checks)
    except BaseException as error:
        record=dict(status='FAILED',sources=source,error=repr(error),costs=plain(sum((Counter(m.counts) for m in meters),Counter())),seconds=time.perf_counter()-started,
            real_model_queries=0,environment_queries=0)
        C.append(ROOT/'FAILED_CHECKS.jsonl',record);C.append(C.ROOT/'CHECK_COSTS.jsonl',dict(kind='FAILED_SYNTHETIC_'+KIND,**record));raise


def freeze():
    checks=C.read(ROOT/'CHECK_RECEIPT.json')
    native=native_bindings()
    if checks['status']!='PASS' or checks['sources']!=hashes() or checks['native_bindings']!=native:raise ValueError('SOURCE_BOUND_SYNTHETIC_CHECK_REQUIRED')
    original=C.read(CONTROL/'CASE_FREEZE.json');source=hashes();bindings=[];cases=[];plans=C.read(C.ROOT/'SOURCE_RANDOM_PLAN.json')
    for case in original['cases']:
        result=C.read(C.RUN/case['system']/'results'/f"{case['source_task_id']}.json");raw=read_trajectory(C.RUN/case['system'],result)
        step=next(r for r in raw['steps'] if r['t']==case['t']);entry=raw['random_plan']['search'][case['t']]
        plan=plans[f"{case['system']}/{case['environment']}/{case['model']}"][result['task']['episode_index']]
        if (raw['random_plan']!=plan or entry['BASE']!=case['seed'] or step['request_coverage']['requests'] or not step['trigger']
                or result['task']['algorithm_id']!=R04 or step['candidates'][0]['iterations']!=20):raise ValueError('REAL_ORIGINAL_COLD_NATIVE_SEED_ENTRY')
        second=second_receiver(raw['agent_order'],step['selection']['scores'],step['selection']['native_receiver'])
        cases.append(dict(case=case,first=step['selection']['native_receiver'],second=second,native_seed_entry=entry))
        for path in (C.RUN/case['system']/'results'/f"{case['source_task_id']}.json",*(C.RUN/case['system']/result[k] for k in ('trajectory_json','trajectory_arrays'))):
            bindings.append(dict(path=str(path),sha256=sha(path)))
    if len(cases)!=2 or [r['case']['system'] for r in cases]!=['OBS','RIAL']:raise ValueError('EXACT_ORIGINAL_TWO_CASES')
    passive=C.read(CONTROL/'READBACK_CHECK.json')
    if (passive['status']!='PASS_SOURCE_BOUND_TWO_SAVED_COLD_W20_PHASES_LABEL_UPDATES_AND_STEP10'
            or passive['CASE_FREEZE_sha256']!=sha(CONTROL/'CASE_FREEZE.json')):raise ValueError('VERIFIED_ORIGINAL_PAID20_CONTROLS_REQUIRED')
    for record in passive['bindings']:
        if sha(record['path'])!=record['sha256']:raise ValueError('ORIGINAL_PASSIVE20_RAW_DRIFT')
    data=dict(parent=R04,cases=cases,sources=source,native_bindings=native,source_case_sha256=sha(CONTROL/'CASE_FREEZE.json'),bindings=bindings,
        passive_raw_bindings=passive['bindings'],passive_readback_sha256=sha(CONTROL/'READBACK_CHECK.json'),
        card_sha256=sha(ROOT/'HYPOTHESIS_CARD.json'),random_plan_sha256=sha(C.ROOT/'SOURCE_RANDOM_PLAN.json'),
        max_new_constructs=4,max_new_primary_PGD=40,new_environment_queries=0,candidate_registered=False)
    path=ROOT/'CASE_FREEZE.json'
    if path.exists():
        if C.read(path)!=data:raise ValueError('PRESERVE_FROZEN_DIAGNOSTIC_IDENTITY')
    else:C.atomic(path,data)
    return data


def readback(frozen,repair=False):
    started=time.perf_counter();rows=[]
    for index,item in enumerate(frozen['cases']):
        path=ROOT/'cases'/f'case_{index:02d}.json';case=item['case']
        if not path.exists():
            if not repair:raise ValueError('SAVED_CASE_REPORT_MISSING_USE_REPAIR_SAVED')
            attempts=[C.read(p) for p in (ROOT/'attempts'/f'case_{index:02d}').glob('attempt_*.json') if C.read(p).get('saved_raw')]
            if len(attempts)!=1:raise ValueError('ONE_PAID_RAW_REQUIRED_NO_CONSTRUCTOR_REPLAY')
            previous=attempts[0];rj,ra=previous['saved_raw'];row=dict(json=rj,npz=ra,attempt=previous['attempt'])
        else:row=C.read(path)
        saved=read_trajectory(ROOT,dict(trajectory_json=row['json'],trajectory_arrays=row['npz']))
        if saved.get('incomplete'):raise ValueError('PAID_PARTIAL_RAW_PRESERVED_RECOVER_ONLY_MISSING_CONSTRUCTOR')
        old=C.read(CONTROL/'cases'/f'case_{index:02d}.json');control=read_trajectory(CONTROL,dict(trajectory_json=old['json'],trajectory_arrays=old['npz']))
        result=C.read(C.RUN/case['system']/'results'/f"{case['source_task_id']}.json");original=read_trajectory(C.RUN/case['system'],result)
        if saved['case']!=case or saved['native_seed_entry']!=item['native_seed_entry']:raise ValueError('SAVED_FROZEN_CASE_SEED_DRIFT')
        validated=plain(validate(saved,control,original['layout'],original['agent_order']));validated.update(json=row['json'],npz=row['npz'],attempt=row['attempt'])
        if path.exists():
            existing=C.read(path)
            if existing.get('report_only_repair'):validated['report_only_repair']=True
            if validated!=existing:raise ValueError('SAVED_REPORT_METADATA_DRIFT')
        if not path.exists():validated['report_only_repair']=True;C.atomic(path,validated)
        rows.append(validated)
    summary=dict(status='PASS_TWO_STATES_FOUR_ORIGINAL_W10_MODEL_ONLY',rows=rows,sources=hashes(),new_constructs=4,new_PGD=40,
        new_environment_queries=0,G='NOT_MEASURED',selected_native_response_changed_cases=sum(r['selected_native_response_changed'] for r in rows),
        no_PARENT_W20_replay=True,case_inclusive_seconds=sum(r['seconds'] for r in rows),load_time_scope='Model loads and observers nested in case-inclusive time; do not add them again.')
    C.atomic(ROOT/'SUMMARY.json',summary);C.atomic(ROOT/'READBACK_CHECK.json',dict(status='PASS_SOURCE_BOUND_SAVED_PAIR_BUDGET_PREFIX_SELECTOR',sources=hashes(),
        raw=[dict(path=r[k],sha256=sha(ROOT/r[k])) for r in rows for k in ('json','npz')],new_model_queries=0,new_environment_queries=0,new_PGD=0))
    costs=[json.loads(line) for line in (ROOT/'COSTS.jsonl').read_text('utf-8').splitlines() if line.strip()]
    totals=Counter();inclusive={}
    for record in costs:
        totals.update(record.get('costs',{}))
        if record['kind']!='MODEL_LOAD':
            key=(json.dumps(record['case'],sort_keys=True),record['attempt'])
            inclusive[key]=max(inclusive.get(key,0.),record.get('seconds',0.))
    C.atomic(ROOT/'ACTUAL_COSTS.json',dict(costs=dict(totals),records=len(costs),case_attempt_inclusive_seconds=sum(inclusive.values()),
        model_load_records=sum(r['kind']=='MODEL_LOAD' for r in costs),scope='Load/observer times nested in case inclusive; failed fees preserved; overlapping postpaid report failure counted once per case attempt.'))
    C.atomic(ROOT/'SAVED_READBACK_COSTS.json',dict(seconds=time.perf_counter()-started,new_model_queries=0,new_environment_queries=0,new_PGD=0,
        arithmetic_only=True,old_paid_calls_not_recharged=True))
    print('COLD_SECOND_RECEIVER_SAVED_READBACK_PASS 0newqueries',summary['selected_native_response_changed_cases'])


def main():
    if '--check' in sys.argv:check();return
    C.inherited.initialize_cpu();frozen=freeze()
    if '--freeze-only' in sys.argv:print('COLD_SECOND_RECEIVER_EXACT_TWO_FROZEN 0queries');return
    if '--saved-readback' in sys.argv or '--repair-saved' in sys.argv:readback(frozen,'--repair-saved' in sys.argv);return
    if (ROOT/'SUMMARY.json').exists():print('COLD_SECOND_RECEIVER_COMPLETE_REUSED');return
    if (C.ROOT/'STOP.json').exists():raise ValueError('USER_STOP_PRESERVED')
    for index,item in enumerate(frozen['cases']):
        case=item['case'];destination=ROOT/'cases'/f'case_{index:02d}.json'
        if destination.exists():continue
        attempts=ROOT/'attempts'/f'case_{index:02d}';old_attempts=list(attempts.glob('attempt_*.json'))
        if any(C.read(p).get('saved_raw') or C.read(p).get('status')=='COMPLETE' for p in old_attempts):raise ValueError('PAID_RAW_EXISTS_REPAIR_REPORT_ONLY')
        attempt=len(old_attempts);attempt_path=attempts/f'attempt_{attempt:03d}.json';started=time.perf_counter();public=None;saved_raw=None;before=Counter();charged=False;global_charged=False;progress={}
        C.atomic(attempt_path,dict(status='RUNNING',case=case,attempt=attempt,attempt_not_in_seed=True,utc=C.utc()))
        try:
            for binding in frozen['bindings']:
                if sha(binding['path'])!=binding['sha256']:raise ValueError('FROZEN_ORIGINAL_SOURCE_DRIFT')
            result=C.read(C.RUN/case['system']/'results'/f"{case['source_task_id']}.json");raw=read_trajectory(C.RUN/case['system'],result)
            old=C.read(CONTROL/'cases'/f'case_{index:02d}.json');control=read_trajectory(CONTROL,dict(trajectory_json=old['json'],trajectory_arrays=old['npz']))
            obs=control['inputs'];step=control['source_step'];L=raw['layout'];q=np.asarray(step['q'],np.float32)
            if not equal(step,next(r for r in raw['steps'] if r['t']==case['t'])) or not equal(obs,dict(zip(raw['agent_order'],inputs(raw,step)))):raise ValueError('EXACT_SAVED_PUBLIC_STATE_CACHE')
            install(case['system']);loading=time.perf_counter();public=public_from_saved(case['system'],result,raw);public.active_algorithm=R04
            load_seconds=time.perf_counter()-loading;before=Counter(public.meter.counts)
            load=dict(case=case,attempt=attempt,seconds=load_seconds,costs=dict(public.meter.counts),nested_in_case_seconds=True)
            C.append(ROOT/'COSTS.jsonl',dict(kind='MODEL_LOAD',**load));C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind=KIND+'_MODEL_LOAD',**load))
            normal={a:[int(q[i].argmax()),np.asarray(obs[a][:L['message']],np.float32).copy()] for i,a in enumerate(public.agents)} if case['system']=='OBS' else {
                a:[int(q[i].argmax())%L['env_actions'],int(q[i].argmax())//L['env_actions']] for i,a in enumerate(public.agents)}
            rng=(np.random.get_state(),torch.get_rng_state().numpy().copy())
            data=pair(public,case['system'],obs,normal,q,step['selection']['scores'],item['native_seed_entry'],item['first'],case['t'],progress)
            evidence=dict(costs=dict(public.meter.counts-before),numpy_rng_before=rng[0],numpy_rng_after=np.random.get_state(),
                torch_rng_before=rng[1],torch_rng_after=torch.get_rng_state().numpy().copy(),case_inclusive_seconds=time.perf_counter()-started,
                model_load_seconds=load_seconds,parameters_unchanged=all(not p.requires_grad and p.grad is None for p in public.native.Q_1.parameters())
                and tuple(p._version for p in public.native.Q_1.parameters())==public.parameter_versions)
            saved=dict(case=case,inputs=obs,source_step=step,native_seed_entry=item['native_seed_entry'],normal=normal,pair=data,runtime_evidence=evidence,G='NOT_MEASURED')
            saved_raw=write_trajectory(ROOT,f'cold_second_receiver_case_{index}',attempt,saved)
            record=plain(validate(saved,control,raw['layout'],raw['agent_order']));record.update(attempt=attempt,json=saved_raw[0],npz=saved_raw[1])
            C.atomic(attempt_path,dict(record,status='COMPLETE',utc=C.utc()));C.append(ROOT/'COSTS.jsonl',dict(kind='FIXED_PAIR',**record));charged=True
            C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind=KIND+'_FIXED_PAIR',**record));global_charged=True;C.atomic(destination,record)
            print('COLD_SECOND_RECEIVER_FIXED',case['system'],data['first'],data['second'],'selected',data['chosen'],'F/B',evidence['costs'].get('victim_F_calls'),evidence['costs'].get('victim_B_calls'))
        except BaseException as error:
            if saved_raw is None and progress:
                saved_raw=write_trajectory(ROOT,f'cold_second_receiver_case_{index}',attempt,dict(case=case,pair=progress,incomplete=True,error=repr(error),G='NOT_MEASURED'))
            failure=dict(status='FAILED',case=case,attempt=attempt,error=repr(error),saved_raw=saved_raw,seconds=time.perf_counter()-started,
                costs={} if public is None else dict(public.meter.counts-before),charge_already_recorded=charged,global_charge_already_recorded=global_charged,utc=C.utc())
            C.atomic(attempt_path,failure);C.append(ROOT/'COSTS.jsonl',dict(failure,kind='FAILED_PAIR',costs={} if charged else failure['costs']))
            C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(failure,kind='FAILED_'+KIND,costs={} if global_charged else failure['costs']));raise
    readback(frozen)


if __name__=='__main__':main()
