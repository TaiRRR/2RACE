import sys
from pathlib import Path
if '--syntax-only' in sys.argv:
    import ast,hashlib,json
    root=Path(__file__).resolve().parent;sources={}
    for name in ('cold_live_logit_spread_margin.py','test_cold_live_logit_spread_margin.py','cold_live_logit_spread_margin_diagnostic.py'):
        data=(root/name).read_bytes();ast.parse(data.decode('utf-8'),filename=name);sources[name]=hashlib.sha256(data).hexdigest()
    (root/'diagnostics/COLD_LIVE_LOGIT_SPREAD_MARGIN/AST_RECEIPT.json').write_text(json.dumps(dict(
        status='PASS_AST_ONLY_CORE_TEST_FINITE_DIAGNOSTIC',sources=sources,real_model_queries=0,environment_queries=0,
        candidate_registered=False),indent=2),encoding='utf-8')
    print('COLD_LIVE_LOGIT_SPREAD_THREE_SOURCE_AST_PASS');raise SystemExit(0)

import copy,csv,hashlib,importlib,inspect,json,math,time
from collections import Counter
import numpy as np
import torch
import context as C
import cold_live_logit_spread_margin as S
from anchor_evidence import equal,inputs,normal_signature,signature
from scope_diagnostic import public_from_saved
from rial_eval.storage import read_trajectory,write_trajectory
from frozen_rial_v12.runtime import plain
from dispatch_guard import verify

ROOT=C.ROOT/'diagnostics/COLD_LIVE_LOGIT_SPREAD_MARGIN'
EVIDENCE=C.ROOT/'analysis'/S.PARENT
EVIDENCE_CANDIDATE=S.PARENT
KIND='COLD_LIVE_LOGIT_SPREAD_MARGIN'
PARENT_DIR=C.ROOT/'candidates'/S.PARENT
NEW_SOURCES=('cold_live_logit_spread_margin.py','test_cold_live_logit_spread_margin.py','cold_live_logit_spread_margin_diagnostic.py',
    'register_cold_live_logit_spread_margin.py','cold_live_logit_spread_margin_runner.py','cold_live_logit_spread_margin_reflection.py')
PARENT_PROOF=PARENT_DIR/'SOURCE_RECEIPT.json'
PARENT_SOURCES=C.read(PARENT_DIR/'FREEZE.json')['source_sha256']
SOURCES=tuple(dict.fromkeys((*PARENT_SOURCES,*NEW_SOURCES,'bootstrap.py')))
EXCLUSION_FILES=tuple(C.ROOT/'diagnostics'/name/'CASE_FREEZE.json' for name in (
    'COLD_MIDPATH_NATIVE_W','COLD_W_L2_SUPPORT','COLD_NEAREST_RECEIVER',
    'COLD_VERIFIED_MIDPATH_SUPPORT','COLD_NORMAL_MARGIN_DESCENT','COLD_SECOND_RECEIVER_BUDGET','COLD_OBJECTIVE_ALIGNED_SUPPORT','COLD_NEAREST_TARGET_MARGIN'))


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def source_hashes():return {name:sha(C.ROOT/name) for name in SOURCES}
def canonical(system,response):
    fields=('env_actions','payloads') if system=='OBS' else ('env_actions','discrete_msg_index','joint_index','payloads')
    return {key:response[key] for key in fields}


def parent_bindings():
    receipt=C.read(PARENT_PROOF);closeout=C.read(C.ROOT/'analysis'/S.PARENT/'COMPLETION_CLOSEOUT.json')
    if closeout['candidate']!=S.PARENT or closeout['valid_commits']!=594 or closeout['indexed_unique']!=594:
        raise ValueError('VERIFIED_COMPLETE594_DIRECT_R29_PARENT_REQUIRED')
    for name,digest in PARENT_SOURCES.items():
        if sha(C.ROOT/name)!=digest or sha(PARENT_DIR/'code'/name)!=digest:raise ValueError('FROZEN_R29_SOURCE_DRIFT:'+name)
    external={r['module']:dict(module=r['module'],path=r['path'],sha256=r['sha256'])
        for r in receipt['external_sources']+receipt['kernel']}
    for record in external.values():
        if sha(record['path'])!=record['sha256']:raise ValueError('PARENT_NATIVE_KERNEL_SOURCE_DRIFT:'+record['module'])
    return list(external.values())


def actual_margin_source():
    margin=S.parent.parent.targeted_margin
    return dict(module=margin.__module__,qualname=margin.__qualname__,
        path=str(Path(inspect.getsourcefile(margin)).resolve()),sha256=sha(inspect.getsourcefile(margin)))


def actual_live_objective_source():
    objective=S.live_spread_margin
    return dict(module=objective.__module__,qualname=objective.__qualname__,
        path=str(Path(inspect.getsourcefile(objective)).resolve()),sha256=sha(inspect.getsourcefile(objective)),
        function_source_sha256=hashlib.sha256(inspect.getsource(objective).encode('utf-8')).hexdigest())


def core_callback_identity():
    record=actual_live_objective_source()
    return dict(module=record['module'],qualname=record['qualname'],source_sha256=record['sha256'])

def typed_normal_q(item,step,ri=None):
    original=np.asarray(step['q']);transport=np.asarray(item['normal_q'],dtype=np.float32)
    if (original.dtype!=np.float32 or original.shape!=transport.shape or not np.isfinite(original).all()
            or not np.array_equal(original.view(np.uint32),transport.view(np.uint32))):
        raise ValueError('JSON_NORMAL_Q_TRANSPORT_MUST_EQUAL_ACTUAL_PARENT_FLOAT32_BYTES')
    return transport


def identity(case):
    if 'case' in case:case=case['case']
    if 'normalized_identity' in case:return tuple(case['normalized_identity'])
    if 'model' in case and 'q' in case and 'initial' in case:
        return (case['system'],case['environment'],case['model'],case['q'],case['initial'],case['t'])
    result=C.read(C.RUN/case['system']/'results'/f"{case['source_task_id']}.json");task=result['task']
    return (case['system'],case['environment'],task['model_id'],task['q'],task['initial_id'],case['t'])


def exclusions():
    keys=set();bindings=[]
    for path in EXCLUSION_FILES:
        value=C.read(path);bindings.append(dict(path=str(path),sha256=sha(path)))
        keys.update(tuple(v) for v in value.get('old_normalized_exclusions',[]))
        keys.update(identity(v) for v in value['cases'])
    return keys,bindings


def freeze_cases():
    sources=source_hashes();test=C.read(ROOT/'TEST_RECEIPT.json');native=parent_bindings()
    margin=actual_margin_source();objective=actual_live_objective_source()
    if (test['status']!='PASS' or test['source_sha256']!=sources['cold_live_logit_spread_margin.py']
            or test['test_sha256']!=sources['test_cold_live_logit_spread_margin.py']
            or test['actual_live_callback']!=core_callback_identity()
            or test['actual_margin_source']!=margin):
        raise ValueError('SOURCE_BOUND_ACTUAL_LIVE_OBJECTIVE_PRODUCTION_CHECK_REQUIRED')
    path=ROOT/'CASE_FREEZE.json'
    if path.exists():
        frozen=C.read(path)
        if frozen['source_sha256']!=sources or frozen['native_bindings']!=native or frozen['actual_live_objective_source']!=objective:
            raise ValueError('PRESERVE_EXISTING_LIVE_CHILD_CASE_BINDINGS')
        verify_bindings(frozen);return frozen
    started=time.perf_counter();plan_path=C.ROOT/'diagnostics/COLD_CENTER_NEAREST_MARGIN/CASE_FREEZE.json'
    plan=C.read(plan_path)
    if (plan['parent']!=S.PARENT or plan['evidence_candidate']!=S.PARENT or len(plan['cases'])!=2
            or {v['case']['system'] for v in plan['cases']}!={'OBS','RIAL'}
            or plan['max_new_constructs']!=2 or plan['max_new_primary_PGD']!=40):
        raise ValueError('ACTUAL_TWO_EXISTING_R30_CASE_PLANS_DIRECT_R29_SOURCE_STATES_REQUIRED')
    for item in plan['native_bindings']+plan['bindings']+plan['static_bindings']+plan['exclusion_bindings']:
        if sha(item['path'])!=item['sha256']:raise ValueError('INHERITED_SOURCE_PLAN_PROVENANCE_DRIFT:'+item['path'])
    preserved=ROOT/'INHERITED_PARENT_CASE_PLAN/CASE_FREEZE.json'
    if preserved.exists() and preserved.read_bytes()!=plan_path.read_bytes():raise ValueError('PRESERVE_OLD_PARENT_CASE_BYTES')
    if not preserved.exists():C.atomic_bytes(preserved,plan_path.read_bytes())
    cases=copy.deepcopy(plan['cases']);bindings=copy.deepcopy(plan['bindings'])
    for item in cases:
        case=item['case'];result=C.read(C.RUN/case['system']/'results'/f"{case['source_task_id']}.json")
        raw=read_trajectory(C.RUN/case['system'],result);step=next(v for v in raw['steps'] if v['t']==case['t'])
        q=typed_normal_q(item,step);c=step['candidates'][0]
        layout_mod=importlib.import_module(('frozen_v12' if case['system']=='OBS' else 'frozen_rial_v12')+'.native')
        cached=S.global_row(q,step['request_coverage']['all_target_rows'],layout_mod.Layout(**raw['layout']))
        if (result['task']['algorithm_id']!=S.PARENT or raw['task']!=result['task'] or raw['attempt']!=result['attempt']
                or not step['trigger'] or step['request_coverage']['requests'] or len(step['candidates'])!=1
                or c['receiver']!=case['chosen_receiver'] or c['slot']!=case['parent_slot'] or c['target']!=case['parent_target']
                or c['objective']!='TARGET_MARGIN' or c['loss']!='max' or c['iterations']!=20
                or c['seed']!=case['seed'] or item['native_seed_entry']!=raw['random_plan']['search'][case['t']]
                or item['native_seed_entry']['BASE']!=c['seed'] or not equal(cached,item['cached_row'])
                or step['selection']['native_receiver']!=case['receiver'] or not equal(q,np.asarray(item['normal_q'],np.float32))):
            raise ValueError('UNMODIFIED_EXISTING_PARENT_STATE_INPUT_TARGET_SLOT_BASE_PLAN')
    static=[ROOT/'HYPOTHESIS_CARD.json',ROOT/'TEST_RECEIPT.json',ROOT/'ROOT_DESIGN_ENTRY_EVIDENCE.json',
        PARENT_PROOF,PARENT_DIR/'FREEZE.json',PARENT_DIR/'MAIN_TASKS.jsonl',
        C.ROOT/'analysis'/S.PARENT/'COMPLETION_CLOSEOUT.json',plan_path]
    data=plain(dict(parent=S.PARENT,base=S.BASE,candidate_proposal=S.PROPOSAL,evidence_candidate=S.PARENT,
        parent_behavior_pairing='SAVED_CURRENT_R29_NO_REPLAY',case_plan_origin_candidate='R30_COLD_CENTER_NEAREST_MARGIN',
        inherited_case_plan=dict(path=str(plan_path),sha256=sha(plan_path),preserved_path=str(preserved),cases_copied_exact=True),
        cases=cases,source_sha256=sources,native_bindings=native,actual_margin_source=margin,actual_live_objective_source=objective,
        bindings=bindings,static_bindings=[dict(path=str(v),sha256=sha(v)) for v in static],
        inherited_parent_plan_bindings=copy.deepcopy(plan['static_bindings']+plan['exclusion_bindings']),
        max_new_constructs=2,max_new_primary_PGD=40,new_environment_queries=0,no_parent_recollection=True,no_effect_gate=True,
        candidate_registered=False))
    C.atomic(path,data);C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind=KIND+'_CASE_FREEZE',seconds=time.perf_counter()-started,
        costs={},new_model_queries=0,new_environment_queries=0,new_PGD=0,source=str(path),utc=C.utc()))
    return data

def verify_bindings(frozen):
    if frozen['source_sha256']!=source_hashes():raise ValueError('FROZEN_CHILD_DIAGNOSTIC_SOURCE_DRIFT')
    if frozen['actual_margin_source']!=actual_margin_source() or frozen['actual_live_objective_source']!=actual_live_objective_source():
        raise ValueError('ACTUAL_ORIGINAL_AND_NEW_LIVE_OBJECTIVE_SOURCE_DRIFT')
    for record in frozen['native_bindings']+frozen['bindings']+frozen['static_bindings']+frozen['inherited_parent_plan_bindings']:
        if sha(record['path'])!=record['sha256']:raise ValueError('SOURCE_OR_INHERITED_PLAN_BINDING_DRIFT:'+record['path'])

def saved_record(item,attempt,saved,rj,ra,parent_raw):
    from cold_live_logit_spread_margin_reflection import validate_cold
    case=item['case'];c=saved['constructor'];step=saved['source_step'];note=c['cold_live_logit_spread_margin']
    old=step['candidates'][0];original_ri=parent_raw['agent_order'].index(case['receiver'])
    chosen_ri=case['chosen_receiver_index'];q=typed_normal_q(item,step);runtime=saved['runtime_evidence'];cost=runtime['costs']
    if (saved['case']!=case or not equal(step,next(v for v in parent_raw['steps'] if v['t']==case['t']))
            or c['receiver']!=old['receiver'] or c['receiver']!=case['chosen_receiver'] or c['slot']!=old['slot'] or c['target']!=old['target']
            or c['seed']!=old['seed'] or not equal(c['initial'],old['initial']) or c['objective']!='LIVE_LOGIT_SPREAD_MARGIN'
            or not equal(c['label_q'],q[chosen_ri]) or saved['native_seed_entry']!=item['native_seed_entry']
            or not equal(c['cold_global_nearest_margin']['global_row'],item['cached_row'])
            or not equal(runtime['numpy_rng_before'],runtime['numpy_rng_after'])
            or not equal(runtime['torch_rng_before'],runtime['torch_rng_after']) or not runtime['parameters_unchanged']):
        raise ValueError('ONLY_ACTUAL_NEW_COLD_OBJECTIVE_PARENT_STATE_TARGET_SLOT_BASE_IDENTITY')
    expected_inputs=dict(zip(parent_raw['agent_order'],inputs(parent_raw,step)))
    if not equal(saved['inputs'],expected_inputs):raise ValueError('CURRENT_SAVED_PARENT_CHOSEN_INPUTS_AND_CACHE')
    counted=validate_cold(c,saved['inputs'][case['chosen_receiver']],case['system'],case['t'],parent_raw['layout'],
        q,step['request_coverage']['all_target_rows'],original_ri)
    if (cost.get('victim_F_calls')!=20+int(c['point'] is not None) or cost.get('victim_B_calls')!=20
            or cost.get('victim_F_samples')!=cost.get('victim_F_calls') or cost.get('victim_B_samples')!=20
            or cost.get('pgd_iterations')!=20 or cost.get('pgd_constructs')!=1 or cost.get('pgd_construct_starts')!=1):
        raise ValueError('ACTUAL_NEW_LOSS_PRIMARY20_UNCHANGED_CALL_BUDGET')
    for key,value in counted.items():
        if not key.startswith(('cold_nearest_target_','cold_global_nearest_margin_','cold_live_logit_spread_margin_')):continue
        if key.endswith('_seconds'):
            if key not in cost or not math.isclose(cost[key],value,rel_tol=1e-12,abs_tol=1e-10):raise ValueError('ACTUAL_TIMER_DRIFT:'+key)
        elif cost.get(key,0)!=value:raise ValueError('ACTUAL_COUNTER_DRIFT:'+key)
    x=inputs(parent_raw,step);normal=normal_signature(case['system'],parent_raw,step,x)
    old_response=signature(case['system'],parent_raw,step,old,normal)
    return plain(dict(status='PASS_NEW_LIVE_LOGIT_SPREAD_MARGIN20_MODEL_ONLY',case=case,attempt=attempt,parent=S.PARENT,base=S.BASE,
        seed=case['seed'],parent_slot=old['slot'],parent_target=old['target'],original_receiver=case['receiver'],chosen_receiver=c['receiver'],
        parent_behavior_pairing='SAVED_CURRENT_R29_NO_REPLAY',difference_vs='CURRENT_R29_SAVED_CONSTRUCTOR',
        existing_case_plan_reused=True,cached_slot=c['slot'],target=c['target'],applied=note['applied'],
        actual_first_paid_kernel_update_exact=True,actual_original_BASE_sampler_exact=True,cached_row_exact=True,fixed_target_exact=True,
        actual_live_objective_dispatch_exact=True,chosen_receiver_constructor_input_exact=True,
        production_selector_delivery='NOT_MEASURED_MODEL_ONLY_DIRECT_CONSTRUCTOR',
        native_response_changed_vs_parent=not equal(canonical(case['system'],c['signature']['response']),canonical(case['system'],old_response)),
        native_response_equals_normal=equal(canonical(case['system'],c['signature']['response']),canonical(case['system'],normal)),
        native_endpoint_legal=c['point'] is not None,final_native_legality=c['legal'],final_native_norm=c['norm'],
        costs=cost,seconds=runtime['case_inclusive_seconds'],model_load_seconds_nested=runtime['model_load_seconds'],
        receipt=note,parent_component=c['cold_nearest_target_margin'],parent_global_component=c['cold_global_nearest_margin'],
        json=rj,npz=ra,new_constructs=1,new_PGD=20,new_environment_queries=0,
        actual_environment_delivery='NOT_MEASURED',G='NOT_MEASURED',unselected_G='NOT_MEASURED',parent_recollected=False))

def readback(frozen,repair=False):
    started=time.perf_counter();verify_bindings(frozen);rows=[]
    for index,item in enumerate(frozen['cases']):
        destination=ROOT/'cases'/f'case_{index:02d}.json';attempts=ROOT/'attempts'/f'case_{index:02d}'
        if destination.exists():record=C.read(destination);rj,ra=record['json'],record['npz'];attempt=record['attempt']
        else:
            if not repair:raise ValueError('SAVED_REPORT_MISSING_USE_REPAIR_SAVED')
            paid=[C.read(p) for p in attempts.glob('attempt_*.json') if C.read(p).get('saved_raw')]
            if len(paid)!=1:raise ValueError('ONE_SAVED_PAID_ATTEMPT_REQUIRED_NO_MODEL_REPLAY')
            previous=paid[0];rj,ra=previous['saved_raw'];attempt=previous['attempt'];record=None
        saved=read_trajectory(ROOT,dict(trajectory_json=rj,trajectory_arrays=ra))
        if saved.get('incomplete'):raise ValueError('INCOMPLETE_PAID_CONSTRUCTOR_PRESERVED_NO_AUTOMATIC_REPLAY')
        case=item['case'];result=C.read(C.RUN/case['system']/'results'/f"{case['source_task_id']}.json");raw=read_trajectory(C.RUN/case['system'],result)
        validated=saved_record(item,attempt,saved,rj,ra,raw)
        if record is not None:
            if record.get('report_only_repair'):validated['report_only_repair']=True
            if validated!=record:raise ValueError('SAVED_REPORT_NOT_EXACT')
        else:validated['report_only_repair']=True;C.atomic(destination,validated)
        rows.append(validated)
    fees=[json.loads(line) for line in (ROOT/'COSTS.jsonl').read_text('utf-8').splitlines() if line.strip()];totals=Counter();inclusive={}
    for fee in fees:
        totals.update(fee.get('costs',{}))
        if fee['kind']!='MODEL_LOAD':
            key=(tuple(identity(fee['case'])),fee['attempt']);inclusive[key]=max(inclusive.get(key,0.),fee.get('seconds',0.))
    costs=dict(costs=dict(totals),records=len(fees),case_attempt_inclusive_seconds=sum(inclusive.values()),
        model_load_records=sum(v['kind']=='MODEL_LOAD' for v in fees),scope='Each actualload/call countedonce;loads/objectiveobservernestedcaseinclusive;failedcosts retained;overlap postpaidfailuretime perattempt max')
    C.atomic(ROOT/'ACTUAL_COSTS.json',costs)
    summary=dict(status='PASS_TWO_NEW_LIVE_LOGIT_SPREAD_MARGIN20_MODEL_ONLY',parent=S.PARENT,base=S.BASE,rows=rows,source_sha256=source_hashes(),
        CASE_FREEZE_sha256=sha(ROOT/'CASE_FREEZE.json'),evidence_candidate=EVIDENCE_CANDIDATE,parent_behavior_pairing='SAVED_CURRENT_R29_NO_REPLAY',
        new_constructs=2,new_PGD=40,new_environment_queries=0,G='NOT_MEASURED',
        no_parent_recollection=True,no_effect_gate=True,actual_costs=costs)
    C.atomic(ROOT/'SUMMARY.json',summary)
    C.atomic(ROOT/'READBACK_CHECK.json',dict(status='PASS_SOURCE_BOUND_NEW_LIVE_LOGIT_SPREAD_MARGIN_SAVED_KERNEL_BUDGET',source_sha256=source_hashes(),
        CASE_FREEZE_sha256=sha(ROOT/'CASE_FREEZE.json'),parent_source_receipt_sha256=sha(PARENT_PROOF),actual_margin_source=actual_margin_source(),actual_live_objective_source=actual_live_objective_source(),
        raw=[dict(path=v[k],sha256=sha(ROOT/v[k])) for v in rows for k in ('json','npz')],new_model_queries=0,new_environment_queries=0,new_PGD=0))
    fee=dict(kind=KIND+'_SAVED_READBACK',seconds=time.perf_counter()-started,costs={},new_model_queries=0,new_environment_queries=0,new_PGD=0,
        old_paid_calls_not_recharged=True,utc=C.utc());C.atomic(ROOT/'SAVED_READBACK_COSTS.json',fee);C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',fee)
    print('COLD_LIVE_LOGIT_SPREAD_SAVED_READBACK_PASS two new cases;0newqueries',flush=True)


def invoke_constructor(attack,public,obs,normal,item,step,q):
    case=item['case']
    return S.cold_constructor(attack,case['system'],public,obs,case['receiver'],normal,None,case['seed'],20,'weighted',
        actual_t=case['t'],cached_rows=step['request_coverage']['all_target_rows'],normal_q=q)


def source_check():
    started=time.perf_counter();sources=source_hashes();test=C.read(ROOT/'TEST_RECEIPT.json')
    if (test['status']!='PASS' or len(test['checks'])!=21 or test['source_sha256']!=sources['cold_live_logit_spread_margin.py']
            or test['test_sha256']!=sources['test_cold_live_logit_spread_margin.py']
            or test['actual_live_callback']!=core_callback_identity() or test['actual_margin_source']!=actual_margin_source()):
        raise ValueError('EXACT_SOURCE_BOUND_CORE21_REAL_DISPATCH_REQUIRED')
    native=parent_bindings();plan_path=C.ROOT/'diagnostics/COLD_CENTER_NEAREST_MARGIN/CASE_FREEZE.json';plan=C.read(plan_path)
    if plan['parent']!=S.PARENT or len(plan['cases'])!=2:raise ValueError('ACTUAL_TWO_EXISTING_PARENT_SOURCE_CASES')
    for system in ('OBS','RIAL'):
        module=importlib.import_module(('frozen_v12' if system=='OBS' else 'frozen_rial_v12')+'.margin_objective')
        if module.targeted_margin is not S.targeted_margin:raise ValueError('ORIGINAL_MARGIN_ALIAS_RESTORED_AT_REST')
    q=np.array([[.1234567,-.7],[.1,-.2]],np.float32)
    typed_normal_q(dict(normal_q=q.tolist()),dict(q=q))
    captured=[];original=S.cold_constructor;fake_rows=[dict(receiver_index=0)]
    def fake(*args,**kwargs):captured.append((args,kwargs));return dict(mock_only=True)
    S.cold_constructor=fake
    try:
        item=dict(case=dict(system='OBS',receiver='receiver',seed=123,t=4))
        result=invoke_constructor(None,None,{},None,item,dict(request_coverage=dict(all_target_rows=fake_rows)),q)
        args,kwargs=captured[0]
        if (result!={'mock_only':True} or len(captured)!=1 or args[1]!='OBS' or args[4]!='receiver'
                or args[6:10]!=(None,123,20,'weighted') or kwargs['actual_t']!=4
                or kwargs['cached_rows'] is not fake_rows or kwargs['normal_q'] is not q):
            raise ValueError('ACTUAL_FINITE_DIAGNOSTIC_ENTRY_ARGUMENTS')
    finally:S.cold_constructor=original
    record=dict(status='PASS_SOURCE_BOUND_FINITE_LIVE_LOGIT_SPREAD_DIAGNOSTIC_METADATA',source_sha256=sources,
        actual_margin_source=actual_margin_source(),actual_live_objective_source=actual_live_objective_source(),
        native_bindings=native,inherited_case_plan=dict(path=str(plan_path),sha256=sha(plan_path),cases=2),
        parent=S.PARENT,real_model_queries=0,environment_queries=0,new_PGD=0,checkpoint_loads=0,
        production_test_reused=21,constructor_entry_mock_only=True,complete_rows_argument_exact=True,actual_t_argument_exact=True,
        normal_q_transport_float32_bitwise_exact=True,CASE_FREEZE_created=False,STATE_written=False,worker_lock_taken=False,
        seconds=time.perf_counter()-started)
    C.atomic(ROOT/'SOURCE_CHECK.json',record)
    C.atomic(ROOT/'SOURCE_CHECK_COSTS.json',dict(record,kind=KIND+'_SOURCE_CHECK',costs={},utc=C.utc(),official_ledger_written=False))
    print('COLD_LIVE_LOGIT_SPREAD_SOURCE_METADATA_PASS 0queries',flush=True)


def science(frozen):
    verify_bindings(frozen)
    if (ROOT/'SUMMARY.json').exists():print('COLD_LIVE_LOGIT_SPREAD_COMPLETE_REUSED');return
    if (C.ROOT/'STOP.json').exists():raise ValueError('USER_STOP_PRESERVED')
    for index,item in enumerate(frozen['cases']):
        case=item['case'];destination=ROOT/'cases'/f'case_{index:02d}.json'
        if destination.exists():continue
        attempts=ROOT/'attempts'/f'case_{index:02d}';previous=list(attempts.glob('attempt_*.json'))
        if any(C.read(p).get('saved_raw') or C.read(p).get('status') in ('COMPLETE','RUNNING') for p in previous):
            raise ValueError('PAID_OR_ACTIVE_ATTEMPT_EXISTS_SAVED_REPAIR_ONLY')
        attempt=len(previous);attempt_path=attempts/f'attempt_{attempt:03d}.json';started=time.perf_counter()
        public=None;before=Counter();saved_raw=None;local_charged=False;global_charged=False;progress={}
        C.atomic(attempt_path,dict(status='RUNNING',case=case,attempt=attempt,attempt_not_in_seed=True,utc=C.utc()))
        try:
            verify_bindings(frozen);result=C.read(C.RUN/case['system']/'results'/f"{case['source_task_id']}.json");raw=read_trajectory(C.RUN/case['system'],result)
            step=next(v for v in raw['steps'] if v['t']==case['t']);obs=dict(zip(raw['agent_order'],inputs(raw,step)))
            ri=raw['agent_order'].index(case['receiver']);transport=typed_normal_q(item,step)
            layout_mod=importlib.import_module(('frozen_v12' if case['system']=='OBS' else 'frozen_rial_v12')+'.native')
            if not equal(S.global_row(transport,step['request_coverage']['all_target_rows'],layout_mod.Layout(**raw['layout'])),item['cached_row']):
                raise ValueError('FROZEN_CURRENT_PARENT_CACHED_ROW_BEFORE_MODEL_LOAD')
            if raw['random_plan']['search'][case['t']]!=item['native_seed_entry'] or item['native_seed_entry']['BASE']!=case['seed']:
                raise ValueError('ORIGINAL_REAL_BASE_SEED_ENTRY_BEFORE_MODEL_LOAD')
            progress.update(case=case,inputs=obs,source_step=step,native_seed_entry=item['native_seed_entry'])
            ms=S.install(case['system']);verify(ms,'cold_live_logit_spread_margin','install.<locals>.execute',C.ROOT/'cold_live_logit_spread_margin.py')
            loading=time.perf_counter();public=public_from_saved(case['system'],result,raw);public.active_algorithm=S.PROPOSAL
            load_seconds=time.perf_counter()-loading;before=Counter(public.meter.counts)
            load=dict(case=case,attempt=attempt,seconds=load_seconds,costs=dict(public.meter.counts),nested_in_case_seconds=True)
            C.append(ROOT/'COSTS.jsonl',dict(kind='MODEL_LOAD',**load));C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind=KIND+'_MODEL_LOAD',**load))
            q=np.asarray(step['q']);L=raw['layout'];normal={a:[int(q[i].argmax()),obs[a][:L['message']].copy()] for i,a in enumerate(public.agents)} if case['system']=='OBS' else {
                a:[int(q[i].argmax())%L['env_actions'],int(q[i].argmax())//L['env_actions']] for i,a in enumerate(public.agents)}
            rng=(np.random.get_state(),torch.get_rng_state().numpy().copy())
            attack=importlib.import_module(('frozen_v12' if case['system']=='OBS' else 'frozen_rial_v12')+'.attack')
            c=invoke_constructor(attack,public,obs,normal,item,step,transport);progress['constructor']=c
            evidence=dict(costs=dict(public.meter.counts-before),numpy_rng_before=rng[0],numpy_rng_after=np.random.get_state(),
                torch_rng_before=rng[1],torch_rng_after=torch.get_rng_state().numpy().copy(),case_inclusive_seconds=time.perf_counter()-started,
                model_load_seconds=load_seconds,parameters_unchanged=all(not v.requires_grad and v.grad is None for v in public.native.Q_1.parameters())
                and tuple(v._version for v in public.native.Q_1.parameters())==public.parameter_versions)
            progress.update(normal=normal,runtime_evidence=evidence)
            saved=dict(case=case,inputs=obs,source_step=step,native_seed_entry=item['native_seed_entry'],normal=normal,constructor=c,runtime_evidence=evidence,G='NOT_MEASURED')
            saved_raw=write_trajectory(ROOT,f'cold_live_logit_spread_margin_case_{index}',attempt,saved)
            record=saved_record(item,attempt,saved,*saved_raw,raw)
            C.atomic(attempt_path,dict(record,status='COMPLETE',saved_raw=saved_raw,utc=C.utc()));C.append(ROOT/'COSTS.jsonl',dict(kind='FIXED_CASE',**record));local_charged=True
            C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind=KIND+'_FIXED_CASE',**record));global_charged=True;C.atomic(destination,record)
            print('COLD_LIVE_LOGIT_SPREAD_FIXED',case['system'],'receiver',case['receiver'],'to',c['receiver'],'F/B',evidence['costs'].get('victim_F_calls'),evidence['costs'].get('victim_B_calls'),flush=True)
        except BaseException as error:
            if saved_raw is None and progress:saved_raw=write_trajectory(ROOT,f'cold_live_logit_spread_margin_case_{index}',attempt,dict(progress,
                incomplete=not ('constructor' in progress and 'runtime_evidence' in progress),error=repr(error),G='NOT_MEASURED'))
            failed=dict(status='FAILED',case=case,attempt=attempt,error=repr(error),saved_raw=saved_raw,seconds=time.perf_counter()-started,
                costs={} if public is None else dict(public.meter.counts-before),local_charge_already_recorded=local_charged,global_charge_already_recorded=global_charged,utc=C.utc())
            C.atomic(attempt_path,failed);C.append(ROOT/'COSTS.jsonl',dict(failed,kind='FAILED_CASE',costs={} if local_charged else failed['costs']))
            C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(failed,kind='FAILED_'+KIND,costs={} if global_charged else failed['costs']));raise
    readback(frozen)


def main():
    args=sys.argv[1:]
    if len(args)>1 or any(v not in ('--check','--source-check','--freeze-only','--saved-readback','--repair-saved') for v in args):
        raise ValueError('ONE_EXPLICIT_FINITE_DIAGNOSTIC_MODE_REQUIRED')
    if args and args[0] in ('--check','--source-check'):source_check();return
    C.inherited.initialize_cpu();frozen=freeze_cases()
    if '--freeze-only' in args:print('COLD_LIVE_LOGIT_SPREAD_TWO_EXISTING_PLAN_CHILD_CASES_FROZEN 0queries');return
    if '--saved-readback' in args or '--repair-saved' in args:readback(frozen,'--repair-saved' in args);return
    with C.lock(C.ROOT/'WORKER.lock'):science(frozen)


if __name__=='__main__':main()
