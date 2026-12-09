import sys
from pathlib import Path
if '--syntax-only' in sys.argv:
    import ast,hashlib,json
    root=Path(__file__).resolve().parent;sources={}
    for name in ('cold_nearest_target_margin.py','test_cold_nearest_target_margin.py','cold_nearest_target_margin_diagnostic.py'):
        data=(root/name).read_bytes();ast.parse(data.decode('utf-8'),filename=name);sources[name]=hashlib.sha256(data).hexdigest()
    (root/'diagnostics/COLD_NEAREST_TARGET_MARGIN/AST_RECEIPT.json').write_text(json.dumps(dict(
        status='PASS_AST_ONLY_CORE_TEST_FINITE_DIAGNOSTIC',sources=sources,real_model_queries=0,environment_queries=0,
        candidate_registered=False),indent=2),encoding='utf-8')
    print('COLD_NEAREST_TARGET_THREE_SOURCE_AST_PASS');raise SystemExit(0)

import csv,hashlib,importlib,inspect,json,time
from collections import Counter
import numpy as np
import torch
import context as C
import cold_nearest_target_margin as S
from anchor_evidence import equal,inputs,normal_signature,signature
from scope_diagnostic import public_from_saved
from rial_eval.storage import read_trajectory,write_trajectory
from frozen_rial_v12.runtime import plain
from dispatch_guard import verify

ROOT=C.ROOT/'diagnostics/COLD_NEAREST_TARGET_MARGIN'
EVIDENCE=C.ROOT/'analysis/R27_NEAREST_NORMAL_BOUNDARY'
EVIDENCE_CANDIDATE='R27_COLD_OBJECTIVE_ALIGNED_SUPPORT'
KIND='COLD_NEAREST_TARGET_MARGIN'
PARENT_DIR=C.ROOT/'candidates'/S.PARENT
NEW_SOURCES=('cold_nearest_target_margin.py','test_cold_nearest_target_margin.py','cold_nearest_target_margin_diagnostic.py',
    'register_cold_nearest_target_margin.py','cold_nearest_target_margin_runner.py','cold_nearest_target_margin_reflection.py')
PARENT_PROOF=C.ROOT/'candidates/R24_COLD_VERIFIED_MIDPATH_SUPPORT/SOURCE_RECEIPT.json'
PARENT_SOURCES=C.read(PARENT_PROOF)['parent_receipt']['original_archived_sources']
SOURCES=tuple(dict.fromkeys((*PARENT_SOURCES,*NEW_SOURCES,'anchor_evidence.py','scope_diagnostic.py',
    'cold_scope.py','bootstrap.py','dispatch_guard.py','test_restart.py','mechanism.py','cold_second_receiver_diagnostic.py')))
EXCLUSION_FILES=tuple(C.ROOT/'diagnostics'/name/'CASE_FREEZE.json' for name in (
    'COLD_MIDPATH_NATIVE_W','COLD_W_L2_SUPPORT','COLD_NEAREST_RECEIVER',
    'COLD_VERIFIED_MIDPATH_SUPPORT','COLD_NORMAL_MARGIN_DESCENT','COLD_SECOND_RECEIVER_BUDGET','COLD_OBJECTIVE_ALIGNED_SUPPORT'))


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def source_hashes():return {name:sha(C.ROOT/name) for name in SOURCES}
def canonical(system,response):
    fields=('env_actions','payloads') if system=='OBS' else ('env_actions','discrete_msg_index','joint_index','payloads')
    return {key:response[key] for key in fields}


def parent_bindings():
    receipt=C.read(PARENT_PROOF);proof=receipt['parent_receipt']
    if proof['candidate']!=S.PARENT or proof['valid_commits']!=594:raise ValueError('VERIFIED_ORIGINAL_R04_PARENT_REQUIRED')
    for name,digest in PARENT_SOURCES.items():
        if sha(C.ROOT/name)!=digest or sha(PARENT_DIR/'code'/name)!=digest:raise ValueError('ORIGINAL_R04_SOURCE_DRIFT:'+name)
    if (sha(PARENT_DIR/'FREEZE.json')!=proof['original_freeze_sha256']
            or sha(PARENT_DIR/'MAIN_TASKS.jsonl')!=proof['manifest_sha256']
            or sha(proof['summary_path'])!=proof['summary_sha256']):raise ValueError('ORIGINAL_R04_PARENT_EVIDENCE_DRIFT')
    external={r['module']:dict(module=r['module'],path=r['path'],sha256=r['sha256'])
        for r in receipt['external_sources']+receipt['kernel']}
    for record in external.values():
        if sha(record['path'])!=record['sha256']:raise ValueError('PARENT_NATIVE_KERNEL_SOURCE_DRIFT:'+record['module'])
    return list(external.values())


def actual_margin_source():
    return dict(module=S.targeted_margin.__module__,qualname=S.targeted_margin.__qualname__,
        path=str(Path(inspect.getsourcefile(S.targeted_margin)).resolve()),
        sha256=sha(inspect.getsourcefile(S.targeted_margin)))


def typed_normal_q(item,step,ri):
    original=np.asarray(step['q'][ri]);transport=np.asarray(item['normal_q'],dtype=np.float32)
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
    sources=source_hashes();test=C.read(ROOT/'TEST_RECEIPT.json');native=parent_bindings();margin=actual_margin_source()
    if (test['status']!='PASS' or test['source_sha256']!=sources['cold_nearest_target_margin.py']
            or test['test_sha256']!=sources['test_cold_nearest_target_margin.py']
            or test['actual_margin_source']!=margin):raise ValueError('STABLE_SOURCE_BOUND_PRODUCTION_TEST_AND_MARGIN_REQUIRED')
    path=ROOT/'CASE_FREEZE.json'
    if path.exists():
        frozen=C.read(path)
        if frozen['source_sha256']!=sources or frozen['native_bindings']!=native or frozen['actual_margin_source']!=margin:raise ValueError('PRESERVE_EXISTING_CASE_SOURCE_BINDINGS')
        verify_bindings(frozen);return frozen
    started=time.perf_counter();old_keys,exclusion_bindings=exclusions()
    csv_path=EVIDENCE/'ROWS.csv';audit_path=EVIDENCE/'READBACK.json';audit=C.read(audit_path)
    if audit['status']!='PASS_CURRENT_R27_ALL2864_NEAREST_NORMAL_BOUNDARY_ROWS' or audit['rows']!=2864:
        raise ValueError('CURRENT_R27_EVIDENCE_INDEX_REQUIRED')
    original_index=Path(audit['index_path'])
    if sha(original_index)!=audit['index_sha256']:raise ValueError('CURRENT_R27_ORIGINAL_EVENT_INDEX_DRIFT')
    with csv_path.open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
    with original_index.open(encoding='utf-8-sig',newline='') as stream:ordered=list(csv.DictReader(stream))
    if len(rows)!=2864 or [(r['task_id'],r['t']) for r in rows]!=[(r['task_id'],r['t']) for r in ordered]:
        raise ValueError('CURRENT_R27_SOURCE_ORDER_2864_EVIDENCE_ONLY')


    cases=[];bindings=[];plans=C.read(C.ROOT/'SOURCE_RANDOM_PLAN.json')
    for system in ('OBS','RIAL'):
        for index,row in enumerate(rows):
            if row['system']!=system or not (row['target_different']=='True' or row['slot_different']=='True'):continue
            source_id=row['task_id']
            result=C.read(C.RUN/system/'results'/f'{source_id}.json');task=result['task']
            key=(system,row['environment'],task['model_id'],task['q'],task['initial_id'],int(row['t']))
            if key in old_keys:continue
            case=dict(system=system,environment=row['environment'],model=task['model_id'],q=task['q'],initial=task['initial_id'],
                source_task_id=source_id,t=int(row['t']),receiver=row['receiver'],normalized_identity=list(key),source_order_index=index)
            raw=read_trajectory(C.RUN/system,result)
            step=next(v for v in raw['steps'] if v['t']==case['t']);old=step['candidates'][0];ri=raw['agent_order'].index(case['receiver'])
            native_mod=importlib.import_module(('frozen_v12' if system=='OBS' else 'frozen_rial_v12')+'.native');L=native_mod.Layout(**raw['layout'])
            cached=S.nearest_row(np.asarray(step['q'][ri]),ri,step['request_coverage']['all_target_rows'],L)
            entry=raw['random_plan']['search'][case['t']];plan=plans[f"{system}/{case['environment']}/{case['model']}"][result['task']['episode_index']]
            if (result['task']['algorithm_id']!=EVIDENCE_CANDIDATE or raw['random_plan']!=plan or not step['trigger']
                    or step['request_coverage']['requests'] or step['selection']['native_receiver']!=case['receiver']
                    or old['receiver']!=case['receiver'] or old['iterations']!=20 or old['seed']!=entry['BASE']
                    or old['loss']!='weighted' or old['target'] is not None or old.get('objective')!='COLD_FIXED_NORMAL_DEPARTURE_MARGIN'
                    or int(row['current_slot'])!=old['slot'] or cached is None
                    or cached['target']!=int(row['nearest_target']) or cached['slot']!=int(row['nearest_slot'])
                    or cached['distance']!=float(row['nearest_distance'])
                    or task['model_id']!=row['model'] or task['q']!=float(row['q_key']) or task['initial_id']!=row['initial']):
                raise ValueError('CURRENT_PARENT_COLD_STRUCTURAL_CASE_SEED_OR_CACHE_IDENTITY')
            values=torch.from_numpy(np.asarray(step['q'][ri]));normal_label=int(values.argmax());other=values.clone();other[normal_label]=-torch.inf
            competitor=int(other.argmax())
            if (normal_label!=int(row['normal_label']) or competitor!=int(row['current_highest_Q_target'])
                    or (cached['target']!=competitor)!=(row['target_different']=='True')
                    or (cached['slot']!=old['slot'])!=(row['slot_different']=='True')):raise ValueError('STRUCTURAL_EVIDENCE_TARGET_AND_SLOT_IDENTITY')
            case.update(seed=entry['BASE'],source_evidence_slot=old['slot'],source_evidence_target=competitor,
                source_behavior_candidate=EVIDENCE_CANDIDATE,proposed_slot=cached['slot'],proposed_target=cached['target'])
            cases.append(dict(case=case,native_seed_entry=entry,cached_row=cached,normal_q=step['q'][ri],layout=raw['layout'],agent_order=raw['agent_order']))
            for source in (C.RUN/system/'results'/f"{case['source_task_id']}.json",*(C.RUN/system/result[k] for k in ('trajectory_json','trajectory_arrays'))):
                bindings.append(dict(path=str(source),sha256=sha(source)))
            model=C.inherited.modules(system)['models'].PACKAGE/result['source']['path']
            bindings.append(dict(path=str(model),sha256=sha(model),scope='Victim source bytes only;no checkpoint load at freeze'))
            break
        else:raise ValueError('NEW_SOURCE_ORDER_STRUCTURAL_CASE_REQUIRED:'+system)
    static_paths=[ROOT/'HYPOTHESIS_CARD.json',ROOT/'TEST_RECEIPT.json',csv_path,audit_path,original_index,C.ROOT/'SOURCE_RANDOM_PLAN.json',PARENT_PROOF,
        PARENT_DIR/'FREEZE.json',PARENT_DIR/'MAIN_TASKS.jsonl',Path(C.read(PARENT_PROOF)['parent_receipt']['summary_path']),
        C.ROOT/'candidates'/EVIDENCE_CANDIDATE/'FREEZE.json',C.ROOT/'candidates'/EVIDENCE_CANDIDATE/'SOURCE_RECEIPT.json',
        C.ROOT/'analysis'/EVIDENCE_CANDIDATE/'COMPLETION_CLOSEOUT.json']
    data=plain(dict(parent=S.PARENT,base=S.PARENT,evidence_candidate=EVIDENCE_CANDIDATE,parent_behavior_pairing='NOT_MEASURED',
        cases=cases,source_sha256=sources,native_bindings=native,actual_margin_source=margin,bindings=bindings,
        static_bindings=[dict(path=str(p),sha256=sha(p)) for p in static_paths],exclusion_bindings=exclusion_bindings,
        old_normalized_exclusions=sorted(old_keys),max_new_constructs=2,max_new_primary_PGD=40,new_environment_queries=0,
        no_parent_recollection=True,no_effect_gate=True,candidate_registered=False))
    C.atomic(path,data);C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind=KIND+'_CASE_FREEZE',seconds=time.perf_counter()-started,
        costs={},new_model_queries=0,new_environment_queries=0,new_PGD=0,source=str(path),utc=C.utc()))
    return data


def verify_bindings(frozen):
    if frozen['source_sha256']!=source_hashes():raise ValueError('FROZEN_DIAGNOSTIC_SOURCE_DRIFT')
    if frozen['actual_margin_source']!=actual_margin_source():raise ValueError('ACTUAL_ORIGINAL_TARGET_MARGIN_CALLABLE_DRIFT')
    for record in frozen['native_bindings']+frozen['bindings']+frozen['static_bindings']+frozen['exclusion_bindings']:
        if sha(record['path'])!=record['sha256']:raise ValueError('FROZEN_DIAGNOSTIC_BINDING_DRIFT:'+record['path'])


def saved_record(item,attempt,saved,rj,ra,parent_raw):
    from cold_nearest_target_margin_reflection import validate_cold
    case=item['case'];c=saved['constructor'];step=saved['source_step'];note=c['cold_nearest_target_margin']
    old=step['candidates'][0];ri=parent_raw['agent_order'].index(case['receiver']);e=saved['runtime_evidence'];cost=e['costs']
    q=typed_normal_q(item,step,ri)
    if (saved['case']!=case or not equal(step,next(v for v in parent_raw['steps'] if v['t']==case['t']))
            or c['receiver']!=case['receiver'] or c['seed']!=old['seed'] or c['slot']!=item['cached_row']['slot']
            or not (c['slot']!=old['slot'] or c['target']!=case['source_evidence_target'])
            or c['target']!=item['cached_row']['target'] or not equal(c['label_q'],q)
            or saved['native_seed_entry']!=item['native_seed_entry'] or not equal(note['chosen_row'],item['cached_row'])
            or not equal(e['numpy_rng_before'],e['numpy_rng_after']) or not equal(e['torch_rng_before'],e['torch_rng_after'])
            or not e['parameters_unchanged']):raise ValueError('ACTUAL_NEW_SUPPORT_PARENT_CACHE_NORMAL_SEED_RNG_IDENTITY')
    if not equal(saved['inputs'],dict(zip(parent_raw['agent_order'],inputs(parent_raw,step)))):
        raise ValueError('ORIGINAL_CURRENT_PARENT_NATIVE_INPUTS_REQUIRED')
    counted=validate_cold(c,saved['inputs'][case['receiver']],case['system'],case['t'],parent_raw['layout'],
        q,step['request_coverage']['all_target_rows'],ri)
    if (cost.get('victim_F_calls')!=20+int(c['point'] is not None) or cost.get('victim_F_samples')!=cost.get('victim_F_calls')
            or cost.get('victim_B_calls')!=20 or cost.get('victim_B_samples')!=20
            or cost.get('pgd_iterations')!=20 or cost.get('pgd_constructs')!=1
            or cost.get('pgd_construct_starts')!=1):raise ValueError('EXPLICIT_TARGET20_PLUS_FINAL_LEGAL_F_20B_ACTUAL_FEES')
    for key,value in counted.items():
        if key.startswith('cold_nearest_target_') and cost.get(key,0)!=value:
            raise ValueError('ACTUAL_PILOT_COMPONENT_COUNTER_DRIFT:'+key)
    x=inputs(parent_raw,step);normal=normal_signature(case['system'],parent_raw,step,x);old_response=signature(case['system'],parent_raw,step,old,normal)
    return plain(dict(status='PASS_NEW_NEAREST_TARGET_MARGIN20_MODEL_ONLY',case=case,attempt=attempt,parent=S.PARENT,base=S.PARENT,
        seed=case['seed'],parent_slot='NOT_MEASURED',source_evidence_slot=old['slot'],source_behavior_candidate=EVIDENCE_CANDIDATE,
        parent_behavior_pairing='NOT_MEASURED',difference_vs='CURRENT_R27_SAVED_CONSTRUCTOR',
        evidence_candidate=EVIDENCE_CANDIDATE,cached_slot=c['slot'],target=c['target'],applied=note['applied'],
        actual_first_paid_kernel_update_exact=True,actual_original_BASE_sampler_exact=True,cached_row_exact=True,fixed_target_exact=True,
        native_response_changed_vs_evidence=not equal(canonical(case['system'],c['signature']['response']),canonical(case['system'],old_response)),
        native_response_equals_normal=equal(canonical(case['system'],c['signature']['response']),canonical(case['system'],normal)),
        native_endpoint_legal=c['point'] is not None,final_native_legality=c['legal'],final_native_norm=c['norm'],
        first_paid_target_margin=note['first_paid']['unclamped_target_margin'],second_paid_target_margin=note['second_paid']['unclamped_target_margin'],
        costs=cost,seconds=e['case_inclusive_seconds'],model_load_seconds_nested=e['model_load_seconds'],
        constructor_arithmetic_seconds_nested=note['constructor_arithmetic_seconds'],observer_seconds_subset=note['observer_seconds'],
        receipt=note,json=rj,npz=ra,new_constructs=1,new_PGD=20,new_environment_queries=0,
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
    summary=dict(status='PASS_TWO_NEW_NEAREST_TARGET_MARGIN20_MODEL_ONLY',parent=S.PARENT,base=S.PARENT,rows=rows,source_sha256=source_hashes(),
        CASE_FREEZE_sha256=sha(ROOT/'CASE_FREEZE.json'),evidence_candidate=EVIDENCE_CANDIDATE,parent_behavior_pairing='NOT_MEASURED',
        new_constructs=2,new_PGD=40,new_environment_queries=0,G='NOT_MEASURED',
        no_parent_recollection=True,no_effect_gate=True,actual_costs=costs)
    C.atomic(ROOT/'SUMMARY.json',summary)
    C.atomic(ROOT/'READBACK_CHECK.json',dict(status='PASS_SOURCE_BOUND_NEW_NEAREST_TARGET_MARGIN_SAVED_KERNEL_BUDGET',source_sha256=source_hashes(),
        CASE_FREEZE_sha256=sha(ROOT/'CASE_FREEZE.json'),parent_source_receipt_sha256=sha(PARENT_PROOF),actual_margin_source=actual_margin_source(),
        raw=[dict(path=v[k],sha256=sha(ROOT/v[k])) for v in rows for k in ('json','npz')],new_model_queries=0,new_environment_queries=0,new_PGD=0))
    fee=dict(kind=KIND+'_SAVED_READBACK',seconds=time.perf_counter()-started,costs={},new_model_queries=0,new_environment_queries=0,new_PGD=0,
        old_paid_calls_not_recharged=True,utc=C.utc());C.atomic(ROOT/'SAVED_READBACK_COSTS.json',fee);C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',fee)
    print('COLD_NEAREST_TARGET_SAVED_READBACK_PASS two new cases;0newqueries',flush=True)


def invoke_constructor(attack,public,obs,normal,item,step,q):
    case=item['case']
    return S.cold_constructor(attack,case['system'],public,obs,case['receiver'],normal,None,case['seed'],20,'weighted',
        actual_t=case['t'],cached_rows=step['request_coverage']['all_target_rows'],normal_q=q)


def source_check():
    started=time.perf_counter();sources=source_hashes();test=C.read(ROOT/'TEST_RECEIPT.json')
    if (test['status']!='PASS' or test['source_sha256']!=sources['cold_nearest_target_margin.py']
            or test['test_sha256']!=sources['test_cold_nearest_target_margin.py']
            or test['actual_margin_source']!=actual_margin_source()):raise ValueError('EXACT_CURRENT_PRODUCTION_TEST_REQUIRED')
    native=parent_bindings();excluded,bindings=exclusions()
    for system in ('OBS','RIAL'):
        module=importlib.import_module(('frozen_v12' if system=='OBS' else 'frozen_rial_v12')+'.margin_objective')
        if module.targeted_margin is not S.targeted_margin:raise ValueError('ACTUAL_NATIVE_MARGIN_CALLABLE_IDENTITY')
    q=np.array([.1234567,-.7],np.float32)
    typed_normal_q(dict(normal_q=q.tolist()),dict(q=np.array([q],np.float32)),0)
    captured=[];original=S.cold_constructor;fake_rows=[dict(receiver_index=0)]
    def fake(*args,**kwargs):captured.append((args,kwargs));return dict(mock_only=True)
    S.cold_constructor=fake
    try:
        item=dict(case=dict(system='OBS',receiver='receiver',seed=123,t=4))
        result=invoke_constructor(None,None,{},None,item,dict(request_coverage=dict(all_target_rows=fake_rows)),q)
        args,kwargs=captured[0]
        if (result!={'mock_only':True} or len(captured)!=1 or args[1]!='OBS' or args[4]!='receiver'
                or args[6:10]!=(None,123,20,'weighted') or kwargs['actual_t']!=4
                or kwargs['cached_rows'] is not fake_rows or kwargs['normal_q'] is not q or q.dtype!=np.float32):
            raise ValueError('ACTUAL_DIAGNOSTIC_ENTRY_CONSTRUCTOR_ARGUMENT_METADATA')
    finally:S.cold_constructor=original
    record=dict(status='PASS_SOURCE_BOUND_FINITE_NEAREST_TARGET_DIAGNOSTIC_METADATA',source_sha256=sources,
        actual_margin_source=actual_margin_source(),native_bindings=native,exclusion_bindings=bindings,excluded_identities=len(excluded),
        parent=S.PARENT,real_model_queries=0,environment_queries=0,new_PGD=0,checkpoint_loads=0,
        production_test_reused=True,constructor_entry_mock_only=True,complete_rows_argument_exact=True,actual_t_argument_exact=True,
        normal_q_transport_float32_bitwise_exact=True,CASE_FREEZE_created=False,STATE_written=False,worker_lock_taken=False,
        seconds=time.perf_counter()-started)
    C.atomic(ROOT/'SOURCE_CHECK.json',record)
    C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(record,kind=KIND+'_SOURCE_CHECK',costs={},utc=C.utc()))
    print('COLD_NEAREST_TARGET_SOURCE_METADATA_PASS 0queries',flush=True)


def science(frozen):
    verify_bindings(frozen)
    if (ROOT/'SUMMARY.json').exists():print('COLD_NEAREST_TARGET_COMPLETE_REUSED');return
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
            ri=raw['agent_order'].index(case['receiver']);transport=typed_normal_q(item,step,ri)
            layout_mod=importlib.import_module(('frozen_v12' if case['system']=='OBS' else 'frozen_rial_v12')+'.native')
            if not equal(S.nearest_row(transport,ri,step['request_coverage']['all_target_rows'],layout_mod.Layout(**raw['layout'])),item['cached_row']):
                raise ValueError('FROZEN_CURRENT_PARENT_CACHED_ROW_BEFORE_MODEL_LOAD')
            if raw['random_plan']['search'][case['t']]!=item['native_seed_entry'] or item['native_seed_entry']['BASE']!=case['seed']:
                raise ValueError('ORIGINAL_REAL_BASE_SEED_ENTRY_BEFORE_MODEL_LOAD')
            progress.update(case=case,inputs=obs,source_step=step,native_seed_entry=item['native_seed_entry'])
            ms=S.install(case['system']);verify(ms,'cold_nearest_target_margin','install.<locals>.execute',C.ROOT/'cold_nearest_target_margin.py')
            loading=time.perf_counter();public=public_from_saved(case['system'],result,raw);public.active_algorithm=S.PROPOSAL
            load_seconds=time.perf_counter()-loading;before=Counter(public.meter.counts)
            load=dict(case=case,attempt=attempt,seconds=load_seconds,costs=dict(public.meter.counts),nested_in_case_seconds=True)
            C.append(ROOT/'COSTS.jsonl',dict(kind='MODEL_LOAD',**load));C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind=KIND+'_MODEL_LOAD',**load))
            q=np.asarray(step['q']);L=raw['layout'];normal={a:[int(q[i].argmax()),obs[a][:L['message']].copy()] for i,a in enumerate(public.agents)} if case['system']=='OBS' else {
                a:[int(q[i].argmax())%L['env_actions'],int(q[i].argmax())//L['env_actions']] for i,a in enumerate(public.agents)}
            rng=(np.random.get_state(),torch.get_rng_state().numpy().copy())
            attack=importlib.import_module(('frozen_v12' if case['system']=='OBS' else 'frozen_rial_v12')+'.attack')
            c=invoke_constructor(attack,public,obs,normal,item,step,transport);c['receiver']=case['receiver'];progress['constructor']=c
            evidence=dict(costs=dict(public.meter.counts-before),numpy_rng_before=rng[0],numpy_rng_after=np.random.get_state(),
                torch_rng_before=rng[1],torch_rng_after=torch.get_rng_state().numpy().copy(),case_inclusive_seconds=time.perf_counter()-started,
                model_load_seconds=load_seconds,parameters_unchanged=all(not v.requires_grad and v.grad is None for v in public.native.Q_1.parameters())
                and tuple(v._version for v in public.native.Q_1.parameters())==public.parameter_versions)
            progress.update(normal=normal,runtime_evidence=evidence)
            saved=dict(case=case,inputs=obs,source_step=step,native_seed_entry=item['native_seed_entry'],normal=normal,constructor=c,runtime_evidence=evidence,G='NOT_MEASURED')
            saved_raw=write_trajectory(ROOT,f'cold_nearest_target_margin_case_{index}',attempt,saved)
            record=saved_record(item,attempt,saved,*saved_raw,raw)
            C.atomic(attempt_path,dict(record,status='COMPLETE',saved_raw=saved_raw,utc=C.utc()));C.append(ROOT/'COSTS.jsonl',dict(kind='FIXED_CASE',**record));local_charged=True
            C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',dict(kind=KIND+'_FIXED_CASE',**record));global_charged=True;C.atomic(destination,record)
            print('COLD_NEAREST_TARGET_FIXED',case['system'],'evidence slot',case['source_evidence_slot'],'to',c['slot'],'F/B',evidence['costs'].get('victim_F_calls'),evidence['costs'].get('victim_B_calls'),flush=True)
        except BaseException as error:
            if saved_raw is None and progress:saved_raw=write_trajectory(ROOT,f'cold_nearest_target_margin_case_{index}',attempt,dict(progress,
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
    if '--freeze-only' in args:print('COLD_NEAREST_TARGET_TWO_NEW_STRUCTURAL_CASES_FROZEN 0queries');return
    if '--saved-readback' in args or '--repair-saved' in args:readback(frozen,'--repair-saved' in args);return
    with C.lock(C.ROOT/'WORKER.lock'):science(frozen)


if __name__=='__main__':main()

