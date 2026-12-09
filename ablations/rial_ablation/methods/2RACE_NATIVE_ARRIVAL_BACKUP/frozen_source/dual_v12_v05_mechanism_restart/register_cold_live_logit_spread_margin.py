import ast,hashlib,importlib,inspect,json,shutil,sys
from collections import Counter
from pathlib import Path
import context as C
from bootstrap import immutable
from cold_live_logit_spread_margin import PROPOSAL,PARENT
import cold_live_logit_spread_margin as METHOD
from cold_live_logit_spread_margin_diagnostic import SOURCES,source_hashes as diagnostic_hashes,PARENT_PROOF,actual_margin_source,actual_live_objective_source,core_callback_identity

ROOT=C.ROOT/'diagnostics/COLD_LIVE_LOGIT_SPREAD_MARGIN'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def pilot_check(pilot):
    rows=pilot['rows']
    if (pilot['status']!='PASS_TWO_NEW_LIVE_LOGIT_SPREAD_MARGIN20_MODEL_ONLY' or pilot['parent']!=PARENT or len(rows)!=2
            or pilot['new_constructs']!=2 or pilot['new_PGD']!=40 or pilot['new_environment_queries']
            or not pilot['no_parent_recollection'] or pilot['G']!='NOT_MEASURED'):
        raise ValueError('TWO_SOURCE_BOUND_SINGLE_NEAREST_TARGET20_TECHNICAL_PILOTS_REQUIRED')
    for row in rows:
        if (row['status']!='PASS_NEW_LIVE_LOGIT_SPREAD_MARGIN20_MODEL_ONLY'
                or not row['actual_first_paid_kernel_update_exact'] or not row['actual_original_BASE_sampler_exact']
                or not row['cached_row_exact'] or not row['fixed_target_exact']
                or not row['chosen_receiver_constructor_input_exact'] or not row['actual_live_objective_dispatch_exact']
                or row['new_constructs']!=1 or row['new_PGD']!=20 or row['new_environment_queries']
                or row['costs']['victim_F_calls']!=20+int(row['native_endpoint_legal']) or row['costs']['victim_B_calls']!=20
                or row['costs']['pgd_iterations']!=20 or row['costs']['pgd_constructs']!=1
                or row['G']!='NOT_MEASURED' or row['unselected_G']!='NOT_MEASURED'):
            raise ValueError('PILOT_ORIGINAL_BASE20_TARGET_MARGIN_BUDGET_AND_SAVED_KERNEL')
    return dict(actual_BASE_sampler_checks=2,constructs=2,primary_PGD=40,F=sum(row['costs']['victim_F_calls'] for row in rows),B=40,
        G='NOT_MEASURED',environment_delivery='NOT_MEASURED',effect_not_registration_gate=True)


def main():
    with C.lock(C.ROOT/'WORKER.lock'):
        folder=C.ROOT/'candidates'/PROPOSAL
        if (folder/'FREEZE.json').exists():print('COLD_LIVE_LOGIT_SPREAD_MARGIN_EXISTING_FREEZE_REUSED');return
        state=C.read(C.ROOT/'STATE.json')
        current_handover=C.read(C.ROOT/'analysis'/state['candidate']/'COMPLETION_CLOSEOUT.json')
        handover=C.read(C.ROOT/'analysis'/PARENT/'COMPLETION_CLOSEOUT.json')
        if (state['completed']!=594 or current_handover['valid_commits']!=594 or current_handover['candidate']!=state['candidate'] or state['goal_reached']
                or state.get('experimental_worker_running') or handover['status']!='PASS_COMPLETE594_WITH_PARENT_AND_COSTS'
                or handover['valid_commits']!=594 or handover['goal_reached']):
            raise ValueError('COMPLETED_R29_TRUE_PARENT_SAFE_BOUNDARY_REQUIRED')
        if (C.ROOT/'STOP.json').exists():raise ValueError('EXPLICIT_USER_STOP_PRESERVED')
        if PARENT!='R29_COLD_GLOBAL_NEAREST_MARGIN' or C.read(C.ROOT/'SOURCE_CONTROLS.json')['status']!='PASS':
            raise ValueError('DIRECT_R29_PARENT_AND_EXISTING_CONTROLS_REQUIRED')
        parent_folder=C.ROOT/'candidates'/PARENT
        parent_freeze=C.read(parent_folder/'FREEZE.json');parent_source_receipt=C.read(parent_folder/'SOURCE_RECEIPT.json')
        parent_sources=parent_freeze['source_sha256']
        if len(parent_sources)!=28 or len(parent_source_receipt['external_sources'])!=56:
            raise ValueError('ACTUAL_MODERN_R29_ROOT28_AND_EXTERNAL56_SOURCE_RECEIPT')
        for name,digest in parent_sources.items():
            if sha(C.ROOT/name)!=digest or sha(parent_folder/'code'/name)!=digest:
                raise ValueError('DIRECT_R29_PARENT_ROOT_SOURCE_DRIFT:'+name)
        for item in parent_source_receipt['external_sources']:
            if sha(Path(item['path']))!=item['sha256'] or sha(parent_folder/item['archive'])!=item['sha256']:
                raise ValueError('DIRECT_R29_PARENT_EXTERNAL_SOURCE_DRIFT:'+item['module'])
        for item in parent_source_receipt['kernel']:
            if sha(Path(item['path']))!=item['sha256']:raise ValueError('DIRECT_R29_PARENT_KERNEL_DRIFT')
        parent_tasks=C.tasks(PARENT);parent_results=C.results(parent_tasks)
        if parent_tasks!=C.inherited.read_manifest(parent_folder/'MAIN_TASKS.jsonl'):
            raise ValueError('ORIGINAL_R29_MANIFEST594_IDENTITY_REQUIRED')
        parent_summary=C.read(C.ROOT/'summaries'/f'{PARENT}.json')
        if (len(parent_results)!=594 or not parent_summary['complete'] or parent_summary['completed']!=594
                or len(parent_summary['cells'])!=30 or Counter(t['system'] for t in parent_tasks)!=Counter(OBS=270,RIAL=324)):
            raise ValueError('REAL_COMPLETE_R29_PARENT594_REQUIRED')
        from evaluation import evaluate
        if evaluate(parent_tasks,parent_results,PARENT,C.read(C.ROOT/'BASELINE_SOURCES.json'))!=parent_summary:
            raise ValueError('ORIGINAL_R29_SAVED30_CELL_EVALUATOR_DRIFT')
        parent_receipt=dict(status='VERIFIED_DIRECT_R29_COMPLETE594_AT_R31_FREEZE',candidate=PARENT,
            valid_commits=len(parent_results),summary_path=str(C.ROOT/'summaries'/f'{PARENT}.json'),
            summary_sha256=sha(C.ROOT/'summaries'/f'{PARENT}.json'),systems=parent_summary['systems'],
            original_archived_sources=parent_sources,manifest_sha256=sha(parent_folder/'MAIN_TASKS.jsonl'),
            original_freeze_sha256=sha(parent_folder/'FREEZE.json'),source_receipt_sha256=sha(parent_folder/'SOURCE_RECEIPT.json'),
            original_completion=handover,parent_external_sources=parent_source_receipt['external_sources'],
            parent_kernel=parent_source_receipt['kernel'],base_reference='R04_GLOBAL_GEOMETRY_SCOPE')
        card=C.read(ROOT/'HYPOTHESIS_CARD.json');check=C.read(ROOT/'TEST_RECEIPT.json');pilot=C.read(ROOT/'SUMMARY.json')
        if card['parent']!=PARENT or card['candidate_proposal']!=PROPOSAL:raise ValueError('PROSPECTIVE_COLD_PARENT_IDENTITY')
        if (check['status']!='PASS' or check['source_sha256']!=sha(C.ROOT/'cold_live_logit_spread_margin.py')
                or check['test_sha256']!=sha(C.ROOT/'test_cold_live_logit_spread_margin.py')
                or check['actual_live_callback']!=core_callback_identity()
                or check['actual_margin_source']!=actual_margin_source()):
            raise ValueError('SOURCE_BOUND_COLD_CHECKS_REQUIRED')
        outer_check=C.read(ROOT/'OUTER_TEST_RECEIPT.json')
        outer_files={'register_cold_live_logit_spread_margin.py','cold_live_logit_spread_margin_runner.py','cold_live_logit_spread_margin_reflection.py','cold_live_logit_spread_margin_diagnostic.py'}
        if (outer_check['status']!='PASS' or set(outer_check['source_sha256'])!=outer_files
                or outer_check['real_model_queries'] or outer_check['environment_queries'] or outer_check['MAIN_records_created']):
            raise ValueError('SOURCE_BOUND_OUTER_PURE_CHECKS_REQUIRED')
        for name,digest in outer_check['source_sha256'].items():
            if sha(C.ROOT/name)!=digest:raise ValueError('OUTER_PURE_CHECK_SOURCE_DRIFT:'+name)
        independent=C.read(ROOT/'INDEPENDENT_SOURCE_REVIEW.json')
        new_files={name for name in SOURCES if name in ('cold_live_logit_spread_margin.py','test_cold_live_logit_spread_margin.py',
            'cold_live_logit_spread_margin_diagnostic.py','register_cold_live_logit_spread_margin.py',
            'cold_live_logit_spread_margin_runner.py','cold_live_logit_spread_margin_reflection.py')}
        if not independent['status'].startswith('PASS') or independent['source_sha256']!={name:sha(C.ROOT/name)for name in new_files}:
            raise ValueError('EXACT_UNIFIED_SIX_SOURCE_INDEPENDENT_REVIEW_REQUIRED')
        witness=pilot_check(pilot);readback=C.read(ROOT/'READBACK_CHECK.json')
        if (readback['status']!='PASS_SOURCE_BOUND_NEW_LIVE_LOGIT_SPREAD_MARGIN_SAVED_KERNEL_BUDGET'
                or set(readback['source_sha256'])!=set(SOURCES) or readback['source_sha256']!=diagnostic_hashes()
                or pilot['source_sha256']!=diagnostic_hashes()
                or C.read(ROOT/'CASE_FREEZE.json')['source_sha256']!=diagnostic_hashes()
                or readback['CASE_FREEZE_sha256']!=sha(ROOT/'CASE_FREEZE.json')
                or readback['parent_source_receipt_sha256']!=sha(PARENT_PROOF)
                or readback['actual_margin_source']!=actual_margin_source()
                or readback['actual_live_objective_source']!=actual_live_objective_source()):
            raise ValueError('REAL_SOURCE_BOUND_SAVED_NEW_PILOT_READBACK_REQUIRED')
        for name,digest in readback['source_sha256'].items():
            if sha(C.ROOT/name)!=digest:raise ValueError('SAVED_READBACK_SOURCE_DRIFT:'+name)
        for item in readback['raw']:
            if sha(ROOT/item['path'])!=item['sha256']:raise ValueError('SAVED_NEAREST_TARGET_PILOT_RAW_DRIFT')
        diagnostic_freeze=C.read(ROOT/'CASE_FREEZE.json')
        if (diagnostic_freeze['parent']!=PARENT or diagnostic_freeze['max_new_constructs']!=2
                or diagnostic_freeze['max_new_primary_PGD']!=40 or diagnostic_freeze['new_environment_queries']
                or not diagnostic_freeze['no_parent_recollection'] or not diagnostic_freeze['no_effect_gate']
                or diagnostic_freeze['actual_margin_source']!=actual_margin_source()
                or diagnostic_freeze['actual_live_objective_source']!=actual_live_objective_source()
                or not diagnostic_freeze['inherited_case_plan']['cases_copied_exact']):
            raise ValueError('PROSPECTIVE_ORIGINAL_DIAGNOSTIC_LIMITS_AND_CARD')
        for item in diagnostic_freeze['native_bindings']+diagnostic_freeze['bindings']+diagnostic_freeze['static_bindings']+diagnostic_freeze['inherited_parent_plan_bindings']:
            if sha(Path(item['path']))!=item['sha256']:raise ValueError('SOURCE_BOUND_DIAGNOSTIC_BINDING_DRIFT')
        immutable(folder/'HYPOTHESIS_CARD.json',dict(card,candidate=PROPOSAL,pilot=witness))
        immutable(folder/'PARAMETERS.json',dict(candidate=PROPOSAL,parent=PARENT,primary_factor=card['primary_factor'],
            cold_only=True,continuous_objective_only=True,actual_objective='LIVE_LOGIT_SPREAD_MARGIN',parent_constructor_interface='TARGET_MARGIN',
            numerator='ORIGINAL_CLIPPED_FIXED_TARGET_QTARGET_MINUS_MAXOTHER_MAX0',live_D='TOP1_MINUS_AVERAGE_TOP3_TOP4',
            D_positive='CLIPPED_MARGIN_DIVIDED_BY_LIVE_D_PLUS_AUTHOR_1E_MINUS12',author_epsilon=1e-12,
            D_zero='EXACT_ORIGINAL_CLIPPED_MARGIN_NO_CE_FALLBACK',denominator_detached=False,live_recomputed_each_original_paid_forward=True,
            fewer_than_four_logits='EXACT_ORIGINAL_CLIPPED_MARGIN_STRUCTURAL_ONLY_NO_CE',
            unchanged_R29_global_domain_target_slot_BASE_sampler=True,BASE_seed='ORIGINAL_ISOLATED_RANDOM_PLAN',
            no_R30_center_initialization=True,iterations=20,step=.1,L2=1.,targeted_path_F='20+I_FINAL_LEGAL',targeted_path_B=20,
            constructor_W_ranking_F=0,constructor_W_ranking_B=0,constructor_normal_label_F=0,
            no_positive_finite_row='UNCHANGED_PARENT_R29_ORIGINAL_W20',fallback_F='23+I_FINAL_LEGAL',fallback_B=21,
            no_new_distance_eligibility_gate=True,no_circle_or_reference_gate=True,no_restart=True,
            warm_all_exact_R29=True,base_reference='R04_GLOBAL_GEOMETRY_SCOPE',final_only=True,single_receiver_single_slot=True,
            no_learning=True,no_evaluator_features=True,main_pruning=False,same_rule_all_systems_environments_models_q=True))
        files=tuple(dict.fromkeys((*parent_sources,'context.py','runner.py','evaluation.py','global_scope.py',
            'cold_live_logit_spread_margin.py','cold_live_logit_spread_margin_diagnostic.py','register_cold_live_logit_spread_margin.py',
            'cold_live_logit_spread_margin_runner.py','cold_live_logit_spread_margin_reflection.py','test_cold_live_logit_spread_margin.py',
            'dispatch_guard.py','research_continuity.py','anchor_evidence.py','reflection.py',
            'scope_diagnostic.py','cold_scope.py','test_restart.py','mechanism.py',
            'cold_second_receiver_diagnostic.py',
            'test_cold_l2_support.py','cold_l2_support.py')))
        hashes={}
        for name in files:
            source=C.ROOT/name;saved=folder/'code'/name;ast.parse(source.read_text('utf-8-sig'),filename=str(source))
            saved.parent.mkdir(parents=True,exist_ok=True)
            if saved.exists() and saved.read_bytes()!=source.read_bytes():raise ValueError('FREEZE_SOURCE_CONFLICT:'+name)
            if not saved.exists():shutil.copyfile(source,saved)
            hashes[name]=sha(source)
        if len(hashes)!=34:raise ValueError('DIRECT_R29_ROOT28_PLUS_SIX_NEW_LIVE_SOURCES34')
        tasks=C.tasks(PROPOSAL)
        normalized=[{k:v for k,v in t.items() if k not in ('task_id','algorithm_id','algorithm_version')} for t in tasks]
        parent_normalized=[{k:v for k,v in t.items() if k not in ('task_id','algorithm_id','algorithm_version')} for t in parent_tasks]
        if (len(tasks)!=594 or len({t['task_id'] for t in tasks})!=594 or normalized!=parent_normalized
                or Counter(t['system'] for t in tasks)!=Counter(OBS=270,RIAL=324)
                or sum(t['episode_index']<2 for t in tasks)!=180):raise ValueError('ORIGINAL594_INCLUDING180_REQUIRED')
        C.inherited.write_manifest(folder/'MAIN_TASKS.jsonl',tasks)
        kernels=[]
        for name in ('custom_cleverhans.projected_gradient_descent','custom_cleverhans.fast_gradient_method','custom_cleverhans.utils'):
            path=Path(importlib.import_module(name).__file__).resolve();kernels.append(dict(module=name,path=str(path),sha256=sha(path)))


        for system in ('OBS','RIAL'):C.inherited.modules(system)
        external=[];repository=Path(C.PYTHON).resolve().parents[2]
        for name,module in sorted(sys.modules.items()):
            raw_path=getattr(module,'__file__',None)
            if not raw_path:continue
            path=Path(raw_path).resolve()
            if path.suffix!='.py' or path.is_relative_to(repository/'.venv'):continue
            if not (path.is_relative_to(C.ENGINE) or path.is_relative_to(repository) or path in (C.OLD/'core.py',C.OLD/'bins.py')):continue
            archived=folder/'external_code'/Path(*name.split('.')).with_suffix('.py')
            archived.parent.mkdir(parents=True,exist_ok=True)
            if archived.exists() and archived.read_bytes()!=path.read_bytes():raise ValueError('EXTERNAL_SOURCE_ARCHIVE_CONFLICT:'+name)
            if not archived.exists():shutil.copyfile(path,archived)
            external.append(dict(module=name,path=str(path),archive=str(archived.relative_to(folder)),sha256=sha(path)))


        margin=METHOD.parent.parent.targeted_margin;margin_path=Path(inspect.getsourcefile(margin)).resolve()
        margin_module=importlib.import_module(margin.__module__)
        if margin.__module__!='dual_target_margin' or margin.__qualname__!='targeted_margin' or Path(margin_module.__file__).resolve()!=margin_path:
            raise ValueError('ACTUAL_ORIGINAL_TARGETED_MARGIN_CALLABLE_IDENTITY')
        margin_archive=folder/'external_code/dual_target_margin.py';margin_archive.parent.mkdir(parents=True,exist_ok=True)
        if margin_archive.exists() and margin_archive.read_bytes()!=margin_path.read_bytes():raise ValueError('ACTUAL_MARGIN_ARCHIVE_CONFLICT')
        if not margin_archive.exists():shutil.copyfile(margin_path,margin_archive)
        if not any(item['module']=='dual_target_margin' for item in external):
            external.append(dict(module='dual_target_margin',path=str(margin_path),archive=str(margin_archive.relative_to(folder)),sha256=sha(margin_path)))
        margin_binding=dict(module=margin.__module__,qualname=margin.__qualname__,path=str(margin_path),
            sha256=sha(margin_path),archive=str(margin_archive.relative_to(folder)),function_source_sha256=hashlib.sha256(inspect.getsource(margin).encode('utf-8')).hexdigest())
        helpers={}
        for name in ('refresh_context_current.py','bootstrap.py'):
            source=C.ROOT/name;saved=folder/'entry_helpers'/name;saved.parent.mkdir(parents=True,exist_ok=True)
            if saved.exists() and saved.read_bytes()!=source.read_bytes():raise ValueError('ENTRY_HELPER_ARCHIVE_CONFLICT')
            if not saved.exists():shutil.copyfile(source,saved)
            helpers[name]=sha(source)
        runtime_path=C.ROOT/'diagnostics/COLD_NEAREST_TARGET_MARGIN/ACTUAL_CLAMP_TIE_RUNTIME.json';runtime_helper=C.ROOT/'verify_r28_clamp_runtime.py'
        runtime=C.read(runtime_path)
        if (runtime['margin_sha256']!=margin_binding['sha256'] or runtime['real_model_queries'] or runtime['environment_queries']):
            raise ValueError('SAVED_ACTUAL_MARGIN_RUNTIME_SOURCE_BINDING')
        runtime_archive=folder/'evidence_source'/runtime_helper.name;runtime_archive.parent.mkdir(parents=True,exist_ok=True)
        if runtime_archive.exists() and runtime_archive.read_bytes()!=runtime_helper.read_bytes():raise ValueError('RUNTIME_EVIDENCE_SOURCE_ARCHIVE_CONFLICT')
        if not runtime_archive.exists():shutil.copyfile(runtime_helper,runtime_archive)
        nearest_cost_path=C.ROOT/'analysis/R30_COLD_CENTER_NEAREST_MARGIN/FIXED_TARGET_LOSS_NEAREST_SOURCE_COMPARISON_COSTS.json'
        prior_nearest_cost=C.ROOT/'analysis/R30_COLD_CENTER_NEAREST_MARGIN/FIXED_TARGET_LOSS_COMPARISON_BEFORE_LOW_DIMENSIONAL_RECIPE/FIXED_TARGET_LOSS_NEAREST_SOURCE_COMPARISON_COSTS.json'
        old_fees=[json.loads(line) for line in (C.ROOT/'MODEL_ONLY_COSTS.jsonl').read_text('utf-8').splitlines() if line.strip()]
        source_fee_refs=[]
        for source_cost_path in (prior_nearest_cost,nearest_cost_path,ROOT/'ROOT_SOURCE_READ_COSTS.json'):
            source_cost=C.read(source_cost_path);source_id=dict(path=str(source_cost_path),sha256=sha(source_cost_path))
            matched=[v for v in old_fees if v.get('artifact_identity')==source_id or v.get('independent_analysis_identity')==source_id]
            if not matched:
                record=dict(kind=source_cost.get('kind','R31_LIVE_SPREAD_DIRECTED_NEAREST_SOURCE_NOTE'),
                    artifact_identity=source_id,original_record=source_cost,costs={},model_queries=0,environment_queries=0,new_PGD=0,
                    full_manual_seconds='NOT_AVAILABLE',timing_scope='Original schema/provenance retained. Cumulative/repeated observed command-wall lists are not new CPU charges and are never summed across revisions; distinct owner binding stopwatch scope is retained, no invented seconds or nested sums.')
                C.append(C.ROOT/'MODEL_ONLY_COSTS.jsonl',record);old_fees.append(record)
            source_fee_refs.append(dict(artifact_identity=source_id,status='REUSED'if matched else'IMPORTED_ONCE'))
        immutable(folder/'SOURCE_RECEIPT.json',dict(parent=PARENT,parent_complete=594,parent_receipt=parent_receipt,
            direct_R29_complete=handover,current_handover_complete=current_handover,base_reference_R04=True,no_R30_center_controller_inherited=True,pure_lineage=card['provenance'],checks=check,outer_checks=outer_check,pilot=pilot,
            base_R04_reference=dict(path=str(C.ROOT/'analysis'/PARENT/'R04_REFERENCE_PAIRED_EPISODES.csv'),
                sha256=sha(C.ROOT/'analysis'/PARENT/'R04_REFERENCE_PAIRED_EPISODES.csv')),
            saved_pilot_readback=readback,kernel=kernels,external_sources=external,actual_margin_callable=margin_binding,fixed_cases=C.read(ROOT/'CASE_FREEZE.json'),
            current_mechanism_evidence=card['evidence'],root_design_entry_evidence=C.read(ROOT/'ROOT_DESIGN_ENTRY_EVIDENCE.json'),
            root_design_entry_evidence_sha256=sha(ROOT/'ROOT_DESIGN_ENTRY_EVIDENCE.json'),
            prior_concentrated_review=state.get('last_concentrated_review'),
            valid_new_mechanisms_before_candidate=state.get('valid_new_mechanisms_since_concentrated_review'),
            actual_live_objective_callable=actual_live_objective_source(),
            inherited_technical_case_plan=diagnostic_freeze['inherited_case_plan'],
            auxiliary_source_fee_references=source_fee_refs,
            nearest_source_comparison=dict(note_path=str(C.ROOT/'analysis/R30_COLD_CENTER_NEAREST_MARGIN/FIXED_TARGET_LOSS_NEAREST_SOURCE_COMPARISON.md'),
                note_sha256=sha(C.ROOT/'analysis/R30_COLD_CENTER_NEAREST_MARGIN/FIXED_TARGET_LOSS_NEAREST_SOURCE_COMPARISON.md'),
                receipt=C.read(C.ROOT/'analysis/R30_COLD_CENTER_NEAREST_MARGIN/FIXED_TARGET_LOSS_NEAREST_SOURCE_COMPARISON_RECEIPT.json'),
                receipt_sha256=sha(C.ROOT/'analysis/R30_COLD_CENTER_NEAREST_MARGIN/FIXED_TARGET_LOSS_NEAREST_SOURCE_COMPARISON_RECEIPT.json')),
            prospective_design_source_review=independent,
            original_core_source_review=dict(path=str(ROOT/'INDEPENDENT_CORE_SOURCE_REVIEW.json'),sha256=sha(ROOT/'INDEPENDENT_CORE_SOURCE_REVIEW.json')),
            saved_margin_runtime_evidence=dict(receipt_path=str(runtime_path),receipt_sha256=sha(runtime_path),receipt=runtime,
                helper_path=str(runtime_helper),helper_sha256=sha(runtime_helper),archive=str(runtime_archive.relative_to(folder)),
                cost_kind='SYNTHETIC_R28_BOUND_CLAMP_TIE_RUNTIME',historical_evidence_only=True,old_runtime_cost_not_charged_again=True),
            pilot_raw_sha256=readback['raw'],
            entry_helper_sha256_at_freeze=helpers,entry_helper_scope='ARCHIVED_ENGINEERING_SOURCE_NOT_ROOT_WRITER_IDENTITY',
            original_sample_lock_sha256=sha(C.OLD/'SAMPLE_PLAN_LOCK.json'),source_random_plan_sha256=sha(C.ROOT/'SOURCE_RANDOM_PLAN.json'),
            baseline_sources_sha256=sha(C.ROOT/'BASELINE_SOURCES.json'),source_controls_sha256=sha(C.ROOT/'SOURCE_CONTROLS.json'),
            source_index_sha256=sha(C.ROOT/'SOURCE_INDEX.json'),
            no_parent_recollection=True,all_old_sources_negative_results_costs_preserved=True,G_from_pilot='NOT_MEASURED'))
        immutable(folder/'FREEZE.json',dict(candidate=PROPOSAL,parent=PARENT,MAIN=594,SCREEN_in_MAIN=180,source_sha256=hashes,
            expected_episode_module='cold_live_logit_spread_margin',expected_episode_qualname='install.<locals>.execute',
            main_pruning=False,evaluator_only=True,same_original_sample_lock=True,same_original_random_plan=True,
            autonomous_success='Same valid frozen full594 version OBS>=12 andRIAL>=12'))
        C.update(candidate=PROPOSAL,parent=PARENT,candidate_status='FROZEN_MAIN',research_stage='EVALUATING',completed=len(C.results(tasks)),
            planned=594,screen_prefix=180,goal_reached=False,session_status='ACTIVE',bin_goal={},evaluation_status='EVALUATING',
            experimental_worker_running=False,current=None,error=None,pause_reason=None,active_diagnostic=None,analysis_receipt=None,
            next_action='COMPLETE594_THEN_LIVE_LOGIT_SPREAD_DIRECT_R29_READBACK_R04_REFERENCE_AND_REFLECT',local_execution='FINITE_CALCULATION_NO_MONITOR')
        print('COLD_LIVE_LOGIT_SPREAD_MARGIN_FROZEN594 directR29; only cold continuous loss')


if __name__=='__main__':main()
