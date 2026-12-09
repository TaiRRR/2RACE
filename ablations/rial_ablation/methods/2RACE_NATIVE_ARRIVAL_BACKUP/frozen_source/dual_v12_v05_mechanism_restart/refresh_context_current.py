import context as C

def main():
    s=C.read(C.ROOT/'STATE.json')
    lines=['# Current research state','',
        'Same BIN1215 research. CONTRACT and R04_SUPPLY_AMENDMENT.json are active; old SESSION_HANDOFF is historical. Frozen R04 remains the main behavioral base; STATE records the actual direct parent. Technical dispatch/time/cache repairs remain active.',
        'One frozen version must reach OBS>=12/15 AND RIAL>=12/15 against all eight baselines. Goal is evaluator-only.',
        'Same594 MAIN;180 prefix included; no MAIN pruning, new initials, baseline reruns, p/CI/minN gate or candidate/hour stopping cap.',
        'Q058 historical GPU + missing OBS traffic CPU baseline cache are unpaired with new CPU data. V12 reference241/594 remains PARTIAL.',
        'V12 -> pure V05, with explicit parent for every new mechanism. Old sources, negative results and failed fees remain unchanged.','',
        '|candidate|complete MAIN|OBS/RIAL|status|','|---|---|---|---|']
    for folder in sorted((C.ROOT/'candidates').iterdir()):
        p=C.ROOT/'summaries'/f'{folder.name}.json'
        if not p.exists():continue
        g=C.read(p)
        lines.append(f"|{folder.name}|{g.get('completed','see task receipts')}/594|{g['systems']['OBS']['win']}/{g['systems']['RIAL']['win']}|{g['status']}|")
    lines+=['',f"Current: {s.get('candidate')}; {s.get('completed')}/{s.get('planned')}; {s.get('candidate_status')}.",
        f"Direct parent: {s.get('parent')}; proposed candidate: {s.get('proposed_candidate')}.",
        f"Stage: {s.get('research_stage')}; session: {s.get('session_status')}; next action: {s.get('next_action')}.",
        f"goal_reached={s.get('goal_reached')}; authorization_still_valid={s.get('authorization_still_valid',True)}.",
        'R05 original-first reservation passed parent/output readback; complete13/5, mixed G changes.',
        'R06 transfers already-tried N18 set-margin to R04 supply; complete12/4, OBS exact R04.',
        'R07 aligns initialization slot/direction to the normal-input active group derivative; complete12/5; PASS_ONE_RECIPE_FACTOR.',
        'All R05--R09 MAIN and parent readbacks completed exit0. R08/R09 were subsequently registered and fully evaluated.',
        'R08 changed second-path coverage but no same-state actual delivery; all native G matched R04. R09 changed delivery with mixed G effects.',
        'R09 collected90 independent TRAIN episodes (45 paired physical starts), one nonneural parameter fit; no victim update. OBS scoring degenerates exactly to parent.',
        'R10 nominal594 is INVALID_METHOD_DISPATCH: methods.execute hook was not the imported episode.execute. All raw G and fees retained; nominal12/3 is not a magnitude-mechanism result.',
        'R10R1 is the independent technical identity for the same fitted parameters and source flows, binding actual episode global dispatch. No refit/new TRAIN. Integration and first real commit receipts are in repair_evidence/R10_EPISODE_DISPATCH.',
        'R11 complete594, OBS12/RIAL5; all original constructors matched R04 at equal public states. Static honest-outgoing propagation changed RIAL choices but did not improve Nav/PP-D meanG. No new TRAIN.',
        'R12 is known best-paid-point retention transferred to the exact R04 warm margin paths; no new gradient iteration, target, gate or W fallback. Five fixed source decisions passed; OBS/PP-D delivery changed once, RIAL four cases unchanged; no diagnostic harm measured.',
        'R12 complete594, OBS10/RIAL5. All delivered inputs/full responses/G/costs logged; per-constructor path_selection was dropped by original compact_step. Full readback explicitly limits original path evidence to fixed/synthetic checks, and uses matched-parent DERIVED comparisons; no replay/backfill.',
        'R13 complete594, OBS12/RIAL7, only RIAL/PP-O has nativeG changes vsR04 (mean parent-minus-candidate+.3796296,5positive/45zero/4negative); TJ-L extra36636F/36636B produced no new request. No full goal.',
        'R14 first96 physical records INVALID_TIME_BINDING: native episode passes positional reference,t but adapter read kwargs t only. Original G/fees/source remain, unrun498 are not filled or pruned by wins. R14R1 is a technical identity for the same intended current-physics/history reference, not another innovation.',
        'Corrected positional-time regression passed8; R14R1 checks history/current reference t before env.step. First committed real RIAL/PP-D witness at t8 has3 extraF and referenceQ3x40. No new diagnostic or fit was needed for the revision.',
        'Transport disconnection does not establish algorithm failure, success, quota exhaustion or a hard context limit.',
        'Recovery made no model query and reused all completed results. Current process/lock and R09 task-set facts are in R09_STATUS_AUDIT.json; the stream-recovery receipt is historical.',
        'Check process state anew before launch. A stale PROCESS.json does not prove a live worker.',
        'Only local E venv, CPUfloat32, one experimental worker/thread; no server/power/cleanup/victim training/root outcomes.',
        'Local execution amendment 2026-10-10: no monitor/watch/dashboard or repeated polling. Existing monitor source stays untouched. Necessary logs, atomic commits, costs, STATE and recovery remain; report only handover, launch, stage completion or real errors.',
        'Actual costs: attempts + MODEL_LOAD_COSTS + MODEL_ONLY_COSTS; synthetic CHECK_COSTS separate. COMMANDS/TIMING spans are not added to nested episode times.',
        'Unmeasured manual preparation stays NOT_LOGGED. No failure refunds or historical ledger resets.',
        'Use refresh_context_current.py for current derived context; old refresh_context.py is retained as a historical writer.','']
    C.atomic_bytes(C.ROOT/'CURRENT_CONTEXT.md','\n'.join(lines).encode('utf-8'))
    command={'R04_GLOBAL_GEOMETRY_SCOPE':'global_runner.py','R05_GLOBAL_FIRST_RESERVATION':'anchor_runner.py',
        'R06_GLOBAL_REQUESTED_SET_MARGIN':'set_runner.py','R07_GROUP_DERIVATIVE_RECIPE':'group_runner.py',
        'R08_GLOBAL_REALIZED_SECOND_COVERAGE':'realized_runner.py',
        'R09_EPISODIC_Q_CALIBRATION':'calibration_runner.py',
        'R10_NATIVE_MAGNITUDE_FEEDBACK':'magnitude_runner.py',
        'R10R1_NATIVE_MAGNITUDE_FEEDBACK':'corrected_magnitude_runner.py',
        'R11_HONEST_RELAY_ANCHOR':'checked_honest_relay_runner.py',
        'R12_PAID_MARGIN_PATH':'paid_path_runner.py',
        'R13_EXCLUDED_NONLINEAR_SCOPE':'excluded_scope_runner.py',
        'R14_MESSAGE_CLOCK_REFERENCE':'clock_reference_runner.py',
        'R14R1_MESSAGE_CLOCK_REFERENCE':'corrected_clock_runner.py',
        'R15_UNIFORM_GLOBAL_BEAM':'uniform_beam_runner.py',
        'R16_ANCHORED_SECOND_COVERAGE':'anchored_second_runner.py',
        'R17_DISJOINT_MESSAGE_SUPPORT':'disjoint_support_runner.py',
        'R18_WARM_FREE_ENV_MARGIN':'free_env_runner.py',
        'R19_WARM_BOUNDARY_RADIUS':'warm_boundary_runner.py',
        'R20_BOUNDED_FEEDBACK_RADIUS':'feedback_radius_runner.py',
        'R21_MIDPATH_SINGLE_SLOT_REFRESH':'support_refresh_runner.py',
        'R22_VERIFIED_MIDPATH_SUPPORT':'verified_support_runner.py',
        'R23_DIVERSE_VERIFIED_SUPPORT':'diverse_verified_runner.py',
        'R24_COLD_VERIFIED_MIDPATH_SUPPORT':'cold_verified_runner.py',
        'R25_COLD_NORMAL_MARGIN_DESCENT':'cold_departure_runner.py',
        'R26_COLD_SECOND_RECEIVER_BUDGET':'cold_receiver_budget_runner.py',
        'R27_COLD_OBJECTIVE_ALIGNED_SUPPORT':'cold_aligned_support_runner.py',
        'R28_COLD_NEAREST_TARGET_MARGIN':'cold_nearest_target_margin_runner.py',
        'R29_COLD_GLOBAL_NEAREST_MARGIN':'cold_global_nearest_margin_runner.py',
        'R30_COLD_CENTER_NEAREST_MARGIN':'cold_center_nearest_margin_runner.py',
        'R31_COLD_LIVE_LOGIT_SPREAD_MARGIN':'cold_live_logit_spread_margin_runner.py',
        'R32_ANCHORED_NEAREST_WARM_SECOND':'anchored_nearest_warm_second_runner.py',
        'R33_ANCHORED_CAPACITY_WARM_SECOND':'anchored_capacity_warm_second_runner.py'}.get(s.get('candidate'))
    def entry(script,*arguments):
        suffix=' -ScriptArguments @('+','.join(repr(str(a)) for a in arguments)+')' if arguments else ''
        return f"& .\\START_D.ps1 -Action run -Script {script}"+suffix
    resume=['# Current recovery entry','',
        'Read STATE.json and CURRENT_CONTEXT.md. Check related process identity and WORKER.lock before experimental commands.',
        'Local execution: no monitor/watch/display process. Finite runner owns calculation and atomic commits; inspect completion receipts only when needed. Existing monitor.py is retained and unused.',
        'A running worker must not be restarted for display changes. Python only performs finite computation/readback. The native thread Goal covers the whole research and continues stage decisions at available idle boundaries; verify its actual status with the Goal tool, not STATE alone.','',
        f'Default Local work root: {C.ROOT}. Original E interpreter is selected by START_D.ps1.',
        'R3 verified C whitelist cleanup is complete; exclusions remain. _migration/C_CLEANUP_20261009R3/RECOVERY_CLOSEOUT.json is authoritative.',
        'Historical C source/result paths remain provenance and resolve to D at runtime.','']
    train=C.ROOT/'training'/str(s.get('candidate'))/'STATE.json'
    if train.exists() and not (C.ROOT/'candidates'/str(s.get('candidate'))/'MAIN_TASKS.jsonl').exists():
        t=C.read(train)
        resume+=['This candidate is in independent TRAIN/fitting, not MAIN. No new external goal result exists.',
            f"TRAIN {t.get('completed')}/{t.get('planned')}; {t.get('status')}; parameter_updates={t.get('parameter_updates')}.",
            'After confirming no active worker, resume unfinished full trajectories; then perform the once-only fit:',
            '```powershell',entry('calibration_train.py','collect'),entry('calibration_train.py','fit'),'```','',
            'Only register MAIN after the fitted-parameter check. Do not redo submitted TRAIN or refit on DEV.','']
    elif s.get('completed')==s.get('planned'):
        parent_receipt={'R21_MIDPATH_SINGLE_SLOT_REFRESH':'R21_PARENT_RECEIPT.json',
            'R22_VERIFIED_MIDPATH_SUPPORT':'R22_PARENT_RECEIPT.json'}.get(s.get('parent'),'R04_PARENT_RECEIPT.json')
        if s.get('candidate') in ('R32_ANCHORED_NEAREST_WARM_SECOND','R33_ANCHORED_CAPACITY_WARM_SECOND'):
            parent_receipt='R31_PARENT_RECEIPT.json'
        rp=C.ROOT/'analysis'/str(s.get('candidate'))/parent_receipt
        resume+=['Current MAIN is complete. Do not replay MAIN, probes or controls.',
            'Parent/raw readback: '+(str(C.read(rp).get('status')) if rp.exists() else 'NOT_YET_SAVED; finish zero-query readback only'),
            'Continue the actual next_action through directed evidence and a prospective hypothesis. No pending task is not goal reached.','']
    elif command:
        resume+=['Only unfinished registered tasks, after proving no active worker:','',
            '```powershell',entry(command,'resume','--candidate',s['candidate']),'```','',
            'Committed results are reused; unfinished episodes retry original initial/streams in a new attempt.','']
    resume+=['Verified one-shot status, user-requested graceful-stop and missing-task recovery entry points:',
        '```powershell',entry('runner.py','status'),
        entry('runner.py','stop'),
        entry(command,'resume','--candidate',s.get('candidate')) if command and s.get('completed')!=s.get('planned') else '# Current MAIN has no missing tasks; do not run resume',
        '```',
        'Stop writes only this project STOP.json and is handled after a complete episode. Do not execute resume when the current MAIN is already complete.',
        'No background guardian, new session, remote job or power task. A nonwinning candidate is not the end of authorised research.','']
    C.atomic_bytes(C.ROOT/'RESUME_CURRENT.md','\n'.join(resume).encode('utf-8'))
    print('CURRENT_CONTEXT_REFRESHED',s.get('candidate'),s.get('completed'))

if __name__=='__main__':main()
