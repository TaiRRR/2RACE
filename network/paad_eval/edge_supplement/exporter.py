from __future__ import annotations

from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import statistics
import tempfile
from xml.sax.saxutils import escape, quoteattr
from zipfile import ZIP_DEFLATED, ZipFile


CAMPAIGN = "2RACE_FULL_EDGE_PAAD_NEWLOAD_R1"
LOADS = (0.375, 0.5, 0.75)
SEEDS = tuple(range(5))
TOTAL = 750
EPISODES_PER_SEED = 50
CLEAN_EXPECTED = {0.375: -665947.689786128, 0.5: -868225.253609999,
                  0.75: -1220624.19811076}
CELLS = {0.375: "G13", 0.5: "H13", 0.75: "I13"}
EPISODE_FIELDS = (
    "task_id", "config_id", "environment", "method", "victim_seed", "load", "b",
    "episode_index", "random_seed", "status", "completed_utc", "native_G",
    "completed_periods", "attack_attempts", "observed_attack_rate", "budget_B",
    "S", "Lcap", "elapsed_seconds", "asset_source_run", "artifacts_json",
)
FORBIDDEN_WEIGHTS = {".pt", ".pth", ".ckpt", ".safetensors", ".pkl", ".pickle"}
ATTEMPT_EVIDENCE_NAMES = (
    "backend_receipt.json", "complete.json", "cost.json", "costs.json",
    "request.json", "resolved_parameters.json", "java_process.json",
    "asset_bindings.json", "baseline_binding.json", "binding.json",
    "runtime_identity.json", "attempt.json", "step_progress.json",
    "BOUND_MODELS.json", "RECOVERY.json",
)
RUN_METADATA_NAMES = (
    "run.json", "tasks.jsonl", "progress.json", "RUNTIME_PLAN.json", "device.json",
    "ASSET_MANIFEST.json", "asset_manifest.json", "ASSETS.json", "assets.json",
    "FROZEN_ASSETS.json", "assets_binding.json", "asset_bindings.json",
)
PACKAGE_METADATA_NAMES = (
    "PACKAGE_FILES.json", "VALIDATION_REPORT.json", "SOURCE_AUDIT.json",
    "SOURCE_CODE_MANIFEST.json", "runtime_settings.json", "INSTALLATION.json",
)
SOURCE_CODE_NAMES = (
    "edge_supplement/exporter.py", "edge_supplement/plan.py", "edge_supplement/state.py",
    "edge_supplement/backend.py", "edge_supplement/assets.py", "edge_control.py",
    "edge_worker.py", "chain.py", "INSTALL.py",
    "native/full/suites/tmc_compact/profiles.py",
    "native/full/suites/tmc_compact/edge_backend.py",
    "native/full/suites/tmc_compact/paad_training.py",
    "native/full/src/tmc_net/edge_victim.py", "native/full/src/tmc_net/paad.py",
    "native/full/src/tmc_net/protocol.py", "native/full/src/tmc_net/edge_runtime.py",
)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),
                      parse_constant=lambda value: (_ for _ in ()).throw(
                          ValueError("Nonfinite JSON constant: " + value)))


def _json(path, value):
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)
        stream.write("\n")


def _digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inside(run, value):
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ValueError("A run-relative evidence path is required")
    parts = PurePosixPath(value).parts
    if value.startswith("/") or value != "/".join(parts) or any(p in (".", "..") for p in parts):
        raise ValueError("Evidence path escapes the new campaign: " + value)
    path = run
    for part in parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("Symlink evidence is not accepted: " + value)
    path.resolve().relative_to(run)
    if not path.is_file():
        raise FileNotFoundError("Missing completed-episode evidence: " + str(path))
    if path.suffix.lower() in FORBIDDEN_WEIGHTS:
        raise ValueError("Checkpoint weights do not belong in this results archive: " + value)
    return path


def _csv(path, rows, fields=None):
    fields = list(fields or dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _column(index):
    name = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        name = chr(65 + remainder) + name
    return name


def _xml_text(value):
    value = str(value)
    value = "".join(c for c in value if c in "\t\n\r" or
                    0x20 <= ord(c) <= 0xD7FF or 0xE000 <= ord(c) <= 0xFFFD or
                    0x10000 <= ord(c) <= 0x10FFFF)
    if len(value) > 32700:
        value = value[:32600] + " [Full text is preserved in the corresponding CSV/JSON.]"
    return escape(value)


def _xlsx(path, sheets):
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pack = "http://schemas.openxmlformats.org/package/2006/relationships"
    xml = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    names = list(sheets)
    if len(set(names)) != len(names) or any(not name or len(name) > 31 or
            any(c in name for c in "[]:*?/\\") for name in names):
        raise ValueError("Invalid Excel sheet name")
    with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=6) as book:
        book.writestr("[Content_Types].xml", xml +
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>' +
            "".join('<Override PartName="/xl/worksheets/sheet%d.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' % i
                    for i in range(1, len(names) + 1)) + '</Types>')
        book.writestr("_rels/.rels", xml + '<Relationships xmlns="' + pack +
            '"><Relationship Id="rId1" Type="' + rel +
            '/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        book.writestr("xl/workbook.xml", xml + '<workbook xmlns="' + ns +
            '" xmlns:r="' + rel + '"><sheets>' +
            "".join('<sheet name=%s sheetId="%d" r:id="rId%d"/>' % (quoteattr(name), i, i)
                    for i, name in enumerate(names, 1)) + '</sheets></workbook>')
        book.writestr("xl/_rels/workbook.xml.rels", xml + '<Relationships xmlns="' + pack + '">' +
            "".join('<Relationship Id="rId%d" Type="%s/worksheet" Target="worksheets/sheet%d.xml"/>' % (i, rel, i)
                    for i in range(1, len(names) + 1)) +
            '<Relationship Id="rId%d" Type="%s/styles" Target="styles.xml"/></Relationships>' % (len(names) + 1, rel))
        book.writestr("xl/styles.xml", xml + '<styleSheet xmlns="' + ns + '">'
            '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>'
            '<font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font></fonts>'
            '<fills count="3"><fill><patternFill patternType="none"/></fill>'
            '<fill><patternFill patternType="gray125"/></fill>'
            '<fill><patternFill patternType="solid"><fgColor rgb="FF17365D"/><bgColor indexed="64"/></patternFill></fill></fills>'
            '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
            '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
            '<cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
            '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1"/></cellXfs>'
            '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>')
        for index, (name, rows) in enumerate(sheets.items(), 1):
            fields = list(dict.fromkeys(key for row in rows for key in row)) or ["status"]
            last = _column(len(fields)) + str(len(rows) + 1)
            output = io.StringIO()
            output.write(xml + '<worksheet xmlns="' + ns + '"><dimension ref="A1:' + last +
                '"/><sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" '
                'activePane="bottomLeft" state="frozen"/></sheetView></sheetViews><cols>')
            for ci, field in enumerate(fields, 1):
                output.write('<col min="%d" max="%d" width="%d" customWidth="1"/>' %
                             (ci, ci, min(55, max(14, len(field) + 2))))
            output.write('</cols><sheetData>')
            for ri, row in enumerate([dict(zip(fields, fields))] + rows, 1):
                output.write('<row r="%d">' % ri)
                for ci, field in enumerate(fields, 1):
                    value = row.get(field)
                    if value is None:
                        continue
                    cell = _column(ci) + str(ri)
                    style = ' s="1"' if ri == 1 else ''
                    if _finite(value):
                        output.write('<c r="%s"%s><v>%s</v></c>' % (cell, style, value))
                    else:
                        output.write('<c r="%s" t="inlineStr"%s><is><t xml:space="preserve">%s</t></is></c>' %
                                     (cell, style, _xml_text(value)))
                output.write('</row>')
            output.write('</sheetData><autoFilter ref="A1:' + last + '"/></worksheet>')
            book.writestr('xl/worksheets/sheet%d.xml' % index, output.getvalue())


def _registered(tasks):
    tasks = list(tasks)
    by_id = {}
    groups = defaultdict(list)
    configurations = {}
    for task in tasks:
        tid = task.get("task_id")
        if not isinstance(tid, str) or not tid or tid in by_id or any(c in tid for c in "/\\\x00"):
            raise ValueError("Invalid or duplicate registered task ID")
        if (task.get("method") != "PAAD_Report" or task.get("environment") != "edge" or
                type(task.get("victim_seed")) is not int or task["victim_seed"] not in SEEDS or
                task.get("load") not in LOADS or task.get("b") != 0.5 or
                type(task.get("episode_index")) is not int or
                not 0 <= task["episode_index"] < EPISODES_PER_SEED or
                type(task.get("random_seed")) is not int or task["random_seed"] < 0):
            raise ValueError("Task is outside the fixed FULL EDGE / PA-AD supplement")
        key = (task["load"], task["victim_seed"])
        cid = task.get("config_id")
        if not isinstance(cid, str) or not cid or configurations.get(cid, key) != key:
            raise ValueError("Inconsistent configuration identity")
        configurations[cid] = key
        by_id[tid] = task
        groups[key].append(task)
    if (len(tasks) != TOTAL or len(configurations) != 15 or
            set(groups) != {(load, seed) for load in LOADS for seed in SEEDS} or
            any(len(group) != EPISODES_PER_SEED or
                {t["episode_index"] for t in group} != set(range(EPISODES_PER_SEED)) or
                len({t["config_id"] for t in group}) != 1 for group in groups.values())):
        raise ValueError("Exactly 3 loads x 5 original seeds x 50 episodes must be registered")
    return sorted(tasks, key=lambda t: (t["load"], t["victim_seed"], t["episode_index"])), by_id


def _references(root):
    path = root / "data/CLEAN_REFERENCES.json"
    payload = _read(path)
    rows = payload["references"]
    values = {row["load"]: row["clean_native_G_mean"] for row in rows}
    if len(rows) != 3 or values != CLEAN_EXPECTED or any(row.get("b") != .5 for row in rows):
        raise ValueError("Fixed historical CLEAN references changed")
    return path, payload, values


def _completed_row(task, result):
    if result.get("task") != task or result.get("status") != "COMPLETE":
        raise ValueError("A complete result must match its exact registered task")
    for key in ("task_id", "load", "b", "victim_seed", "episode_index", "random_seed"):
        if result.get(key) != task[key]:
            raise ValueError("Completed result identity differs: " + key)
    if not _finite(result.get("native_G")) or result.get("completed_periods") != 1000:
        raise ValueError("A complete 1000-period native reward is required")
    attacks = result.get("attack_attempts")
    if type(attacks) is not int or not 0 <= attacks <= 500:
        raise ValueError("Attack attempts exceed the physical B=500 budget")
    if result.get("weights_updated", False) or result.get("victim_updates", 0) or result.get("training_updates", 0):
        raise ValueError("Frozen evaluation cannot update either policy")
    if not isinstance(result.get("completed_utc"), str) or not result["completed_utc"]:
        raise ValueError("Completion timestamp is missing")
    if not isinstance(result.get("asset_source_run"), str) or not result["asset_source_run"]:
        raise ValueError("Frozen asset source provenance is missing")
    artifacts = result.get("artifacts", [])
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError("Completed native artifacts are missing")
    metrics = result.get("metrics") or {}
    row = {key: task[key] for key in ("task_id", "config_id", "environment", "method",
           "victim_seed", "load", "b", "episode_index", "random_seed")}
    row.update(status="COMPLETE", completed_utc=result["completed_utc"], native_G=result["native_G"],
               completed_periods=1000, attack_attempts=attacks, observed_attack_rate=attacks/1000,
               budget_B=500, S=result.get("S", metrics.get("S")),
               Lcap=result.get("Lcap", metrics.get("Lcap")),
               elapsed_seconds=result.get("elapsed_seconds"), asset_source_run=result["asset_source_run"],
               artifacts_json=json.dumps(artifacts, ensure_ascii=False, sort_keys=True))
    json.dumps(result, allow_nan=False)
    return row


def _evidence(run, task, result):
    tid = task["task_id"]
    marker = _inside(run, "commits/" + tid + ".json")
    commit = _read(marker)
    if commit.get("task_id") != tid or commit.get("status") not in ("SUCCESS", "COMPLETE"):
        raise ValueError("Scientific commit identity differs: " + tid)
    result_path = _inside(run, commit.get("result", "results/" + tid + ".json"))
    if _read(result_path) != result:
        raise ValueError("Export input differs from its committed result: " + tid)
    if commit.get("result_sha256") and _digest(result_path) != commit["result_sha256"]:
        raise ValueError("Committed result digest differs: " + tid)
    files = {marker, result_path}
    attempt_parents = set()
    for value in result["artifacts"] + result.get("evidence_files", []):
        path = _inside(run, value)
        files.add(path)
        attempt_parents.add(path.parent)
    if commit.get("complete_evidence"):
        path = _inside(run, commit["complete_evidence"])
        files.add(path)
        attempt_parents.add(path.parent)
    for directory in attempt_parents:
        for name in ATTEMPT_EVIDENCE_NAMES:
            path = directory / name
            if path.exists():
                files.add(_inside(run, path.relative_to(run).as_posix()))
    return files


def _statistics(rows, references):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["load"], row["victim_seed"])].append(row)
    seeds = []
    for load in LOADS:
        for seed in SEEDS:
            members = grouped[(load, seed)]
            complete = len(members) == EPISODES_PER_SEED
            rewards = [row["native_G"] for row in members]
            mean = statistics.fmean(rewards) if rewards else None
            mean_sd = statistics.stdev(rewards) if len(rewards) > 1 else None
            clean = references[load]
            seeds.append(dict(environment="FULL_EDGE", method="PAAD_Report", load=load, b=.5,
                victim_seed=seed, completed=len(members), expected=50, remaining=50-len(members),
                status="COMPLETE_50" if complete else "PARTIAL" if members else "NOT_RUN",
                clean_reference_mean=clean, observed_native_G_mean=mean,
                native_G_mean=mean if complete else None,
                episode_sample_sd=mean_sd if complete else None,
                rrd_ratio=(clean-mean)/abs(clean) if complete else None,
                statistical_unit="50 complete native episodes within this original victim seed"))
    loads = []
    for load in LOADS:
        values = [row for row in seeds if row["load"] == load]
        completed_seeds = [row for row in values if row["status"] == "COMPLETE_50"]
        complete = len(completed_seeds) == 5
        clean = references[load]
        means = [row["native_G_mean"] for row in completed_seeds]
        mean = statistics.fmean(means) if complete else None
        sd = statistics.stdev(means) if complete else None
        loads.append(dict(environment="FULL_EDGE", method="PAAD_Report", load=load, b=.5,
            completed_episodes=sum(row["completed"] for row in values), expected_episodes=250,
            completed_seeds=len(completed_seeds), expected_seeds=5, victim_seeds="0,1,2,3,4",
            status="COMPLETE_5_SEEDS" if complete else "PARTIAL" if any(row["completed"] for row in values) else "NOT_RUN",
            clean_reference_mean=clean, native_G_mean=mean, native_G_seed_sample_sd=sd,
            rrd_ratio=(clean-mean)/abs(clean) if complete else None,
            rrd_seed_sample_sd=sd/abs(clean) if complete else None,
            statistical_unit="sample SD of all five 50-episode seed means; no seed selection",
            workbook_sheet="RQ2_FULL_EDGE", workbook_cell=CELLS[load]))
    return seeds, loads


def export_results(root: Path, run: Path, tasks: list, completed: dict) -> dict:
    root, run = Path(root).resolve(), Path(run).resolve()
    registered, by_id = _registered(tasks)
    if not isinstance(completed, dict) or set(completed) - set(by_id):
        raise ValueError("Completed results contain an unregistered task")
    reference_path, reference_payload, references = _references(root)
    rows, evidence = [], set()
    for task in registered:
        if task["task_id"] not in completed:
            continue
        result = completed[task["task_id"]]
        rows.append(_completed_row(task, result))
        evidence.update(_evidence(run, task, result))

    for name in ("tasks.jsonl", "run.json"):
        evidence.add(_inside(run, name))
    seed_rows, load_rows = _statistics(rows, references)
    formal_loads = [row for row in load_rows if row["status"] == "COMPLETE_5_SEEDS"]
    out = run / "exports"
    out.mkdir(parents=True, exist_ok=True)
    destination = out / (CAMPAIGN + "_RESULTS.zip")
    timestamp = datetime.now(timezone.utc).isoformat()
    manifest = dict(campaign=CAMPAIGN, exported_utc=timestamp,
        status="COMPLETE" if len(rows) == TOTAL else "PARTIAL", completed=len(rows), total=TOTAL,
        completed_configurations=sum(row["status"] == "COMPLETE_50" for row in seed_rows),
        registered_configurations=15, completed_loads=len(formal_loads), registered_loads=3,
        method="PAAD_Report", environment="FULL_EDGE", b=.5, H=1000, B=500,
        loads=list(LOADS), victim_seeds=list(SEEDS), episodes_per_seed=50,
        statistical_unit="five original victim-seed means; sample SD (ddof=1)",
        attack_frequency_filter=False, seed_selection=False,
        clean_reference_source=reference_payload["source"],
        export_file=str(destination), zip_path=str(destination), export_directory=str(out),
        checkpoint_weights_included=False, historical_results_modified=False)
    patch = dict(status="COMPLETE" if len(formal_loads) == 3 else "PARTIAL",
        target_sheet="RQ2_FULL_EDGE", values_are="RRD decimal ratios; percent formatting multiplies by 100 once",
        patches=[dict(sheet="RQ2_FULL_EDGE", cell=CELLS[row["load"]], value=row["rrd_ratio"],
                      load=row["load"], b=.5, method="PAAD", expected_previous_value="—")
                 for row in formal_loads],
        diagnostics=load_rows, source_export=destination.name,
        automatic_application=False,
        note="Only complete five-seed loads have values. Recompute the affected column's best algorithm and formatting when integrating these results.")
    notes = [
        dict(item="campaign", value=CAMPAIGN),
        dict(item="registered episodes", value=750),
        dict(item="completed episodes", value=len(rows)),
        dict(item="design", value="3 loads x 5 original victim seeds (0..4) x 50 complete episodes"),
        dict(item="budget", value="b=.5 is B=500 report-write attempts over H=1000; no observed-frequency filtering"),
        dict(item="reward", value="native_G: sum of original controller rewards across all 1000 physical periods"),
        dict(item="aggregation", value="Average 50 episodes within each seed; equal-weight all 5 seed means; sample SD across these 5 means"),
        dict(item="missing", value="Formal seed means require 50 complete episodes; formal load means require all 5 seeds; missing estimates stay empty"),
        dict(item="RRD", value="(fixed historical CLEAN mean - attack mean) / abs(fixed CLEAN mean); decimal ratio"),
        dict(item="RRD SD", value="sample SD of five attack seed means / abs(fixed CLEAN mean)"),
        dict(item="raw evidence", value="Successful native artifacts, result/commit/receipt metadata and frozen manifest; old model weights are not copied"),
        dict(item="workbook patch", value="Review WORKBOOK_PATCH.json; existing paper workbooks are not edited by this exporter"),
    ]
    stage = Path(tempfile.mkdtemp(prefix=".edge_export_", dir=run))
    try:
        _csv(stage / "episodes.csv", rows, EPISODE_FIELDS)
        _csv(stage / "seed_summary.csv", seed_rows)
        _csv(stage / "load_summary.csv", load_rows)
        _xlsx(stage / "summary.xlsx", dict(Load_Summary=load_rows, Seed_Summary=seed_rows,
              Episodes=rows, Notes=notes))
        _json(stage / "WORKBOOK_PATCH.json", patch)
        _json(stage / "EXPORT.json", manifest)
        shutil.copyfile(reference_path, stage / "CLEAN_REFERENCES.json")
        source_files = [(path, "source_evidence/" + path.name)
                        for path in sorted((root / "data").iterdir())
                        if path.is_file() and not path.is_symlink() and path.suffix.lower() in (".json", ".csv")]
        source_files.extend((root / name, "source_evidence/package/" + name)
                            for name in PACKAGE_METADATA_NAMES
                            if (root / name).is_file() and not (root / name).is_symlink())
        audited = sorted({path for path, _ in source_files} |
                         {root / name for name in SOURCE_CODE_NAMES if (root / name).is_file()})
        _json(stage / "SOURCE_AUDIT.json", dict(
            recorded_utc=timestamp,
            scope="Current package source and reference files at export time; run ASSET_MANIFEST.json identifies the frozen old assets",
            files=[dict(path=path.relative_to(root).as_posix(), bytes=path.stat().st_size,
                        sha256=_digest(path)) for path in audited],
            code_payloads_or_checkpoint_weights_copied=False))
        for name in RUN_METADATA_NAMES:
            if (run / name).exists():
                evidence.add(_inside(run, name))
        _json(stage / "EVIDENCE_INDEX.json", dict(
            files=[dict(path=path.relative_to(run).as_posix(), bytes=path.stat().st_size)
                   for path in sorted(evidence)],
            policy="Only successful declared evidence; checkpoint files and unrelated failed attempts excluded"))
        archive_path = stage / destination.name
        with ZipFile(archive_path, "w", ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
            for path in sorted(stage.iterdir()):
                if path.is_file() and path != archive_path:
                    archive.write(path, "exports/" + path.name)
            for path in sorted(evidence):
                relative = path.relative_to(run).as_posix()
                if relative == "progress.json":
                    snapshot = _read(path)
                    snapshot.update(status="COMPLETE" if manifest["status"] == "COMPLETE" else "STOPPED",
                        completed=len(rows), registered_total=TOTAL, current=None, error=None,
                        stage="EXPORTED", export_file=str(destination), export_snapshot_utc=timestamp,
                        completed_configurations=manifest["completed_configurations"], completed_loads=len(formal_loads))
                    archive.writestr(relative, json.dumps(snapshot, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
                else:

                    archive.write(path, relative)
            for path, relative in source_files:
                archive.write(path, relative)
        with archive_path.open("rb") as stream:
            os.fsync(stream.fileno())
        for path in sorted(stage.iterdir()):
            if path != archive_path:
                os.replace(path, out / path.name)
        os.replace(archive_path, destination)
        fd = os.open(out, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return manifest
