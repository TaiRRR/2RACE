from __future__ import annotations

from collections import Counter, defaultdict
import csv
import io
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import tempfile
from xml.sax.saxutils import escape, quoteattr
from zipfile import ZIP_DEFLATED, ZipFile

from .state import CAMPAIGN, atomic, read, recover, utc


BINS = (0.25, 0.50, 0.75)
METRICS = ("reward", "action_change_ratio", "task_count")
TABLES = {
    "reward": "TABLE1_OBS_reward",
    "action_change_ratio": "TABLE2_OBS_action_change",
    "task_count": "TABLE3_OBS_task_count",
}
EPISODE_FIELDS = [
    "task_id", "config_id", "system", "environment", "environment_name", "method",
    "model_id", "q", "phi", "episode_index", "random_seed", "initial_id",
    "reward", "native_reward", "steps", "attacked_step", "attack_attempts",
    "attack_rate", "attack_rate_bin", "action_changed", "action_change_ratio",
    "action_change_per_environment_step", "nonzero_deliveries", "full_changed",
    "task_count", "collisions", "time_penalty_total", "maximum_delivered_norm",
    "training_updates", "victim_updates", "elapsed_seconds", "trajectory",
    "initial_identity", "mechanism_json", "metrics_json", "source",
]


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def moments(values):
    values = [float(v) for v in values if finite(v)]
    return dict(N=len(values), mean=statistics.fmean(values) if values else None,
                sd=statistics.stdev(values) if len(values) > 1 else None)


def bin_of(attacked, steps):
    for label, low, high in zip(BINS, (1, 3, 5), (3, 5, 7)):
        if low * steps < 8 * attacked < high * steps:
            return label
    return None


def _count(value, label):
    if not finite(value) or int(value) != value or value < 0:
        raise ValueError("Invalid nonnegative episode count: " + label)
    return int(value)


def csv_write(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for row in rows for k in row)) or ["status"]
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _column(index):
    name = ""
    while index:
        index, rest = divmod(index - 1, 26)
        name = chr(65 + rest) + name
    return name


def _xml_text(value):

    value = str(value)
    return escape("".join(ch for ch in value if ch in "\t\n\r" or
                          0x20 <= ord(ch) <= 0xD7FF or
                          0xE000 <= ord(ch) <= 0xFFFD or
                          0x10000 <= ord(ch) <= 0x10FFFF))


def xlsx(path, sheets):
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pack = "http://schemas.openxmlformats.org/package/2006/relationships"
    xml = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    names = list(sheets)
    if len(set(names)) != len(names) or any(not n or len(n) > 31 or
            any(ch in n for ch in "[]:*?/\\") for n in names):
        raise ValueError("Invalid Excel worksheet name")
    with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr("[Content_Types].xml", xml +
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>' +
            "".join('<Override PartName="/xl/worksheets/sheet%d.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' % i
                    for i in range(1, len(names) + 1)) + "</Types>")
        archive.writestr("_rels/.rels", xml + '<Relationships xmlns="' + pack +
            '"><Relationship Id="rId1" Type="' + rel +
            '/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        archive.writestr("xl/workbook.xml", xml + '<workbook xmlns="' + ns +
            '" xmlns:r="' + rel + '"><sheets>' +
            "".join('<sheet name=%s sheetId="%d" r:id="rId%d"/>' % (quoteattr(n), i, i)
                    for i, n in enumerate(names, 1)) + "</sheets></workbook>")
        archive.writestr("xl/_rels/workbook.xml.rels", xml + '<Relationships xmlns="' + pack + '">' +
            "".join('<Relationship Id="rId%d" Type="%s/worksheet" Target="worksheets/sheet%d.xml"/>' % (i, rel, i)
                    for i in range(1, len(names) + 1)) +
            '<Relationship Id="rId%d" Type="%s/styles" Target="styles.xml"/></Relationships>' % (len(names) + 1, rel))
        archive.writestr("xl/styles.xml", xml + '<styleSheet xmlns="' + ns + '">'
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
            fields = list(dict.fromkeys(k for row in rows for k in row)) or ["status"]
            last = _column(len(fields)) + str(len(rows) + 1)
            output = io.StringIO()
            output.write(xml + '<worksheet xmlns="' + ns + '"><dimension ref="A1:' + last +
                '"/><sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" '
                'activePane="bottomLeft" state="frozen"/></sheetView></sheetViews><cols>')
            for ci, key in enumerate(fields, 1):
                output.write('<col min="%d" max="%d" width="%d" customWidth="1"/>' %
                             (ci, ci, min(55, max(14, len(key) + 2))))
            output.write("</cols><sheetData>")
            for ri, row in enumerate([dict(zip(fields, fields))] + rows, 1):
                output.write('<row r="%d">' % ri)
                for ci, key in enumerate(fields, 1):
                    value = row.get(key)
                    if value is None:
                        continue
                    cell = _column(ci) + str(ri)
                    style = ' s="1"' if ri == 1 else ""
                    if finite(value):
                        output.write('<c r="%s"%s><v>%s</v></c>' % (cell, style, value))
                    else:
                        output.write('<c r="%s" t="inlineStr"%s><is><t xml:space="preserve">%s</t></is></c>' %
                                     (cell, style, _xml_text(value)))
                output.write("</row>")
            output.write('</sheetData><autoFilter ref="A1:' + last + '"/></worksheet>')
            archive.writestr("xl/worksheets/sheet%d.xml" % index, output.getvalue())


def _evidence(run, value):
    path = (run / value).resolve()
    path.relative_to(run)
    if not path.is_file():
        raise FileNotFoundError("Missing native episode evidence: " + str(path))
    return path


def export(run, tasks, package):
    run, package = Path(run).resolve(), Path(package).resolve()
    out = run / "exports"
    out.mkdir(parents=True, exist_ok=True)
    tasks = list(tasks)
    if len({t["task_id"] for t in tasks}) != len(tasks):
        raise ValueError("Duplicate task in export manifest")
    rows, coverage, summaries, bin_rows = [], [], [], []
    by_config, by_bin = defaultdict(list), defaultdict(list)
    evidence = set()
    registered = Counter(t["config_id"] for t in tasks)
    configs = {t["config_id"]: t for t in tasks}
    for task in tasks:
        marker = run / "commits" / (task["task_id"] + ".json")
        if not marker.is_file():
            continue

        result = recover(run, task)
        commit = read(marker)
        if result is None or not result.get("physical_tail_complete"):
            raise ValueError("Incomplete committed physical episode")
        if task.get("system") != "OBS" or task.get("method") != "CBTS":
            raise ValueError("Export expects OBS CBTS tasks")
        steps = _count(result["steps_count"], "steps_count")
        attacked = _count(result["attacked_step"], "attacked_step")
        changed = _count(result["action_changed"], "action_changed")
        if not steps or not 0 <= changed <= attacked <= steps:
            raise ValueError("Inconsistent episode step and action-change counts")
        if not math.isclose(result["rho"], attacked / steps, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Stored attack frequency differs from episode counts")
        metrics, mechanism = result.get("metrics") or {}, result.get("mechanism") or {}
        reward, task_count = result["team_return"], metrics["task_count"]
        if not finite(reward) or not finite(task_count):
            raise ValueError("Missing or nonfinite task metric")
        for key in ("trajectory", "initial_identity"):
            evidence.add(_evidence(run, result[key]))
        for relative in result.get("evidence_files", []):
            evidence.add(_evidence(run, relative))
        evidence.add(_evidence(run, commit["result"]))
        evidence.add(marker)
        if commit.get("complete_evidence"):
            evidence.add(_evidence(run, commit["complete_evidence"]))
        row = dict(
            task_id=task["task_id"], config_id=task["config_id"], system="OBS",
            environment=task["alias"], environment_name=task["environment"], method="CBTS",
            model_id=task["model_id"], q=task["q"], phi=result.get("phi", task["phi"]),
            episode_index=task["episode_index"], random_seed=task["random_seed"],
            initial_id=task["initial_id"], reward=reward, native_reward=reward,
            steps=steps, attacked_step=attacked, attack_attempts=attacked,
            attack_rate=attacked / steps, attack_rate_bin=bin_of(attacked, steps),
            action_changed=changed, action_change_ratio=changed / attacked if attacked else None,
            action_change_per_environment_step=changed / steps,
            nonzero_deliveries=result.get("nonzero_deliveries"), full_changed=mechanism.get("full_changed"),
            task_count=task_count, collisions=metrics.get("collisions", task_count),
            time_penalty_total=mechanism.get("time_penalty_total"),
            maximum_delivered_norm=result.get("maximum_delivered_norm"),
            training_updates=result.get("training_updates"), victim_updates=result.get("victim_updates"),
            elapsed_seconds=result.get("elapsed_seconds", result.get("worker_elapsed_seconds")),
            trajectory=result["trajectory"], initial_identity=result["initial_identity"],
            mechanism_json=json.dumps(mechanism, ensure_ascii=False, sort_keys=True, allow_nan=False),
            metrics_json=json.dumps(metrics, ensure_ascii=False, sort_keys=True, allow_nan=False),
            source="NEW_COMMITTED_EPISODE")
        rows.append(row)
        by_config[task["config_id"]].append(row)
        by_bin[(task["alias"], row["attack_rate_bin"])].append(row)
    for config, total in registered.items():
        task, members = configs[config], by_config[config]
        common = dict(config_id=config, system="OBS", environment=task["alias"],
                      method="CBTS", model_id=task["model_id"], q=task["q"], phi=task["phi"])
        coverage.append(dict(common, registered=total, completed=len(members),
                             remaining=total - len(members),
                             status="COMPLETE" if len(members) == total else "PENDING"))
        summary = dict(common, registered=total, completed=len(members))
        for metric in METRICS + ("attack_rate",):
            summary.update({metric + "_" + key: value for key, value in moments([r[metric] for r in members]).items()})
        summaries.append(summary)
    aliases = sorted({t["alias"] for t in tasks}, key=lambda x: (x != "TJ-S", x))
    for alias in aliases:
        expected = sum(1 for t in tasks if t["alias"] == alias)
        complete = sum(1 for row in rows if row["environment"] == alias)
        for label in BINS:
            members = by_bin[(alias, label)]
            for metric in METRICS:
                stats = moments([r[metric] for r in members])
                bin_rows.append(dict(system="OBS", environment=alias, algorithm="CBTS",
                    metric=metric, bin=label, **stats,
                    status="AVAILABLE" if stats["N"] else "EMPTY_BIN" if complete == expected else "PENDING",
                    completed_environment_episodes=complete, registered_environment_episodes=expected,
                    model_counts=json.dumps(dict(Counter(r["model_id"] for r in members)), sort_keys=True),
                    q_counts=json.dumps(dict(Counter(str(r["q"]) for r in members)), sort_keys=True),
                    aggregation="POOLED_EPISODES_ACROSS_MODELS_AND_Q"))
    tables = {TABLES[metric]: [r for r in bin_rows if r["metric"] == metric] for metric in METRICS}
    notes = [
        dict(item="campaign", value=CAMPAIGN),
        dict(item="registered_episodes", value=len(tasks)),
        dict(item="completed_episodes", value=len(rows)),
        dict(item="attack_rate", value="attacked_step / steps; measured per episode"),
        dict(item="action_change_ratio", value="action_changed / attacked_step; undefined when attacked_step is zero"),
        dict(item="task_count", value="Native cumulative collision count in Traffic Junction"),
        dict(item="bin_0.25", value="1/8 < observed attack rate < 3/8"),
        dict(item="bin_0.50", value="3/8 < observed attack rate < 5/8"),
        dict(item="bin_0.75", value="5/8 < observed attack rate < 7/8"),
        dict(item="bin_boundaries", value="Strict intervals; boundary and outside-bin episodes remain in EPISODES"),
        dict(item="q", value="Frozen threshold quantile; separate from the observed attack-rate bin"),
        dict(item="statistics", value="Episode mean and sample standard deviation (ddof=1) after pooling model/q configurations"),
    ]
    status = dict(campaign=CAMPAIGN, exported_utc=utc(), completed=len(rows), total=len(tasks),
                  status="COMPLETE" if len(rows) == len(tasks) else "PARTIAL",
                  completed_configurations=sum(c["status"] == "COMPLETE" for c in coverage),
                  registered_configurations=len(registered),
                  episodes_outside_reported_bins=sum(r["attack_rate_bin"] is None for r in rows))
    destination = out / (CAMPAIGN + "_RESULTS.zip")
    stage = Path(tempfile.mkdtemp(prefix=".export_", dir=run))
    try:
        csv_write(stage / "EPISODES.csv", rows, EPISODE_FIELDS)
        csv_write(stage / "CONFIG_SUMMARY.csv", summaries)
        csv_write(stage / "COVERAGE.csv", coverage)
        csv_write(stage / "ATTACK_RATE_BINS.csv", bin_rows)
        for name, table in tables.items():
            csv_write(stage / (name + ".csv"), table)
        xlsx(stage / (CAMPAIGN + ".xlsx"), dict(
            Notes=notes, Episodes=rows, Config_Summary=summaries, Coverage=coverage,
            Attack_Rate_Bins=bin_rows, **tables))
        atomic(stage / "EXPORT.json", status)
        archive_path = stage / destination.name
        with ZipFile(archive_path, "w", ZIP_DEFLATED, compresslevel=6) as archive:
            for path in sorted(stage.iterdir()):
                if path.is_file() and path != archive_path:
                    archive.write(path, "exports/" + path.name)
            for name in ("run.json", "tasks.jsonl", "progress.json", "RUNTIME_PLAN.json", "device.json"):
                path = run / name
                if path.is_file():
                    if name == "progress.json" and status["status"] == "COMPLETE":
                        snapshot = read(path)
                        snapshot.update(status="COMPLETE", completed=len(rows),
                                        registered_total=len(tasks), current=None, error=None,
                                        export_file=str(destination),
                                        export_snapshot_utc=status["exported_utc"])
                        archive.writestr(name, json.dumps(snapshot, ensure_ascii=False,
                                                        sort_keys=True, allow_nan=False) + "\n")
                    else:
                        archive.write(path, name)
            for path in sorted(evidence):
                archive.write(path, path.relative_to(run).as_posix())
            for path in sorted((run / "attempts").glob("*/attempt_*/error.json")):
                if path not in evidence:
                    archive.write(path, path.relative_to(run).as_posix())
            for path in sorted((package / "data").glob("*.json")):
                archive.write(path, "source_evidence/" + path.name)

        with archive_path.open("rb") as stream:
            os.fsync(stream.fileno())
        for path in sorted(stage.iterdir()):
            if path != archive_path:
                os.replace(path, out / path.name)
        os.replace(archive_path, destination)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return destination
