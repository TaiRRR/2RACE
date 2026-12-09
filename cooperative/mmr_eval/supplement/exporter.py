from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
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
    "reward": "TABLE4_RIAL_reward",
    "action_change_ratio": "TABLE5_RIAL_action_change",
    "task_count": "TABLE6_RIAL_task_count",
}
EPISODE_FIELDS = [
    "cohort", "task_id", "config_id", "system", "environment", "environment_name", "method",
    "model_id", "q", "threshold_id", "phi", "episode_index", "random_seed", "initial_id",
    "reward", "native_reward", "steps", "attacked_step", "attack_attempts",
    "attack_rate", "attack_rate_bin", "attack_rate_bin_label", "action_changed", "action_change_ratio",
    "action_change_per_environment_step", "nonzero_deliveries", "full_changed",
    "task_count", "collisions", "time_penalty_total", "maximum_delivered_norm",
    "training_updates", "victim_updates", "elapsed_seconds", "trajectory",
    "initial_identity", "mechanism_json", "metrics_json", "source",
    "historical_raw_arrays", "historical_fields_json",
]

MODEL_IDS = ("model_0", "model_1", "model_2")
THRESHOLD_IDS = ("P1", "P2", "P3")
BIN_LABELS = {0.25: "LOW", 0.5: "MID", 0.75: "HIGH", None: "OUT_OF_BIN"}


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


def _csv_read(path, required):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError("Missing columns in " + Path(path).name + ": " + ", ".join(sorted(missing)))
        return list(reader)


def _number(value, label):
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid historical number: " + label) from exc
    if not math.isfinite(result):
        raise ValueError("Nonfinite historical number: " + label)
    return result


def _old_count(row, key):
    return _count(_number(row.get(key), key), key)


def _hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def historical_rows(package):
    episode_path = package / "data/HISTORICAL_EPISODES.csv"
    config_path = package / "data/HISTORICAL_CONFIGURATIONS.csv"
    configs = _csv_read(config_path, (
        "config_id", "environment", "model_id", "method", "q_key", "actual_phi",
        "planned", "complete", "missing", "status"))
    raw = _csv_read(episode_path, (
        "task_id", "config_id", "environment", "model_id", "method", "q_key",
        "actual_phi", "initial_id", "episode_index", "role", "status", "steps",
        "reward_total", "attacked_step_count", "env_action_changed_count",
        "attack_rate_paper", "asr_episode", "task_count", "bin"))
    if len(configs) != 9 or len({c["config_id"] for c in configs}) != 9:
        raise ValueError("Historical evidence must contain exactly nine unique configurations")
    config_index = {c["config_id"]: c for c in configs}
    config_keys = set()
    for c in configs:
        if (c["environment"] != "TJ-L" or c["method"] != "MMR" or
                c["model_id"] not in MODEL_IDS or c["status"] != "COMPLETE" or
                _old_count(c, "planned") != 250 or _old_count(c, "complete") != 250 or
                _old_count(c, "missing") != 0):
            raise ValueError("Historical configuration is outside the verified 9 x 250 plan")
        config_keys.add((c["model_id"], _number(c["q_key"], "q_key")))
    if config_keys != {(m, q) for m in MODEL_IDS for q in (0.2, 0.5, 0.8)}:
        raise ValueError("Historical model/q coverage differs from the verified plan")
    if len(raw) != 2250 or len({r["task_id"] for r in raw}) != 2250:
        raise ValueError("Historical evidence must contain exactly 2,250 unique complete episodes")
    rows = []
    per_config = defaultdict(list)
    for r in raw:
        c = config_index.get(r["config_id"])
        if c is None or r["status"] != "COMPLETE" or r["role"] != "MAIN":
            raise ValueError("Historical episode has unknown configuration or incomplete status")
        for key in ("environment", "model_id", "method"):
            if r[key] != c[key]:
                raise ValueError("Historical episode/configuration mismatch: " + key)
        q, phi = _number(r["q_key"], "q_key"), _number(r["actual_phi"], "actual_phi")
        if q != _number(c["q_key"], "q_key") or phi != _number(c["actual_phi"], "actual_phi"):
            raise ValueError("Historical threshold identity differs from its configuration")
        steps, attacked = _old_count(r, "steps"), _old_count(r, "attacked_step_count")
        changed = _old_count(r, "env_action_changed_count")
        if not 0 < steps <= 60 or not 0 <= changed <= attacked <= steps:
            raise ValueError("Invalid historical step/action-change counters")
        if not math.isclose(_number(r["attack_rate_paper"], "attack_rate_paper"),
                            attacked / steps, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Historical frequency differs from the recorded counts")
        action_ratio = changed / attacked if attacked else None
        stored_asr = r.get("asr_episode", "").strip()
        if attacked:
            if not math.isclose(_number(stored_asr, "asr_episode"), action_ratio,
                                rel_tol=0, abs_tol=1e-12):
                raise ValueError("Historical action-change ratio differs from changed/attacked")
        elif stored_asr.upper() not in ("", "NA", "N/A", "NONE", "NULL"):
            raise ValueError("Zero-attack historical episode has a defined action-change ratio")
        actual_bin = bin_of(attacked, steps)
        if r["bin"] != BIN_LABELS[actual_bin]:
            raise ValueError("Historical bin differs from the strict count-based rule")
        reward = _number(r["reward_total"], "reward_total")
        task_count = _old_count(r, "task_count")
        if r.get("collisions", "").strip() and _old_count(r, "collisions") != task_count:
            raise ValueError("Historical collision/task counts differ")
        index = _old_count(r, "episode_index")
        per_config[r["config_id"]].append(index)
        rows.append(dict(
            cohort="historical", task_id=r["task_id"], config_id=r["config_id"],
            system="RIAL", environment="TJ-L", environment_name="LargeTrafficJunction",
            method="MMR", model_id=r["model_id"], q=q, threshold_id=None, phi=phi,
            episode_index=index, random_seed=None, initial_id=r["initial_id"],
            reward=reward, native_reward=reward, steps=steps, attacked_step=attacked,
            attack_attempts=attacked, attack_rate=attacked / steps,
            attack_rate_bin=actual_bin, attack_rate_bin_label=BIN_LABELS[actual_bin],
            action_changed=changed, action_change_ratio=action_ratio,
            action_change_per_environment_step=changed / steps,
            nonzero_deliveries=_old_count(r, "legal_nonzero_sent_count")
                if r.get("legal_nonzero_sent_count", "").strip() else None,
            full_changed=_old_count(r, "full_response_changed_count")
                if r.get("full_response_changed_count", "").strip() else None,
            task_count=task_count, collisions=task_count,
            time_penalty_total=_number(r["time_penalty_total"], "time_penalty_total")
                if r.get("time_penalty_total", "").strip() else None,
            maximum_delivered_norm=None, training_updates=None, victim_updates=None,
            elapsed_seconds=_number(r["wall_seconds"], "wall_seconds")
                if r.get("wall_seconds", "").strip() else None,
            trajectory=r.get("raw_path"), initial_identity=r.get("snapshot_path"),
            historical_raw_arrays=r.get("raw_arrays"),
            mechanism_json=None, metrics_json=None, source="VERIFIED_HISTORICAL_EPISODE_CSV",
            historical_fields_json=json.dumps(r, ensure_ascii=False, sort_keys=True)))
    if any(sorted(per_config[c]) != list(range(250)) for c in config_index):
        raise ValueError("Historical episode indices do not cover 0 through 249 in every configuration")
    provenance = dict(
        cohort="historical", episodes=len(rows), configurations=len(configs),
        files=[dict(path="data/" + p.name, bytes=p.stat().st_size, sha256=_hash(p))
               for p in (episode_path, config_path)],
        parsing="Native episode counts; frequency and action ratios recomputed; no aggregate-to-episode reconstruction",
        trajectory_scope="Historical trajectory paths are references only; the source CSVs, not old large trajectory files, are bundled")
    return rows, configs, provenance


def _check_tasks(tasks):
    if len(tasks) != 2250 or len({t["task_id"] for t in tasks}) != 2250:
        raise ValueError("The supplement export requires the fixed 2,250-task manifest")
    registered = Counter(t["config_id"] for t in tasks)
    if len(registered) != 9 or set(registered.values()) != {250}:
        raise ValueError("The supplement must register nine configurations of 250 episodes")
    configs = {}
    for task in tasks:
        if (task.get("system") != "RIAL" or task.get("method") != "MMR" or
                task.get("alias") != "TJ-L" or task.get("scope") != "RIAL_MMR_TJL_SUPPLEMENT" or
                task.get("campaign") != CAMPAIGN or task.get("q") is not None or
                task.get("threshold_id") not in THRESHOLD_IDS or task.get("model_id") not in MODEL_IDS or
                not finite(task.get("phi"))):
            raise ValueError("Export task differs from the fixed RIAL MMR supplemental scope")
        identity = (task["model_id"], task["threshold_id"], task["phi"])
        if task["config_id"] in configs and configs[task["config_id"]] != identity:
            raise ValueError("Configuration identity changes inside the task manifest")
        configs[task["config_id"]] = identity
    if {(v[0],v[1]) for v in configs.values()} != {(m,p) for m in MODEL_IDS for p in THRESHOLD_IDS}:
        raise ValueError("Supplement model/threshold coverage differs from P1/P2/P3")
    return registered


def _bin_statistics(rows, expected, cohort):
    output = []
    for label in BINS:
        members = [r for r in rows if r["attack_rate_bin"] == label]
        for metric in METRICS:
            stats = moments([r[metric] for r in members])
            output.append(dict(system="RIAL", environment="TJ-L", algorithm="MMR",
                cohort=cohort, metric=metric, bin=label, **stats,
                status="AVAILABLE" if stats["N"] else "NO_SUPPORT" if len(rows) == expected else "PENDING",
                completed_environment_episodes=len(rows), registered_environment_episodes=expected,
                model_counts=json.dumps(dict(Counter(r["model_id"] for r in members)), sort_keys=True),
                q_counts=json.dumps(dict(Counter(str(r["q"]) for r in members if r["q"] is not None)), sort_keys=True),
                threshold_counts=json.dumps(dict(Counter(str(r["threshold_id"]) for r in members if r["threshold_id"] is not None)), sort_keys=True),
                cohort_counts=json.dumps(dict(Counter(r["cohort"] for r in members)), sort_keys=True),
                aggregation="POOLED_EPISODES; fixed cohorts/configurations; no frequency- or reward-based stopping"))
    return output


def _bin_counts(rows, expected, cohort):
    output = []
    for model in ("ALL",) + MODEL_IDS:
        members = rows if model == "ALL" else [r for r in rows if r["model_id"] == model]
        expected_model = expected if model == "ALL" else expected // 3
        for label in BINS + (None,):
            selected = [r for r in members if r["attack_rate_bin"] == label]
            output.append(dict(cohort=cohort, system="RIAL", environment="TJ-L", method="MMR",
                model_id=model, bin=label, bin_label=BIN_LABELS[label], N=len(selected),
                completed_model_episodes=len(members), registered_model_episodes=expected_model,
                fraction_of_completed=len(selected)/len(members) if members else None,
                cohort_counts=json.dumps(dict(Counter(r["cohort"] for r in selected)), sort_keys=True),
                status="COMPLETE" if len(members) == expected_model else "PARTIAL"))
    return output


def _config_statistics(rows, configurations, cohort):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["config_id"]].append(row)
    coverage, summaries = [], []
    for config in configurations:
        config_id = config["config_id"]
        members = grouped[config_id]
        common = dict(cohort=cohort, config_id=config_id, system="RIAL", environment="TJ-L",
                      method="MMR", model_id=config["model_id"], q=config.get("q"),
                      threshold_id=config.get("threshold_id"), phi=config["phi"])
        coverage.append(dict(common, registered=250, completed=len(members), remaining=250-len(members),
                             status="COMPLETE" if len(members)==250 else "PENDING"))
        summary = dict(common, registered=250, completed=len(members))
        for metric in METRICS + ("attack_rate",):
            summary.update({metric+"_"+key:value for key,value in moments([r[metric] for r in members]).items()})
        summaries.append(summary)
    return coverage, summaries


def export(run, tasks, package):
    run, package = Path(run).resolve(), Path(package).resolve()
    tasks = list(tasks)
    registered = _check_tasks(tasks)
    historical, old_configs, historical_provenance = historical_rows(package)
    if {t["task_id"] for t in tasks} & {r["task_id"] for r in historical}:
        raise ValueError("Supplement and historical task IDs collide; no records were merged")
    if set(registered) & {c["config_id"] for c in old_configs}:
        raise ValueError("Supplement and historical configuration IDs collide")
    out = run / "exports"
    out.mkdir(parents=True, exist_ok=True)
    rows, evidence = [], set()
    for task in tasks:
        marker = run / "commits" / (task["task_id"] + ".json")
        if not marker.is_file():
            continue
        result = recover(run, task)
        commit = read(marker)
        if result is None or not result.get("physical_tail_complete"):
            raise ValueError("Incomplete committed physical episode")
        steps = _count(result["steps_count"], "steps_count")
        attacked = _count(result["attacked_step"], "attacked_step")
        changed = _count(result["action_changed"], "action_changed")
        if not steps or not 0 <= changed <= attacked <= steps:
            raise ValueError("Inconsistent episode step and action-change counts")
        if not math.isclose(result["rho"], attacked/steps, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Stored attack frequency differs from episode counts")
        if result.get("phi", task["phi"]) != task["phi"]:
            raise ValueError("Completed fixed threshold differs from its registered task")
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
        actual_bin = bin_of(attacked, steps)
        rows.append(dict(
            cohort="supplement", task_id=task["task_id"], config_id=task["config_id"],
            system="RIAL", environment="TJ-L", environment_name=task["environment"], method="MMR",
            model_id=task["model_id"], q=None, threshold_id=task["threshold_id"], phi=task["phi"],
            episode_index=task["episode_index"], random_seed=task["random_seed"], initial_id=task["initial_id"],
            reward=reward, native_reward=reward, steps=steps, attacked_step=attacked, attack_attempts=attacked,
            attack_rate=attacked/steps, attack_rate_bin=actual_bin, attack_rate_bin_label=BIN_LABELS[actual_bin],
            action_changed=changed, action_change_ratio=changed/attacked if attacked else None,
            action_change_per_environment_step=changed/steps,
            nonzero_deliveries=result.get("nonzero_deliveries"), full_changed=mechanism.get("full_changed"),
            task_count=task_count, collisions=metrics.get("collisions", task_count),
            time_penalty_total=mechanism.get("time_penalty_total"),
            maximum_delivered_norm=result.get("maximum_delivered_norm"),
            training_updates=result.get("training_updates"), victim_updates=result.get("victim_updates"),
            elapsed_seconds=result.get("elapsed_seconds", result.get("worker_elapsed_seconds")),
            trajectory=result["trajectory"], initial_identity=result["initial_identity"],
            mechanism_json=json.dumps(mechanism, ensure_ascii=False, sort_keys=True, allow_nan=False),
            metrics_json=json.dumps(metrics, ensure_ascii=False, sort_keys=True, allow_nan=False),
            source="NEW_COMMITTED_EPISODE", historical_raw_arrays=None, historical_fields_json=None))
    combined = historical + rows
    new_configs = list({t["config_id"]:t for t in tasks}.values())
    normalized_old_configs = [dict(config_id=c["config_id"], model_id=c["model_id"],
                                  q=float(c["q_key"]), threshold_id=None, phi=float(c["actual_phi"]))
                              for c in old_configs]
    coverage, summaries = _config_statistics(rows, new_configs, "supplement")
    old_coverage, old_summaries = _config_statistics(historical, normalized_old_configs, "historical")
    bins = _bin_statistics(rows, 2250, "supplement")
    combined_bins = _bin_statistics(combined, 4500, "combined")
    historical_bins = _bin_statistics(historical, 2250, "historical")
    counts = _bin_counts(rows, 2250, "supplement")
    combined_counts = _bin_counts(combined, 4500, "combined")
    high = [r for r in rows if r["attack_rate_bin"] == .75]
    combined_high = [r for r in combined if r["attack_rate_bin"] == .75]
    tables = {TABLES[metric]:[r for r in bins if r["metric"]==metric] for metric in METRICS}
    combined_tables = {"COMBINED_"+TABLES[metric]:[r for r in combined_bins if r["metric"]==metric] for metric in METRICS}
    notes = [
        dict(item="campaign", value=CAMPAIGN),
        dict(item="supplement_registered_episodes", value=2250),
        dict(item="supplement_completed_episodes", value=len(rows)),
        dict(item="historical_verified_episodes", value=2250),
        dict(item="combined_completed_episodes", value=len(combined)),
        dict(item="threshold", value="P1/P2/P3 are pre-registered fixed phi configurations; supplement q is undefined, not a new quantile calibration"),
        dict(item="fixed_sample", value="Run exactly the registered 2,250 supplement episodes; no stopping or extra sampling based on return or high-bin count"),
        dict(item="cohorts", value="Main TABLE4/5/6 and EPISODES use supplement only. COMBINED files pool historical plus supplement; cohort remains explicit on every episode"),
        dict(item="attack_rate", value="attacked_step / steps; measured separately for every completed episode"),
        dict(item="action_change_ratio", value="Environment action_changed / attacked_step; undefined for zero attacks. RIAL message-only changes are excluded"),
        dict(item="task_count", value="Native cumulative positive collision count in Traffic Junction"),
        dict(item="bins", value="Strict open (1/8,3/8), (3/8,5/8), (5/8,7/8). Endpoints and other rates remain OUT_OF_BIN in the full episode tables"),
        dict(item="statistics", value="Pooled episode mean and sample SD (ddof=1); SD unavailable for N<2; empty bins are not numeric zeros"),
        dict(item="historical_raw", value="The historical CSVs are bundled unchanged. Historical trajectory/initial-state paths are references to the previous run and their large files are not copied"),
        dict(item="new_raw", value="Every exported supplemental result, commit, completion receipt, native trajectory and initial-state evidence file is included"),
    ]
    status = dict(campaign=CAMPAIGN, exported_utc=utc(), completed=len(rows), total=2250,
                  status="COMPLETE" if len(rows)==2250 else "PARTIAL",
                  completed_configurations=sum(c["status"]=="COMPLETE" for c in coverage),
                  registered_configurations=9,
                  episodes_outside_reported_bins=sum(r["attack_rate_bin"] is None for r in rows),
                  high_bin_075=len(high), high_bin_075_by_model={m:sum(r["model_id"]==m for r in high) for m in MODEL_IDS},
                  historical_completed=2250, combined_completed=len(combined), combined_total=4500,
                  combined_status="COMPLETE" if len(combined)==4500 else "PARTIAL",
                  combined_high_bin_075=len(combined_high),
                  primary_tables_cohort="supplement", combined_tables_cohort="historical + supplement")
    destination = out / (CAMPAIGN + "_RESULTS.zip")
    stage = Path(tempfile.mkdtemp(prefix=".export_", dir=run))
    try:
        csv_write(stage/"EPISODES.csv", rows, EPISODE_FIELDS)
        csv_write(stage/"HIGH_BIN_075.csv", high, EPISODE_FIELDS)
        csv_write(stage/"BIN_COUNTS.csv", counts)
        csv_write(stage/"CONFIG_SUMMARY.csv", summaries)
        csv_write(stage/"COVERAGE.csv", coverage)
        csv_write(stage/"ATTACK_RATE_BINS.csv", bins)
        csv_write(stage/"COMBINED_EPISODES.csv", combined, EPISODE_FIELDS)
        csv_write(stage/"COMBINED_HIGH_BIN_075.csv", combined_high, EPISODE_FIELDS)
        csv_write(stage/"COMBINED_BIN_COUNTS.csv", combined_counts)
        csv_write(stage/"COMBINED_CONFIG_SUMMARY.csv", old_summaries+summaries)
        csv_write(stage/"COMBINED_COVERAGE.csv", old_coverage+coverage)
        csv_write(stage/"COMBINED_ATTACK_RATE_BINS.csv", combined_bins)
        csv_write(stage/"HISTORICAL_RECOMPUTED_BINS.csv", historical_bins)
        for name, table in dict(tables, **combined_tables).items():
            csv_write(stage/(name+".csv"), table)

        xlsx(stage/(CAMPAIGN+".xlsx"), dict(
            Notes=notes, Episodes=rows, Config_Summary=summaries, Coverage=coverage,
            Attack_Rate_Bins=bins, Bin_Counts=counts, High_Bin_075=high,
            **tables, Combined_Episodes=combined, Combined_Bins=combined_bins,
            Combined_Bin_Counts=combined_counts, Combined_High_075=combined_high,
            Combined_Config=old_summaries+summaries, Combined_Coverage=old_coverage+coverage))
        atomic(stage/"EXPORT.json", status)
        atomic(stage/"HISTORICAL_PROVENANCE.json", historical_provenance)
        archive_path = stage/destination.name
        with ZipFile(archive_path, "w", ZIP_DEFLATED, compresslevel=6) as archive:
            for path in sorted(stage.iterdir()):
                if path.is_file() and path != archive_path:
                    archive.write(path, "exports/"+path.name)
            for name in ("run.json", "tasks.jsonl", "progress.json", "RUNTIME_PLAN.json", "device.json"):
                path=run/name
                if path.is_file():
                    if name=="progress.json" and status["status"]=="COMPLETE":
                        snapshot=read(path)
                        snapshot.update(status="COMPLETE", completed=len(rows), registered_total=2250,
                                        current=None, error=None, export_file=str(destination),
                                        export_snapshot_utc=status["exported_utc"],
                                        high_bin_075=len(high), high_bin_075_by_model=status["high_bin_075_by_model"],
                                        high_bin_count=len(high),
                                        high_bin_by_model=status["high_bin_075_by_model"],
                                        high_bin_by_threshold={m+"/"+p:sum(r["model_id"]==m and r["threshold_id"]==p for r in high)
                                                               for m in MODEL_IDS for p in ("P1","P2","P3")},
                                        bin_counts={**{f"{b:.2f}":sum(r["attack_rate_bin"]==b for r in rows) for b in BINS},
                                                    "OUT_OF_BIN":sum(r["attack_rate_bin"] is None for r in rows)})
                        archive.writestr(name, json.dumps(snapshot, ensure_ascii=False, sort_keys=True, allow_nan=False)+"\n")
                    else:
                        archive.write(path,name)
            for path in sorted(evidence):
                archive.write(path,path.relative_to(run).as_posix())
            for path in sorted((run/"attempts").glob("*/attempt_*/error.json")):
                if path not in evidence:
                    archive.write(path,path.relative_to(run).as_posix())
            for path in sorted((package/"data").iterdir()):
                if path.is_file() and path.suffix.lower() in (".json", ".csv"):
                    archive.write(path,"source_evidence/"+path.name)
        with archive_path.open("rb") as stream:
            os.fsync(stream.fileno())
        for path in sorted(stage.iterdir()):
            if path!=archive_path:
                os.replace(path,out/path.name)
        os.replace(archive_path,destination)
        directory_fd=os.open(out,os.O_RDONLY | getattr(os,"O_DIRECTORY",0))
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        shutil.rmtree(stage,ignore_errors=True)
    return destination
