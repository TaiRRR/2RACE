from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import subprocess
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SPECS = {
    "jdk": {"url": "https://aka.ms/download-jdk/microsoft-jdk-17-windows-x64.zip", "filename": "microsoft-jdk-17-windows-x64.zip", "license": "GPLv2 with Classpath Exception; inspect extracted legal directory"},
    "maven": {"url": "https://repo.maven.apache.org/maven2/org/apache/maven/apache-maven/3.8.8/apache-maven-3.8.8-bin.zip", "filename": "apache-maven-3.8.8-central-bin.zip", "license": "Apache-2.0; inspect extracted LICENSE/NOTICE"},
}


def safe_extract(archive: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    resolved = target.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            destination = (target / member.filename).resolve()
            if not destination.is_relative_to(resolved):
                raise ValueError(f"ZIP path escapes project target: {member.filename}")
        zf.extractall(target)


def runtime_paths() -> tuple[Path | None, Path | None]:
    base = ROOT / "tools" / "edge_runtime"
    java = next(base.glob("*/bin/java.exe"), None)
    maven = next(base.glob("apache-maven-3.8.8/bin/mvn.cmd"), None)
    return java, maven


def child_environment() -> dict[str, str]:
    java, maven = runtime_paths()
    env = os.environ.copy()
    if java:
        env["JAVA_HOME"] = str(java.parent.parent)
        env["PATH"] = str(java.parent) + os.pathsep + env.get("PATH", "")
    if maven:
        env["PATH"] = str(maven.parent) + os.pathsep + env.get("PATH", "")
    cache = ROOT / ".cache" / "maven"
    cache.mkdir(parents=True, exist_ok=True)
    env["MAVEN_OPTS"] = f"-Dmaven.repo.local={cache} -Xmx512m -XX:ActiveProcessorCount=1"
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    env["TEMP"] = env["TMP"] = str(ROOT / "tmp")
    return env


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    cache = ROOT / ".cache" / "edge_downloads"
    cache.mkdir(parents=True, exist_ok=True)
    target = ROOT / "tools" / "edge_runtime"
    receipt = {"project": "TMC_NETWORK_PILOT", "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "resources": {}, "global_changes": False}
    for key, spec in SPECS.items():
        archive = cache / spec["filename"]
        row = dict(spec)
        try:
            if not zipfile.is_zipfile(archive):
                if not args.fetch:
                    raise FileNotFoundError(f"Complete archive unavailable: {archive}")
                if archive.exists():
                    partial = archive.with_name(archive.name + ".partial-" + dt.datetime.now().strftime("%Y%m%d%H%M%S"))
                    archive.rename(partial)
                    row["retained_partial"] = str(partial.relative_to(ROOT))
                with urllib.request.urlopen(spec["url"], timeout=60) as response, archive.open("wb") as out:
                    row["resolved_url"] = response.url
                    shutil.copyfileobj(response, out)
            safe_extract(archive, target)
            row.update(status="ACQUIRED", bytes=archive.stat().st_size)
        except Exception as exc:
            row.update(status="UNAVAILABLE", error=f"{type(exc).__name__}: {exc}")
        receipt["resources"][key] = row
    java, maven = runtime_paths()
    env = child_environment()
    for name, command in (("java", [str(java), "-version"] if java else []), ("maven", [str(maven), "-version"] if maven else [])):
        if command:
            result = subprocess.run(command, env=env, cwd=ROOT, text=True, capture_output=True, timeout=60)
            receipt[name] = {"exit_code": result.returncode, "output": result.stdout + result.stderr, "path": command[0]}
    dest = ROOT / "provenance" / "EDGE_RUNTIME.json"
    dest.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0 if java and maven else 2


if __name__ == "__main__":
    raise SystemExit(main())
