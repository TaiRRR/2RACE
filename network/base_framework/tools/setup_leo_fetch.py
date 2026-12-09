from __future__ import annotations
import argparse
import datetime
import json
from pathlib import Path
import urllib.parse
import urllib.request
import uuid

COMMIT = "29b9325e3938d620ccd017dc1b475ce704fc6dd9"
REPO = "SatCom-TELMA/MA-DRL_Routing_Simulator"
REQUIRED = ["SimulationRL.py", "Gateways.csv", "inputRL.csv", "README.md", "requirements.txt",
            "Population Map/gpw_v4_population_count_rev11_2020_15_min.tif",
            "pre_trained_NNs/qNetwork_2GTs.h5", "pre_trained_NNs/qTarget_2GTs.h5"]


def request(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "TMC_LOCAL_PILOT_source_retriever"}), timeout=90)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if not (root / ".TMC_NETWORK_PILOT").is_file():
        parser.error("Project marker missing")
    if not args.fetch:
        print(json.dumps({"commit": COMMIT, "required_paths": REQUIRED, "status": "PLAN_ONLY"}, indent=2))
        return 0
    tree_url = "https://api.github.com/repos/" + REPO + "/git/trees/" + COMMIT + "?recursive=1"
    tree_path = root / "tmp/leo_frozen_tree.json"
    if tree_path.is_file():
        tree = json.loads(tree_path.read_text(encoding="utf-8-sig"))
    else:
        with request(tree_url) as response:
            tree = json.load(response)
        tree_path.parent.mkdir(parents=True, exist_ok=True)
        tree_path.write_text(json.dumps(tree, indent=2), encoding="utf-8")
    if tree.get("truncated"):
        raise RuntimeError("Official Git tree is truncated; do not infer missing resources")
    blobs = {entry["path"]: entry for entry in tree["tree"] if entry["type"] == "blob"}
    licenses = [p for p in blobs if Path(p).name.lower().startswith(("license", "copying"))]
    required = REQUIRED + [p for p in licenses if p not in REQUIRED]
    source = root / "vendor/upstream/satellite_routing"
    acquired, errors = {}, []
    for relative in required:
        try:
            entry = blobs[relative]
            url = "https://raw.githubusercontent.com/" + REPO + "/" + COMMIT + "/" + urllib.parse.quote(relative)
            target = source / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if target.stat().st_size != entry["size"]:
                    raise RuntimeError("Existing file has wrong pinned-tree size; preserving it")
            else:
                partial = target.with_name(target.name + ".partial-" + uuid.uuid4().hex[:8])
                with request(url) as response, partial.open("xb") as output:
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        output.write(block)
                if partial.stat().st_size != entry["size"]:
                    raise RuntimeError("Downloaded size differs from official pinned Git tree")
                partial.rename(target)
            acquired[relative] = {"bytes": target.stat().st_size, "url": url, "git_blob_identity": entry["sha"]}
            print("ACQUIRED", relative, target.stat().st_size, flush=True)
        except Exception as exc:
            errors.append({"path": relative, "error": type(exc).__name__ + ": " + str(exc)})
            print("FAILED", relative, str(exc), flush=True)
    record = {"schema": "LEO_PARTIAL_SOURCE_LOCK_V1", "url": "https://github.com/" + REPO + ".git",
              "commit": COMMIT, "relative_path": "vendor/upstream/satellite_routing",
              "fetched_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "transport": "official_pinned_raw_files_after_two_failed_full_archives",
              "repository_complete": False, "required_runtime_files_complete": not errors,
              "git_history_included": False, "official_tree_url": tree_url,
              "files": acquired, "file_sizes": {p: x["bytes"] for p, x in acquired.items()},
              "omitted_paths": sorted(set(blobs) - set(acquired)), "license_paths": licenses,
              "redistribution": "NO_LICENSE_FOUND_EXCLUDE_UPSTREAM_FROM_BUNDLE" if not licenses else "LICENSE_REVIEW_REQUIRED",
              "errors": errors, "assets_and_lfs_verified": False,
              "status": "REQUIRED_NATIVE_FILES_ACQUIRED" if not errors else "PARTIAL_DOWNLOAD"}
    output = root / "provenance/LEO_PARTIAL_SOURCE_LOCK.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"required_files": len(required), "acquired": len(acquired), "errors": errors,
                      "license_files": licenses, "total_bytes": sum(x["bytes"] for x in acquired.values())}))
    return 2 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
