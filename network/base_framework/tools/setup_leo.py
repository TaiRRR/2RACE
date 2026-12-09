from __future__ import annotations

import argparse
import json
from pathlib import Path

ASSETS = {
    "source": "SimulationRL.py",
    "gateways": "Gateways.csv",
    "population": "Population Map/gpw_v4_population_count_rev11_2020_15_min.tif",
    "q_network": "pre_trained_NNs/qNetwork_2GTs.h5",
    "q_target": "pre_trained_NNs/qTarget_2GTs.h5",
}


def inventory(root):
    source = root / "vendor/upstream/satellite_routing"
    lock_path = root / "provenance/UPSTREAM_LOCK.json"
    locks = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.exists() else {}
    locked = locks.get("repos", {}).get("satellite_routing")
    assets = {}
    for name, rel in ASSETS.items():
        path = source / rel
        item = {"path": rel, "present": path.is_file(), "bytes": path.stat().st_size if path.is_file() else None}
        if path.is_file():
            with path.open("rb") as stream:
                head = stream.read(128)
            item["lfs_pointer"] = head.startswith(b"version https://git-lfs.github.com/spec")
            item["nonempty"] = bool(path.stat().st_size)
            if name == "population":
                item["tiff_magic"] = head[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")
            if name.startswith("q_"):
                item["hdf5_magic"] = head.startswith(b"\x89HDF\r\n\x1a\n")
        assets[name] = item
    licenses = sorted(p.name for p in source.glob("*") if p.name.lower().startswith(("license", "copying"))) if source.exists() else []
    ready = bool(locked) and all(a.get("present") and a.get("nonempty") and not a.get("lfs_pointer") for a in assets.values())
    summary_lock = {k: locked[k] for k in ("commit", "url", "relative_path", "transport", "repository_complete", "required_runtime_files_complete") if k in locked} if locked else None
    return {"schema": "LEO_ASSET_INVENTORY_V1", "source_lock": summary_lock,
            "full_source_lock": "provenance/UPSTREAM_LOCK.json",
            "source_and_assets_present": ready, "assets": assets, "license_files": licenses,
            "redistribution_status": "REVIEW_LICENSE" if licenses else "NO_LICENSE_FOUND_DO_NOT_BUNDLE_UPSTREAM",
            "execution_status": "NOT_EXECUTED_BY_INVENTORY",
            "population_author_source": "https://sedac.ciesin.columbia.edu/data/collection/gpw-v4/sets/browse",
            "missing_action": "Obtain exact author-provided TIFF or weights; never synthesize substitute data."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    result = inventory(a.root.resolve())
    text = json.dumps(result, indent=2)
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if result["source_and_assets_present"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
