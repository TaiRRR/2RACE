import argparse
import base64
import json
import os
from pathlib import Path
import uuid

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "vendor/upstream/satellite_routing/pre_trained_NNs"


def check_base_lock(commit):
    lock = json.loads((ROOT / "provenance/UPSTREAM_LOCK.json").read_text(encoding="utf-8"))
    record = lock["repos"]["satellite_routing"]
    if record["commit"] != commit:
        raise RuntimeError("Portable delta base commit differs from UPSTREAM_LOCK")
    partial = json.loads((ROOT / "provenance/LEO_PARTIAL_SOURCE_LOCK.json").read_text(encoding="utf-8"))
    if partial["commit"] != commit or not partial.get("required_runtime_files_complete"):
        raise RuntimeError("Required pinned satellite base acquisition not complete")
    for name in ("qNetwork_2GTs.h5", "qTarget_2GTs.h5"):
        expected = partial["file_sizes"]["pre_trained_NNs/" + name]
        if not (BASE / name).is_file() or (BASE / name).stat().st_size != expected:
            raise RuntimeError("Pinned satellite base H5 missing or wrong byte size")


def encode(value):
    import numpy as np
    if isinstance(value, bytes):
        return {"bytes_base64": base64.b64encode(value).decode("ascii")}
    if isinstance(value, np.ndarray):
        return {"ndarray": [encode(x) for x in value.tolist()], "dtype": value.dtype.str}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [encode(x) for x in value]
    return value


def decode(value):
    import h5py
    import numpy as np
    if isinstance(value, dict) and "bytes_base64" in value:
        return base64.b64decode(value["bytes_base64"])
    if isinstance(value, dict) and "ndarray" in value:
        items = [decode(x) for x in value["ndarray"]]
        if value["dtype"] == "|O" and all(isinstance(x, str) for x in items):
            return np.asarray(items, dtype=h5py.string_dtype("utf-8"))
        return np.asarray(items, dtype=value["dtype"])
    if isinstance(value, list):
        return [decode(x) for x in value]
    return value


def h5_inventory(path):
    import h5py
    import numpy as np
    arrays, groups = {}, {}
    with h5py.File(path, "r") as stream:
        groups[""] = {key: encode(value) for key, value in stream.attrs.items()}
        def visit(name, obj):
            attrs = {key: encode(value) for key, value in obj.attrs.items()}
            if isinstance(obj, h5py.Dataset):
                arrays[name] = np.asarray(obj)
                if attrs:
                    raise RuntimeError("Unexpected dataset attributes: " + name)
            else:
                groups[name] = attrs
        stream.visititems(visit)
    return arrays, groups


def prepare(checkpoint, payload):
    import numpy as np
    if payload.exists():
        raise FileExistsError("Immutable payload already exists: " + str(payload))
    payload.mkdir(parents=True)
    bases = {kind: h5_inventory(BASE / filename)[0] for kind, filename in
             (("q", "qNetwork_2GTs.h5"), ("target", "qTarget_2GTs.h5"))}
    manifest = {"schema": "LEO_ARRAY_XOR_DELTA_V1", "base_commit": "29b9325e3938d620ccd017dc1b475ce704fc6dd9",
                "source_checkpoint": str(checkpoint.relative_to(ROOT)).replace("\\", "/"),
                "base_files": {"q": "qNetwork_2GTs.h5", "target": "qTarget_2GTs.h5"},
                "license_permission_claim": False, "files": []}
    check_base_lock(manifest["base_commit"])
    deltas, unchanged, changed = {}, 0, 0
    for path in sorted(checkpoint.glob("*.h5")):
        kind = "target" if path.name.endswith("_target.h5") else "q"
        current, groups = h5_inventory(path)
        base = bases[kind]
        entry = {"file": path.name, "kind": kind, "groups": groups, "datasets": []}
        for name, value in current.items():
            identical = next((key for key, original in base.items() if original.dtype == value.dtype
                              and original.shape == value.shape and np.array_equal(original, value)), None)
            same_path = name if name in base and base[name].shape == value.shape and base[name].dtype == value.dtype else None
            reference = identical if identical is not None else same_path
            original = base[reference] if reference is not None else np.zeros_like(value)
            xor = np.bitwise_xor(np.ascontiguousarray(value).view(np.uint8).reshape(-1),
                                 np.ascontiguousarray(original).view(np.uint8).reshape(-1))
            delta_key = None
            if np.any(xor):
                delta_key = "delta_" + str(len(deltas))
                deltas[delta_key] = xor
                changed += 1
            else:
                unchanged += 1
            entry["datasets"].append({"name": name, "dtype": value.dtype.str, "shape": list(value.shape),
                                       "base_dataset": reference, "zero_reference": reference is None,
                                       "xor_delta": delta_key})
        manifest["files"].append(entry)
    assert len(manifest["files"]) == 280
    manifest.update({"source_identical_or_zero_arrays_omitted": unchanged, "changed_arrays": changed,
                     "payload_arrays": len(deltas)})
    add_sample_metadata(manifest)
    np.savez_compressed(payload / "changed_array_xor_deltas.npz", **deltas)
    (payload / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def reconstruct(payload, destination):
    import h5py
    import numpy as np
    manifest = json.loads((payload / "manifest.json").read_text(encoding="utf-8"))
    check_base_lock(manifest["base_commit"])
    destination = Path(destination).resolve()
    if not destination.is_relative_to(ROOT.resolve()):
        raise ValueError("Checkpoint reconstruction must stay inside this independent project")
    names = {entry["file"] for entry in manifest["files"]}
    if len(names) != len(manifest["files"]) or any(Path(name).name != name for name in names):
        raise ValueError("Manifest requires distinct plain checkpoint filenames")
    if not destination.is_dir():
        destination.mkdir(parents=True)
    if {path.name for path in destination.glob("*.h5")} - names:
        raise FileExistsError("Unexpected H5 files in checkpoint destination")
    bases = {kind: h5_inventory(BASE / name)[0] for kind, name in manifest["base_files"].items()}
    pending = []
    with np.load(payload / "changed_array_xor_deltas.npz", allow_pickle=False) as deltas:
        for entry in manifest["files"]:
            arrays = {}
            for dataset in entry["datasets"]:
                dtype, shape = np.dtype(dataset["dtype"]), tuple(dataset["shape"])
                reference = dataset["base_dataset"]
                original = bases[entry["kind"]][reference] if reference is not None else np.zeros(shape, dtype=dtype)
                if original.dtype != dtype or original.shape != shape:
                    raise RuntimeError("Pinned base array shape/dtype mismatch")
                raw = np.ascontiguousarray(original).view(np.uint8).reshape(-1).copy()
                if dataset["xor_delta"]:
                    raw ^= deltas[dataset["xor_delta"]]
                arrays[dataset["name"]] = raw.view(dtype).reshape(shape)
            path = destination / entry["file"]
            if path.exists():
                current, groups = h5_inventory(path)
                if (groups != entry["groups"] or current.keys() != arrays.keys()
                        or any(current[key].dtype != value.dtype or current[key].shape != value.shape
                               or current[key].tobytes() != value.tobytes() for key, value in arrays.items())):
                    raise FileExistsError("Existing checkpoint differs from pinned base plus local delta: " + path.name)
            else:
                pending.append((entry, arrays))


    for entry, arrays in pending:
        path = destination / entry["file"]
        temporary = destination / (entry["file"] + "." + uuid.uuid4().hex + ".partial")
        with h5py.File(temporary, "x") as stream:
            for name, attrs in entry["groups"].items():
                group = stream if not name else stream.require_group(name)
                for key, value in attrs.items():
                    group.attrs[key] = decode(value)
            for name, value in arrays.items():
                stream.create_dataset(name, data=value)
            stream.flush()
        if path.exists():
            raise FileExistsError("Destination appeared during reconstruction; refusing overwrite: " + path.name)
        temporary.rename(path)
    return manifest


def add_sample_metadata(manifest):
    receipt = json.loads((ROOT / "provenance/LEO_NEW_VICTIM_RELOAD.json").read_text(encoding="utf-8"))
    probes = {value["file"]: value["numeric_probe_Q"] for value in receipt["model_checks"]}
    changed = [entry["file"] for entry in manifest["files"] if any(item["xor_delta"] for item in entry["datasets"])]
    selected = sorted(set(changed + [manifest["files"][0]["file"], next(entry["file"] for entry in manifest["files"] if entry["kind"] == "target")]))
    manifest["sample_validation"] = {"input": [0., 1., 2., 3., .5, -.5] * 4 + [4.5, 9., .2, -.3],
        "models": {name: probes[name] for name in selected}, "rtol": 2e-5, "atol": 2e-5,
        "scope": "cross-platform native TF forward sanity check; Windows full-array reconstruction was bit-exact"}


def check_samples(manifest, destination):
    import numpy as np
    import tensorflow as tf
    check = manifest["sample_validation"]
    x = tf.convert_to_tensor(np.asarray([check["input"]], dtype=np.float32))
    values = []
    for name, expected in check["models"].items():
        model = tf.keras.models.load_model(destination / name)
        actual = model(x, training=False).numpy().reshape(-1)
        if not np.allclose(actual, expected, rtol=check["rtol"], atol=check["atol"]):
            raise RuntimeError("Reconstructed native Q differs from frozen local reference: " + name)
        values.append({"model": name, "max_absolute_error": float(np.max(np.abs(actual - expected)))})
        tf.keras.backend.clear_session()
    (destination / "portable_reconstruction_check.json").write_text(json.dumps({"status": "PASS", "checks": values,
        "base_commit_checked": manifest["base_commit"], "scope": check["scope"]}, indent=2), encoding="utf-8")
    return values


def verify(checkpoint, rebuilt):
    import numpy as np
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    prior = json.loads((ROOT / "provenance/LEO_NEW_VICTIM_RELOAD.json").read_text(encoding="utf-8"))
    prior_q = {item["file"]: item["numeric_probe_Q"] for item in prior["model_checks"]}
    probe = np.asarray([[0., 1., 2., 3., .5, -.5] * 4 + [4.5, 9., .2, -.3]], dtype=np.float32)
    count, datasets = 0, 0
    for path in sorted(checkpoint.glob("*.h5")):
        original, _ = h5_inventory(path)
        restored, _ = h5_inventory(rebuilt / path.name)
        assert original.keys() == restored.keys()
        for name, value in original.items():
            assert value.dtype == restored[name].dtype and value.shape == restored[name].shape
            assert value.tobytes() == restored[name].tobytes(), (path.name, name)
            datasets += 1
        native = tf.keras.models.load_model(rebuilt / path.name)
        q = native(tf.convert_to_tensor(probe), training=False).numpy().reshape(-1)
        assert np.array_equal(q, np.asarray(prior_q[path.name], dtype=np.float32))


        import h5py
        with h5py.File(rebuilt / path.name, "r") as stream:
            if "optimizer_weights" in stream:
                group = stream["optimizer_weights"]
                expected = [np.asarray(group[name.decode() if isinstance(name, bytes) else name]) for name in group.attrs["weight_names"]]
                actual = [value.numpy() for value in native.optimizer.variables()]
                assert len(expected) == len(actual)
                assert all(np.array_equal(a, b) for a, b in zip(expected, actual))
        count += 1
        tf.keras.backend.clear_session()
    return {"native_H5_models_verified": count, "bit_exact_datasets": datasets,
            "native_forward_equal": True, "native_optimizer_restored_equal": True}


def main():
    os.environ.update({"CUDA_VISIBLE_DEVICES":"-1", "TF_CPP_MIN_LOG_LEVEL":"2", "TF_NUM_INTRAOP_THREADS":"1",
                       "TF_NUM_INTEROP_THREADS":"1", "OMP_NUM_THREADS":"1", "OPENBLAS_NUM_THREADS":"1", "MKL_NUM_THREADS":"1",
                       "KERAS_HOME":str(ROOT / ".cache/keras/leo"), "MPLCONFIGDIR":str(ROOT / ".cache/matplotlib/leo"),
                       "TEMP":str(ROOT / "tmp"), "TMP":str(ROOT / "tmp")})
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare-verify", "reconstruct"])
    parser.add_argument("--payload", type=Path, default=Path("runs/pilot/checkpoints/leo/portable_delta"))
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    payload = args.payload if args.payload.is_absolute() else ROOT / args.payload
    if args.action == "reconstruct":
        manifest = json.loads((payload / "manifest.json").read_text(encoding="utf-8"))
        destination = args.destination or Path(manifest["source_checkpoint"])
        if not destination.is_absolute():
            destination = ROOT / destination
        manifest = reconstruct(payload, destination)
        checks = check_samples(manifest, destination)
        print(json.dumps({"status":"RECONSTRUCTED_FROM_PINNED_BASE", "checkpoint":str(destination), "native_Q_sample_checks":checks}))
        return
    pointer = json.loads((ROOT / "runs/pilot/leo_victim_checkpoint.json").read_text(encoding="utf-8"))
    checkpoint = Path(pointer["checkpoint"])
    if not checkpoint.is_absolute():
        checkpoint = ROOT / checkpoint
    manifest = prepare(checkpoint, payload)
    rebuilt = ROOT / "tmp/leo_portable_delta_reconstruction"
    reconstruct(payload, rebuilt)
    check = verify(checkpoint, rebuilt)
    receipt = {"status":"VERIFIED_DELTA_RECONSTRUCTION", "source_checkpoint":str(checkpoint.relative_to(ROOT)).replace("\\", "/"),
               "payload_directory":str(payload.relative_to(ROOT)).replace("\\", "/"),
               "files":["manifest.json", "changed_array_xor_deltas.npz"],
               "reconstruction_command":".venvs/leo/bin/python tools/portable_leo_checkpoint.py reconstruct",
               "exact_model_arrays":True,"exact_optimizer_arrays":True,"author_identical_arrays_omitted":True,
               "license_permission_claim":False,"array_encoding":"bytewise XOR against fetched pinned base; identical/zero arrays use references only",
               "source_identical_or_zero_arrays_omitted":manifest["source_identical_or_zero_arrays_omitted"],
               "changed_arrays":manifest["changed_arrays"],**check}
    (ROOT / "provenance/LEO_PORTABLE_CHECKPOINT.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
