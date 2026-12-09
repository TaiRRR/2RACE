from __future__ import annotations

NATIVE_WEIGHT_SHAPES = ((28, 32), (32,), (32, 32), (32,), (32, 4), (4,))
NATIVE_OPTIMIZER_SHAPES = ((),) + NATIVE_WEIGHT_SHAPES + NATIVE_WEIGHT_SHAPES


class OptimizerInvalid(ValueError):
    def __init__(self, code, filename, role, detail):
        self.code, self.filename, self.role = code, str(filename), str(role)
        self.detail = str(detail)
        super().__init__(code + " [file=" + self.filename + " role=" + self.role
                         + "]: " + self.detail)

    def as_dict(self):
        return dict(code=self.code, filename=self.filename, role=self.role,
                    detail=self.detail)


def inspect_native_optimizer(model, *, filename, role, optimizer_arrays,
                             optimizer_iterations=None):
    import h5py
    import numpy as np

    def fail(code, detail):
        raise OptimizerInvalid(code, filename, role, detail)

    def numeric(value, name):
        array = np.asarray(value)
        if array.dtype.kind not in "bifu" or not np.all(np.isfinite(array)):
            fail("H5_OPTIMIZER_NONFINITE", "Nonfinite/non-numeric optimizer data: " + name)
        return array

    try:
        if role not in ("q", "target"):
            fail("H5_OPTIMIZER_ROLE", "Only the native q and target roles are supported")
        if not isinstance(optimizer_arrays, dict) or role not in optimizer_arrays:
            fail("H5_OPTIMIZER_STATE_MISSING", "training_state optimizer_arrays role is missing")
        saved = optimizer_arrays[role]
        if type(saved) is not list:
            fail("H5_OPTIMIZER_STATE_TYPE", "Saved optimizer arrays must be an explicit list")
        if "optimizer_weights" not in model:
            if role == "target" and not saved:
                return dict(status="ABSENT_EMPTY_TARGET", optimizer_state_arrays=0,
                            optimizer_dataset_count=0, optimizer_steps=0,
                            model_instances=0)
            fail("H5_OPTIMIZER_GROUP_MISSING",
                 "optimizer_weights is absent; only an explicit empty target state permits absence")
        if not isinstance(model.get("optimizer_weights", getlink=True), h5py.HardLink):
            fail("H5_OPTIMIZER_LINK", "optimizer_weights must be a local hard-linked group")
        optimizer = model["optimizer_weights"]
        if not isinstance(optimizer, h5py.Group):
            fail("H5_OPTIMIZER_GROUP_TYPE", "optimizer_weights is not a group")
        if not saved:
            fail("H5_OPTIMIZER_EMPTY_GROUP",
                 "An existing optimizer group cannot qualify an empty saved state")
        if len(saved) != len(NATIVE_OPTIMIZER_SHAPES):
            fail("H5_OPTIMIZER_PARTIAL_STATE",
                 "Present legacy Adam state must contain iteration plus all 12 moment arrays (13 total); saved="
                 + str(len(saved)) + ". Partial state does not survive pinned Keras cold reload")
        if "weight_names" not in optimizer.attrs:
            fail("H5_OPTIMIZER_NAMES_MISSING", "optimizer_weights.weight_names is missing")
        raw_names = optimizer.attrs["weight_names"]
        if isinstance(raw_names, (str, bytes)) or getattr(raw_names, "ndim", 1) != 1:
            fail("H5_OPTIMIZER_NAMES_TYPE", "weight_names must be a one-dimensional array of names")
        names = []
        for raw in raw_names:
            name = raw.decode("utf-8", errors="strict") if isinstance(raw, bytes) else raw
            if (not isinstance(name, str) or "\x00" in name
                    or any(part in ("", ".", "..") for part in name.split("/"))):
                fail("H5_OPTIMIZER_NAME", "Noncanonical relative optimizer weight name: " + repr(name))
            names.append(name)
        if len(names) != len(set(names)):
            fail("H5_OPTIMIZER_NAMES_DUPLICATE", "Duplicate optimizer weight names")
        if not names or len(names) != len(saved):
            fail("H5_OPTIMIZER_SLOTS_MISSING", "Missing optimizer slots: declared="
                 + str(len(names)) + " saved=" + str(len(saved)))


        datasets = {}
        seen = {optimizer.id}

        def visit(group, prefix="", depth=0):
            if depth > 32:
                fail("H5_OPTIMIZER_LAYOUT_DEPTH", "Unexpectedly deep optimizer layout")
            for key in group.keys():
                relative = prefix + key
                if not isinstance(group.get(key, getlink=True), h5py.HardLink):
                    fail("H5_OPTIMIZER_LINK", "External/soft optimizer link: " + relative)
                child = group[key]
                if child.id in seen:
                    fail("H5_OPTIMIZER_ALIAS", "Aliased/cyclic optimizer object: " + relative)
                seen.add(child.id)
                if isinstance(child, h5py.Group):
                    visit(child, relative + "/", depth + 1)
                elif isinstance(child, h5py.Dataset):
                    datasets[relative] = child
                else:
                    fail("H5_OPTIMIZER_OBJECT", "Unsupported optimizer object: " + relative)

        visit(optimizer)
        if set(datasets) != set(names):
            fail("H5_OPTIMIZER_DATASET_CLOSURE", "Declared/actual optimizer datasets differ: "
                 + repr(sorted(set(datasets).symmetric_difference(names))))
        for index, (name, expected) in enumerate(zip(names, saved)):
            actual = numeric(datasets[name][()], name)
            expected = numeric(expected, "training_state:" + name)
            if actual.shape != expected.shape:
                fail("H5_OPTIMIZER_SHAPE", "H5/state optimizer shape mismatch: " + name)
            if actual.dtype != expected.dtype:
                fail("H5_OPTIMIZER_DTYPE", "H5/state optimizer dtype mismatch: " + name)
            if not np.array_equal(actual, expected):
                fail("H5_OPTIMIZER_VALUE", "H5/state optimizer mismatch: " + name)
            if tuple(actual.shape) != NATIVE_OPTIMIZER_SHAPES[index]:
                fail("H5_OPTIMIZER_SLOT_SHAPE", "Pinned legacy Adam slot order/shape mismatch: " + name)
            required_dtype = np.dtype("int64" if index == 0 else "float32")
            if actual.dtype != required_dtype:
                fail("H5_OPTIMIZER_NATIVE_DTYPE", "Pinned legacy Adam variable dtype mismatch: " + name)
        if int(np.asarray(saved[0])) < 0:
            fail("H5_OPTIMIZER_ITERATION", "Negative optimizer iteration is not a saved native state")
        if role == "q":
            iteration = np.asarray(saved[0])
            if (type(optimizer_iterations) is not int or optimizer_iterations < 0
                    or iteration.shape != () or iteration.dtype.kind not in "iu"
                    or int(iteration) != optimizer_iterations):
                fail("H5_OPTIMIZER_ITERATION", "Optimizer iteration mismatch with checkpoint identity")
        return dict(status="EXACT_SAVED_OPTIMIZER", optimizer_state_arrays=len(saved),
                    optimizer_dataset_count=len(datasets), optimizer_steps=0,
                    model_instances=0)
    except OptimizerInvalid:
        raise
    except Exception as exc:
        raise OptimizerInvalid("H5_OPTIMIZER_LAYOUT_INVALID", filename, role,
                               type(exc).__name__ + ": " + str(exc)) from exc
