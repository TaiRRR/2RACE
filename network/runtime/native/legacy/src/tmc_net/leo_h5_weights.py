from __future__ import annotations

import json


def _text(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="strict")
    if isinstance(value, str):
        return value
    raise ValueError("HDF5 names/configuration must be UTF-8 text")


def _relative_name(value):
    name = _text(value)
    if "\x00" in name or any(part in ("", ".", "..") for part in name.split("/")):
        raise ValueError("Noncanonical relative HDF5 name: " + repr(name))
    return name


def _names(group, attribute):
    raw = group.attrs[attribute]
    if isinstance(raw, (str, bytes)):
        raise ValueError(attribute + " must be an array of names")
    names = [_relative_name(item) for item in raw]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate " + attribute + " in " + group.name)
    return names


def _closed_datasets(root, h5py):
    seen = {root.id}
    datasets = {}

    def visit(group, prefix="", depth=0):
        if depth > 32:
            raise ValueError("Unexpectedly deep HDF5 weight layout")
        for name in group.keys():
            relative = prefix + name
            if not isinstance(group.get(name, getlink=True), h5py.HardLink):
                raise ValueError("External/soft HDF5 link refused: " + relative)
            obj = group[name]
            if obj.id in seen:
                raise ValueError("Aliased/cyclic HDF5 object refused: " + relative)
            seen.add(obj.id)
            if isinstance(obj, h5py.Group):
                visit(obj, relative + "/", depth + 1)
            elif isinstance(obj, h5py.Dataset):
                datasets[relative] = obj
            else:
                raise ValueError("Unexpected HDF5 object: " + relative)

    visit(root)
    return datasets


def inspect_native_weights(model, filename=""):
    import h5py

    label = str(filename or getattr(model, "filename", "<HDF5>"))
    try:
        config = json.loads(_text(model.attrs["model_config"]))
        if not isinstance(config, dict) or config.get("class_name") != "Sequential":
            raise ValueError("Native model must be Sequential")
        layers = config["config"]["layers"]
        if not isinstance(layers, list) or len(layers) not in (3, 4):
            raise ValueError("Native model requires three Dense layers and an optional InputLayer")
        for cfg in (config["config"], layers[0]["config"]):
            for key in ("batch_input_shape", "batch_shape", "build_input_shape"):
                if key in cfg and cfg[key] != [None, 28]:
                    raise ValueError("Native declared input shape must be (None, 28)")
        input_names = []
        if layers[0].get("class_name") == "InputLayer":
            input_names = [_relative_name(layers[0]["config"]["name"])]
            layers = layers[1:]
        if len(layers) != 3:
            raise ValueError("Native model requires exactly three Dense layers")
        dense_names = []
        for layer, units in zip(layers, (32, 32, 4)):
            cfg = layer["config"]
            if (layer.get("class_name") != "Dense"
                    or type(cfg.get("units")) is not int or cfg["units"] != units
                    or cfg.get("use_bias") is not True):
                raise ValueError("Native Dense units/bias/order mismatch")
            dense_names.append(_relative_name(cfg["name"]))
        if len(set(input_names + dense_names)) != len(input_names) + 3:
            raise ValueError("Duplicate model_config layer names")


        all_datasets = _closed_datasets(model, h5py)
        weights = model["model_weights"]
        if not isinstance(weights, h5py.Group):
            raise ValueError("model_weights must be a group")
        declared = _names(weights, "layer_names")
        if (any(name not in dense_names + input_names for name in declared)
                or [name for name in declared if name in dense_names] != dense_names):
            raise ValueError("model_config and HDF5 layer_names do not identify the same ordered Dense layers")
        for name in declared:
            group = weights[name]
            if not isinstance(group, h5py.Group):
                raise ValueError("Declared layer is not an HDF5 group: " + name)
            if name in input_names and _names(group, "weight_names"):
                raise ValueError("InputLayer must not contain weights")

        expected_shapes = (((28, 32), (32,)), ((32, 32), (32,)), ((32, 4), (4,)))
        used = set()
        receipt = []
        for layer, (kernel_shape, bias_shape) in zip(dense_names, expected_shapes):
            group = weights[layer]
            names = _names(group, "weight_names")
            if len(names) != 2:
                raise ValueError("Exactly one kernel and one bias required: " + layer)
            actual = {}
            for name in names:
                leaf = name.rsplit("/", 1)[-1]
                role = {"kernel:0": "kernel", "bias:0": "bias",
                        "kernel": "kernel", "bias": "bias"}.get(leaf)
                if role is None or role in actual:
                    raise ValueError("Ambiguous native kernel/bias declaration: " + layer + "/" + name)
                obj = group[name]
                if not isinstance(obj, h5py.Dataset):
                    raise ValueError("Declared native weight is not a dataset: " + layer + "/" + name)
                expected = kernel_shape if role == "kernel" else bias_shape
                if tuple(obj.shape) != expected:
                    raise ValueError("Native weight shape mismatch: " + obj.name
                                     + " expected " + repr(expected) + " got " + repr(tuple(obj.shape)))
                relative = "model_weights/" + layer + "/" + name
                if relative not in all_datasets or relative in used:
                    raise ValueError("Nonunique native weight path: " + relative)
                used.add(relative)
                actual[role] = obj.name
            if set(actual) != {"kernel", "bias"}:
                raise ValueError("Missing native kernel or bias: " + layer)
            receipt.append(dict(layer=layer, kernel=actual["kernel"], bias=actual["bias"],
                                kernel_shape=list(kernel_shape), bias_shape=list(bias_shape)))
        actual_weights = {name for name in all_datasets if name.startswith("model_weights/")}
        if actual_weights != used:
            raise ValueError("Undeclared/ambiguous model weight datasets: "
                             + repr(sorted(actual_weights.symmetric_difference(used))))
        return dict(layers=receipt, weight_dataset_count=6, model_instances=0)
    except Exception as exc:
        raise ValueError("Native HDF5 weight layout invalid [" + label + "]: " + str(exc)) from exc
