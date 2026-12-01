import copy
import os
from pathlib import Path

import yaml

MACHINES_DIR = Path(__file__).resolve().parents[2] / "configs" / "machines"


def load_config(path, overrides=None, machine=None):
    # order: base.yaml -> machine file -> experiment file(s) -> --set overrides
    layers = read_layers(Path(path))
    cfg = layers[0]

    machine = machine or os.environ.get("EVENTFLOW_MACHINE")
    if machine:
        machine_file = MACHINES_DIR / f"{machine}.yaml"
        if not machine_file.exists():
            raise FileNotFoundError(f"no machine config {machine_file}")
        cfg = merge(cfg, read_yaml(machine_file))

    for layer in layers[1:]:
        cfg = merge(cfg, layer)

    for item in overrides or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"override should look like key=value, got {item!r}")
        set_key(cfg, key.strip(), yaml.safe_load(value))
    return cfg


def read_layers(path):
    # follow the `base:` links, returns [base.yaml, ..., the file itself]
    cfg = read_yaml(path)
    parent = cfg.pop("base", None)
    if parent is None:
        return [cfg]
    return read_layers(path.parent / parent) + [cfg]


def read_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f) or {}


def merge(a, b):
    out = copy.deepcopy(a)
    for key, value in b.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def set_key(cfg, dotted, value):
    # set_key(cfg, "model.params.order", 4)
    *parents, last = dotted.split(".")
    node = cfg
    for key in parents:
        node = node.setdefault(key, {})
    node[last] = value
