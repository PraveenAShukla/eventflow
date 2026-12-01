import pytest

from eventflow.config import load_config, merge, set_key


def write(path, text):
    path.write_text(text)
    return path


def test_layers_merge_in_order(tmp_path):
    write(tmp_path / "base.yaml", "a: 1\nmodel: {type: x, params: {k: 1, j: 2}}\n")
    exp = write(tmp_path / "exp.yaml", "base: base.yaml\nmodel: {params: {k: 5}}\n")
    cfg = load_config(exp, ["model.params.j=7", "name=hello"])
    assert cfg == {"a": 1, "model": {"type": "x", "params": {"k": 5, "j": 7}}, "name": "hello"}


def test_machine_layer_sits_between_base_and_experiment(tmp_path):
    write(tmp_path / "base.yaml", "output_dir: outputs\ndata: {dir: here}\n")
    exp = write(tmp_path / "e.yaml", "base: base.yaml\noutput_dir: mine\n")
    cfg = load_config(exp, machine="hpc")
    assert cfg["output_dir"] == "mine"  # the experiment file beats the machine file
    assert cfg["data"]["dir"] == "data/raw"  # the machine file beats base.yaml
    with pytest.raises(FileNotFoundError):
        load_config(exp, machine="no_such_machine")


def test_bad_override_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        load_config(write(tmp_path / "e.yaml", "x: 1\n"), ["no_equals_sign"])


def test_merge_does_not_change_inputs():
    a, b = {"x": {"y": 1}}, {"x": {"z": 2}}
    assert merge(a, b) == {"x": {"y": 1, "z": 2}}
    assert a == {"x": {"y": 1}}
    cfg = {}
    set_key(cfg, "model.params.order", 4)
    assert cfg == {"model": {"params": {"order": 4}}}
