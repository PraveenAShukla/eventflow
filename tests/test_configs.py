# every config in configs/ must load, and its model must build with those params
from pathlib import Path

import pytest

from eventflow.config import load_config
from eventflow.models import build_model

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
FILES = sorted(p for p in CONFIGS.rglob("*.yaml") if p.parent.name != "machines" and p.name != "base.yaml")


@pytest.mark.parametrize("path", FILES, ids=[str(p.relative_to(CONFIGS)) for p in FILES])
def test_config_loads_and_model_builds(path):
    cfg = load_config(path)
    assert cfg["name"]
    if "model" in cfg:
        build_model(cfg["model"])
