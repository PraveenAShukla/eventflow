# shared fixtures: a small slice of the course data (150 train sequences, 40 test ones)
# and a config pointing at it. tests are skipped if data/raw/ is missing.

from pathlib import Path

import pytest

from eventflow.config import load_config
from eventflow.data import data_path, load_train, read_csv
from eventflow.splits import make_manifest, save_manifest

REPO = Path(__file__).resolve().parents[1]
N_TRAIN = 150
N_TEST = 40


@pytest.fixture(scope="session")
def cfg(tmp_path_factory):
    full = load_config(REPO / "configs" / "base.yaml",
                       [f"data.dir={REPO / 'data' / 'raw'}", f"data.cache_dir={REPO / 'data' / 'cache'}"])
    if not data_path(full, "train_file").exists():
        pytest.skip("course data not found in data/raw/")

    root = tmp_path_factory.mktemp("eventflow")
    (root / "data").mkdir()
    id_col = full["schema"]["sequence"]
    for key, n in [("train_file", N_TRAIN), ("test_file", N_TEST), ("test_labels_file", N_TEST)]:
        frame = read_csv(full, data_path(full, key))
        keep = frame[id_col].drop_duplicates().iloc[:n]
        frame[frame[id_col].isin(keep)].to_csv(root / "data" / full["data"][key], index=False)

    cfg = load_config(REPO / "configs" / "base.yaml",
                      [f"data.dir={root / 'data'}", "data.cache_dir=null",
                       f"cv.manifest_path={root / 'manifest.csv'}",
                       f"output_dir={root / 'outputs'}"])
    cfg["name"] = "test"
    cfg["model"] = {"type": "transition"}
    save_manifest(make_manifest(load_train(cfg), cfg), root / "manifest.csv")
    return cfg


@pytest.fixture(scope="session")
def table(cfg):
    return load_train(cfg)
