import numpy as np
import pytest

from eventflow.splits import assign_folds, load_manifest, make_manifest, sample_cutoffs


def test_folds_are_balanced_and_deterministic():
    folds = assign_folds(103, 5, seed=1)
    assert np.array_equal(folds, assign_folds(103, 5, seed=1))
    assert np.bincount(folds).max() - np.bincount(folds).min() <= 1


def test_each_sequence_lives_in_one_fold(cfg, table):
    manifest = make_manifest(table, cfg)
    assert manifest.groupby("sequence_id")["fold"].nunique().max() == 1


def test_cutoffs_respect_range_and_weights(table):
    rows = sample_cutoffs(table, table.sequence_ids, 3, 90, 250, np.random.default_rng(0))
    lengths = table.lengths[table.locate(rows["sequence_id"])]
    assert rows["cutoff"].between(90, 250).all()
    assert (rows["cutoff"] < lengths).all()
    assert np.allclose(rows.groupby("sequence_id")["weight"].sum(), 1.0)
    assert not rows.duplicated(["sequence_id", "cutoff"]).any()


def test_target_is_the_event_at_the_cutoff(table):
    rows = sample_cutoffs(table, table.sequence_ids[:5], 2, 1, None, np.random.default_rng(0))
    for sid, cutoff, target in rows[["sequence_id", "cutoff", "target"]].itertuples(index=False):
        start = table.starts[table.locate([sid])[0]]
        assert table.event_codes[start + cutoff] == target


def test_manifest_rejects_mismatched_data(cfg, table, tmp_path):
    manifest = make_manifest(table, cfg)
    manifest.loc[0, "target"] = next(c for c in table.classes if c != manifest.loc[0, "target"])
    path = tmp_path / "bad.csv"
    manifest.to_csv(path, index=False)
    with pytest.raises(ValueError, match="doesn't match"):
        load_manifest({**cfg, "cv": {**cfg["cv"], "manifest_path": str(path)}}, table)
