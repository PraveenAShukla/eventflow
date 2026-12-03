import numpy as np
import pandas as pd
import pytest
from helpers import scramble

from eventflow.features import GROUPS, FeatureConfig, event_features


def _columns(features: pd.DataFrame, prefix: str) -> pd.DataFrame:
    return features[[c for c in features.columns if c.startswith(prefix)]]


def test_features_align_with_events(table):
    features = event_features(table, FeatureConfig())
    assert len(features) == len(table.frame)
    assert np.array_equal(features["event_lag0"], table.event_codes)


def test_event_shares_sum_to_one(table):
    features = event_features(table, FeatureConfig())
    for prefix in ("share_all_", "share_last10_", "share_decay5_"):
        assert np.allclose(_columns(features, prefix).sum(axis=1), 1.0, atol=1e-5)


def test_recency_is_zero_for_the_current_event(table):
    features = event_features(table, FeatureConfig())
    since = _columns(features, "events_since_").to_numpy()
    assert np.all(since[np.arange(len(since)), table.event_codes] == 0)


def test_first_event_of_a_sequence_has_no_past(table):
    features = event_features(table, FeatureConfig())
    first = features.iloc[table.starts]
    assert (first["event_lag1"] == -1).all()
    assert first["gap"].isna().all()
    assert (first["prefix_length"] == 1).all()


def test_rows_before_a_cutoff_ignore_later_events(table):
    queries = pd.DataFrame({"sequence_id": table.sequence_ids[:20], "cutoff": np.full(20, 60)})
    before = event_features(table, FeatureConfig())
    scrambled = event_features(scramble(table, queries), FeatureConfig())
    rows = np.concatenate([np.arange(s, s + 60) for s in table.starts[:20]])
    for column in before.columns:
        a, b = before[column].to_numpy()[rows], scrambled[column].to_numpy()[rows]
        if a.dtype == object:
            assert np.array_equal(a, b), column
        else:
            assert np.allclose(a, b, equal_nan=True), column


def test_feature_groups_can_be_selected(table):
    features = event_features(table, FeatureConfig(groups=("timing",)))
    assert "prefix_length" in features.columns
    assert not any(c.startswith("share_") for c in features.columns)
    with pytest.raises(ValueError):
        FeatureConfig.from_params({"groups": ["timing", "unknown"]})
    assert set(GROUPS) == set(FeatureConfig().groups)
