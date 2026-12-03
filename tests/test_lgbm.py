import numpy as np
import pytest
from helpers import check_model, fit_small, some_queries

SMALL = {"train_cutoffs_per_sequence": 3, "num_boost_round": 20, "early_stopping_rounds": 5,
         "params": {"num_leaves": 7, "min_data_in_leaf": 5}}
SPECS = [
    {"type": "lgbm", "params": {**SMALL, "ngram_orders": [2], "ngram_inner_folds": 2}},
    {"type": "lgbm", "params": {**SMALL, "ngram_orders": [],
                                "features": {"groups": ["counts", "recency", "sensors"]}}},
]


@pytest.mark.parametrize("spec", SPECS, ids=str)
def test_lgbm_passes_the_model_checks(spec, table):
    check_model(spec, table)


@pytest.mark.parametrize("spec", SPECS, ids=str)
def test_same_seed_same_predictions(spec, table):
    q = some_queries(table)
    a = fit_small(spec, table, seed=3).predict_proba(table, q)
    assert np.array_equal(a, fit_small(spec, table, seed=3).predict_proba(table, q))


def test_feature_importance_and_columns(table):
    model = fit_small(SPECS[0], table)
    imp = model.diagnostics()["feature_importance"]
    assert len(imp) == len(model.columns)
    assert any(c.startswith("ngram2_") for c in model.columns)
    assert "event_lag0" in model.cat_cols
