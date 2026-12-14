import numpy as np
import pytest
from helpers import check_model, fit_small, some_queries

pytest.importorskip("catboost")

SPEC = {"type": "catboost", "params": {
    "train_cutoffs_per_sequence": 3, "iterations": 20, "early_stopping_rounds": 5,
    "ngram_orders": [2], "ngram_inner_folds": 2, "params": {"depth": 3}}}


def test_catboost_passes_the_model_checks(table):
    model = check_model(SPEC, table)
    imp = model.diagnostics()["feature_importance"]
    assert len(imp) == len(model.columns)


def test_same_seed_same_predictions(table):
    q = some_queries(table)
    a = fit_small(SPEC, table, seed=3).predict_proba(table, q)
    assert np.allclose(a, fit_small(SPEC, table, seed=3).predict_proba(table, q))
