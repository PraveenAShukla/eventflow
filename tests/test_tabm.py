import numpy as np
import pandas as pd
import torch
from helpers import check_model, fit_small, some_queries

from eventflow.models.tabm import EnsembleLinear, TabularScaler

SPEC = {"type": "tabm", "params": {
    "train_cutoffs_per_sequence": 3, "ngram_orders": [2], "ngram_inner_folds": 2,
    "k": 4, "n_blocks": 2, "d_block": 16, "epochs": 2, "batch_size": 64, "device": "cpu"}}


def test_tabm_passes_the_model_checks(table):
    model = check_model(SPEC, table)
    assert len(model.diagnostics()["training_history"]) == 2


def test_same_seed_same_predictions(table):
    q = some_queries(table)
    a = fit_small(SPEC, table, seed=3).predict_proba(table, q)
    assert np.allclose(a, fit_small(SPEC, table, seed=3).predict_proba(table, q))


def test_members_share_weights_but_differ():
    torch.manual_seed(0)
    layer = EnsembleLinear(k=3, d_in=5, d_out=2, random_signs=True)
    x = torch.randn(4, 1, 5).expand(-1, 3, -1)
    out = layer(x)
    assert out.shape == (4, 3, 2)
    by_hand = (x[0, 1] * layer.r[1]) @ layer.weight * layer.s[1] + layer.bias[1]
    assert torch.allclose(out[0, 1], by_hand)


def test_scaler_fills_missing_and_unseen():
    X = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0], "c": [0, 1, 2, -1]})
    scaler = TabularScaler(["c"]).fit(X)
    num, cat = scaler.transform(pd.DataFrame({"a": [np.nan], "c": [99]}))
    assert num.shape == (1, 2) and num[0, 1] == 1  # value + missing flag
    assert torch.isfinite(num).all()
    assert cat[0, 0] == scaler.cardinalities[0] - 1  # clipped to the last known code
