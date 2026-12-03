import numpy as np
import pytest
from helpers import check_model, fit_small, some_queries

from eventflow.evaluate import evaluate_cv
from eventflow.models.baselines import event_pairs
from eventflow.runner import run_cv

SPECS = [{"type": "transition"}, {"type": "logreg", "params": {"train_cutoffs_per_sequence": 5}}]


@pytest.mark.parametrize("spec", SPECS, ids=str)
def test_baseline_passes_the_model_checks(spec, table):
    check_model(spec, table)


@pytest.mark.parametrize("spec", SPECS, ids=str)
def test_same_seed_same_predictions(spec, table):
    q = some_queries(table)
    a = fit_small(spec, table, seed=3).predict_proba(table, q)
    assert np.array_equal(a, fit_small(spec, table, seed=3).predict_proba(table, q))


def test_transition_rows_are_the_counts(table):
    model = fit_small({"type": "transition", "params": {"alpha": 0.0}}, table)
    prev, nxt = event_pairs(table.subset(table.sequence_ids[30:]))
    a = prev[0]
    expected = np.bincount(nxt[prev == a], minlength=table.n_classes) / (prev == a).sum()
    assert np.allclose(model.probs[a], expected)


def test_transition_beats_uniform_in_cv(cfg):
    run = {**cfg, "name": "b_transition", "model": {"type": "transition"}}
    run_cv(run, 0)
    assert evaluate_cv(run, 0)["cv_log_loss"] < np.log(14)
