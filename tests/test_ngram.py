import numpy as np
import pandas as pd
import pytest
from helpers import check_model, some_queries

from eventflow.data import EventTable
from eventflow.metrics import check_probabilities, log_loss
from eventflow.models.baselines import event_pairs
from eventflow.models.ngram import KneserNeyModel

SPECS = [
    {"type": "ngram", "params": {"order": 1}},
    {"type": "ngram", "params": {"order": 4}},
    {"type": "ngram", "params": {"order": 3, "context_columns": ["subsystem", "severity"]}},
]


@pytest.mark.parametrize("spec", SPECS, ids=str)
def test_ngram_passes_the_model_checks(spec, table):
    check_model(spec, table)


def test_bigram_counts_match_the_transition_table(table):
    model = KneserNeyModel(order=2).fit(table, None)
    prev, nxt = event_pairs(table)
    expected = np.zeros((table.n_classes, table.n_classes), dtype=np.int64)
    np.add.at(expected, (prev, nxt), 1)

    top = model.levels[1]  # one-symbol contexts, id = event code + 1 (0 = before the start)
    observed = np.zeros_like(expected)
    seen = top.contexts > 0
    observed[top.contexts[seen] - 1] = top.counts[seen]
    assert np.array_equal(observed, expected)


def test_order_one_ignores_context(table):
    probs = KneserNeyModel(order=1).fit(table, None).predict_proba(table, some_queries(table))
    assert np.allclose(probs, probs[0])


def test_longer_contexts_fit_the_training_data_better(table):
    rows = some_queries(table, n=len(table.sequence_ids))
    y = table.event_codes[table.row_index(rows["sequence_id"], rows["cutoff"])]
    losses = [log_loss(KneserNeyModel(k).fit(table, None).predict_proba(table, rows), y)
              for k in (1, 2, 4)]
    assert losses[0] > losses[1] > losses[2]


def test_unseen_context_backs_off(table):
    model = KneserNeyModel(order=5).fit(table.subset(table.sequence_ids[:100]), None)
    held_out = table.sequence_ids[120]
    frame = table.frame.copy()
    frame.loc[frame[table.schema.sequence] == held_out, table.schema.event] = table.classes[-1]
    altered = EventTable(frame, table.schema, table.classes)
    probs = model.predict_proba(altered, pd.DataFrame({"sequence_id": [held_out], "cutoff": [50]}))
    check_probabilities(probs, table.n_classes)
    assert probs.min() > 0
