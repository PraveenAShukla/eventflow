import numpy as np

from eventflow.models.base import NextEventModel
from eventflow.models.registry import register


@register("transition")
class TransitionModel(NextEventModel):
    # markov chain: the next event only depends on the last event (course baseline, ~1.81)

    def __init__(self, alpha=1.0):
        self.alpha = alpha  # extra count in every cell so no probability is 0

    def fit(self, train_table, rng):
        n = train_table.n_classes
        counts = np.full((n, n), self.alpha)
        prev, nxt = event_pairs(train_table)
        np.add.at(counts, (prev, nxt), 1.0)  # counts[a, b] += 1 for every pair a -> b
        self.probs = counts / counts.sum(axis=1, keepdims=True)
        return self

    def predict_proba(self, table, queries):
        last = table.event_codes[table.last_rows(queries)]
        return self.probs[last]


def event_pairs(table):
    # (previous event, next event) for every two events in a row inside the same sequence
    starts, offsets = table.all_rows(table.sequence_ids)
    rows = (starts + offsets)[offsets > 0]
    return table.event_codes[rows - 1], table.event_codes[rows]
