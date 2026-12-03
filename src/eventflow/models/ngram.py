"""Kneser-Ney n-gram model (interpolated, modified KN, Chen & Goodman 1998).

The context is the last (order - 1) event types before the event we predict.
Contexts are packed into one integer, most recent event = last digit, so dropping the oldest
event is just `id % base ** (k - 1)`. Positions before the sequence start use symbol 0 (BOS).
"""

from dataclasses import dataclass

import numpy as np

from eventflow.data import as_category
from eventflow.models.base import NextEventModel
from eventflow.models.registry import register

BOS = 0  # event codes are shifted by 1, so 0 means "before the start"


@dataclass(frozen=True)
class CountTable:
    # next-event counts for each context: sorted context ids + one row of counts per context
    contexts: np.ndarray
    counts: np.ndarray

    @classmethod
    def from_pairs(cls, contexts, targets, n_classes):
        unique, inverse = np.unique(contexts, return_inverse=True)
        counts = np.zeros((len(unique), n_classes), dtype=np.int64)
        np.add.at(counts, (inverse, targets), 1)
        return cls(unique, counts)

    def lookup(self, contexts):
        # row of each context, and whether we saw it at all in training
        if len(self.contexts) == 0:
            return np.zeros(len(contexts), dtype=np.int64), np.zeros(len(contexts), dtype=bool)
        rows = np.minimum(np.searchsorted(self.contexts, contexts), len(self.contexts) - 1)
        return rows, self.contexts[rows] == contexts


@register("ngram")
class KneserNeyModel(NextEventModel):
    def __init__(self, order=4, context_columns=()):
        if order < 1:
            raise ValueError("order must be at least 1")
        self.order = order
        self.context_columns = tuple(context_columns)  # optional extra columns, e.g. subsystem

    def fit(self, train_table, rng):
        t = train_table
        self.n_classes = t.n_classes
        self.vocabs = [sorted_values(t.frame[c]) for c in self.context_columns]
        self.base = alphabet_size(t.n_classes, self.vocabs) + 1
        if self.base ** (self.order - 1) >= 2**62:
            raise ValueError("context alphabet too big for this order")

        symbols = self.symbols(t)
        starts, offsets = t.all_rows(t.sequence_ids)
        targets = t.event_codes[starts + offsets]
        top = self.order - 1

        # raw counts for every context length 0..top
        raw = {k: CountTable.from_pairs(self.context_ids(symbols, starts, offsets, k), targets,
                                        self.n_classes)
               for k in range(top + 1)}

        # highest order uses raw counts. lower orders use "continuation counts":
        # in how many different longer contexts did (shorter context, event) show up
        self.levels = []
        for k in range(top):
            rows, events = np.nonzero(raw[k + 1].counts)
            shorter = raw[k + 1].contexts[rows] % self.base**k
            self.levels.append(CountTable.from_pairs(shorter, events, self.n_classes))
        self.levels.append(raw[top])
        self.discounts = [kn_discounts(level.counts) for level in self.levels]
        return self

    def predict_proba(self, table, queries):
        symbols = self.symbols(table)
        starts = table.starts[table.locate(queries["sequence_id"])]
        offsets = queries["cutoff"].to_numpy()
        # start from uniform, then go from short to long contexts, each one mixing in the shorter
        probs = np.full((len(queries), self.n_classes), 1.0 / self.n_classes)
        for k, (level, d) in enumerate(zip(self.levels, self.discounts)):
            rows, found = level.lookup(self.context_ids(symbols, starts, offsets, k))
            if not found.any():
                continue
            counts = level.counts[rows[found]].astype(float)
            discount = np.select([counts == 1, counts == 2, counts >= 3], d, 0.0)
            total = counts.sum(axis=1, keepdims=True)
            backoff = discount.sum(axis=1, keepdims=True) / total
            probs[found] = (counts - discount) / total + backoff * probs[found]
        return probs

    def context_ids(self, symbols, starts, offsets, length):
        # pack the `length` symbols before each position into one number
        ids = np.zeros(len(offsets), dtype=np.int64)
        for lag in range(length, 0, -1):  # oldest first so the newest ends up as the last digit
            pos = offsets - lag
            sym = np.where(pos >= 0, symbols[starts + np.maximum(pos, 0)] + 1, BOS)
            ids = ids * self.base + sym
        return ids

    def symbols(self, table):
        # event code, combined with the extra context columns if there are any
        sym = table.event_codes.copy()
        for col, vocab in zip(self.context_columns, self.vocabs):
            codes = vocab.get_indexer(as_category(table.frame[col])) + 1  # unseen -> 0
            sym = sym * (len(vocab) + 1) + codes
        return sym


def sorted_values(column):
    import pandas as pd

    return pd.Index(sorted(as_category(column).unique()))


def alphabet_size(n_classes, vocabs):
    size = n_classes
    for vocab in vocabs:
        size *= len(vocab) + 1  # +1 for values never seen in training
    return size


def kn_discounts(counts):
    # discounts for counts of 1, 2 and 3+ (Chen & Goodman, eq. 26)
    n1, n2, n3, n4 = (int(np.sum(counts == c)) for c in (1, 2, 3, 4))
    if n1 == 0 or n2 == 0:
        return 0.5, 1.0, 1.5
    y = n1 / (n1 + 2 * n2)
    d1 = 1 - 2 * y * n2 / n1
    d2 = 2 - 3 * y * n3 / n2
    d3 = 3 - 4 * y * n4 / n3 if n3 > 0 else d2
    return float(np.clip(d1, 0, 1)), float(np.clip(d2, 0, 2)), float(np.clip(d3, 0, 3))
