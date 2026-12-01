import numpy as np


class Infeasible(Exception):
    """Raise this when a model can't run here at all, e.g. it needs a GPU and there is none."""


class NextEventModel:
    """Every model has these two methods. That's the whole interface.

    fit(train_table, rng)
        train_table only has the training sequences. rng is the random generator to use.
    predict_proba(table, queries)
        queries has columns sequence_id and cutoff. Return an array of shape
        (len(queries), table.n_classes) where each row sums to 1.
        Only the first `cutoff` events of a sequence may be used.
    """

    def fit(self, train_table, rng):
        raise NotImplementedError

    def predict_proba(self, table, queries):
        raise NotImplementedError

    def diagnostics(self):
        # optional extra tables to save, e.g. feature importance
        return {}


def expand_classes(probs, seen, n_classes):
    # put the columns of the classes the model saw into a full matrix,
    # classes it never saw get a tiny probability instead of 0
    full = np.zeros((len(probs), n_classes))
    full[:, seen] = probs
    if len(seen) < n_classes:
        full += 1e-6
        full /= full.sum(axis=1, keepdims=True)
    return full
