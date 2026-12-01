import numpy as np
import pandas as pd

from eventflow.data import EventTable
from eventflow.metrics import check_probabilities
from eventflow.models import Infeasible, NextEventModel, build_model, register


def scramble(table, queries, before=False):
    # copy of the table where events + sensors at/after each cutoff are random
    # (or the ones before the cutoff, with before=True)
    frame = table.frame.copy()
    rng = np.random.default_rng(1)
    for sid, cutoff in zip(queries["sequence_id"], queries["cutoff"]):
        i = table.position[sid]
        start, length = table.starts[i], table.lengths[i]
        rows = np.arange(start, start + cutoff) if before else np.arange(start + cutoff, start + length)
        frame.loc[rows, table.schema.event] = rng.choice(table.classes, len(rows))
        for col in table.schema.numeric:
            frame.loc[rows, col] = rng.normal(size=len(rows))
    return EventTable(frame, table.schema, table.classes)


def some_queries(table, n=30):
    ids = table.sequence_ids[:n]
    return pd.DataFrame({"sequence_id": ids, "cutoff": np.minimum(100, table.lengths[:n] - 1)})


def fit_small(spec, table, seed=0):
    # train on all but the first 30 sequences, the tests then predict those 30
    return build_model(spec).fit(table.subset(table.sequence_ids[30:]), np.random.default_rng(seed))


def check_model(spec, table):
    # the checks every model has to pass: real probabilities, and no peeking at the future
    q = some_queries(table)
    model = fit_small(spec, table)
    probs = model.predict_proba(table, q)
    check_probabilities(probs, table.n_classes)
    assert np.allclose(probs, model.predict_proba(scramble(table, q), q))
    return model


# small fake models used to test the shared code. "test_" names so they never clash

@register("test_uniform")
class Uniform(NextEventModel):
    fits = 0

    def __init__(self, alpha=1.0):
        self.alpha = alpha  # does nothing, only there so configs/tuning have a parameter

    def fit(self, train_table, rng):
        Uniform.fits += 1
        return self

    def predict_proba(self, table, queries):
        return np.full((len(queries), table.n_classes), 1.0 / table.n_classes)


@register("test_prior")
class Prior(Uniform):
    def fit(self, train_table, rng):
        counts = np.bincount(train_table.event_codes, minlength=train_table.n_classes) + 1.0
        self.probs = counts / counts.sum()
        return self

    def predict_proba(self, table, queries):
        return np.tile(self.probs, (len(queries), 1))


@register("test_needs_gpu")
class NeedsGPU(Uniform):
    def fit(self, train_table, rng):
        raise Infeasible("no gpu")


@register("test_crash_once")
class CrashOnce(Uniform):
    # crashes on the 2nd fold only
    calls = 0

    def fit(self, train_table, rng):
        CrashOnce.calls += 1
        if CrashOnce.calls == 2:
            raise RuntimeError("boom")
        return self


@register("test_cheater")
class Cheater(Uniform):
    # looks at the event it should predict. the leakage check must catch this
    def predict_proba(self, table, queries):
        rows = table.row_index(queries["sequence_id"], queries["cutoff"])
        probs = np.full((len(queries), table.n_classes), 0.01)
        probs[np.arange(len(rows)), table.event_codes[rows]] = 1.0
        return probs / probs.sum(axis=1, keepdims=True)
