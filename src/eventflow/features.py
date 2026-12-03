"""Hand-made features of the history, for LightGBM.

We compute features for every event i, describing everything up to and including event i.
A query with cutoff c uses the row of event c - 1. Everything is computed inside one
sequence and only looks backwards (lags, running sums, forward fill, decayed sums),
so a feature can never see the event we are predicting.

Feature groups (each can be switched off for ablations):
  history  - last few event types and how long the current run of repeats is
  counts   - share of each event type over the whole history, the last 10/50 events,
             and with exponential decay
  recency  - how many events / how much time since each type last happened
  timing   - gaps between events, history length, elapsed time, event rate
  sensors  - last reading, mean, z-score, recent mean and change for each sensor
  quality  - missing sensor flags and recent missing rates
  context  - categorical fields (subsystem, severity, ...) of the last two events
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from eventflow.data import as_category

GROUPS = ("history", "counts", "recency", "timing", "sensors", "quality", "context")


@dataclass(frozen=True)
class FeatureConfig:
    groups: tuple = GROUPS
    history_lags: int = 5
    count_windows: tuple = (10, 50)
    decay_halflives: tuple = (5.0, 25.0)
    sensor_window: int = 10

    @classmethod
    def from_params(cls, params):
        params = dict(params or {})
        for key in ["groups", "count_windows", "decay_halflives"]:
            if key in params:
                params[key] = tuple(params[key])
        bad = set(params.get("groups", ())) - set(GROUPS)
        if bad:
            raise ValueError(f"unknown feature groups {sorted(bad)}, use {GROUPS}")
        return cls(**params)


def event_features(table, cfg):
    # features for every row of table.frame. computed once per table and cached
    key = ("event_features", cfg)
    if key not in table.cache:
        idx = SeqIndex(table)
        cols = {}
        for group in cfg.groups:
            cols.update(BUILDERS[group](table, idx, cfg))
        table.cache[key] = pd.DataFrame({
            name: v.astype(np.float32) if v.dtype.kind == "f" else v for name, v in cols.items()})
    return table.cache[key]


class SeqIndex:
    # helpers to do "within the same sequence" operations on the whole table at once

    def __init__(self, table):
        self.starts = np.repeat(table.starts, table.lengths)  # first row of each row's sequence
        self.pos = np.arange(len(self.starts)) - self.starts   # position inside the sequence

    def lag(self, values, k, fill):
        # value k events earlier in the same sequence, `fill` if there is none
        if values.dtype == object:
            dtype = object
        elif values.dtype.kind in "iu" and isinstance(fill, int):
            dtype = values.dtype
        else:
            dtype = float
        out = np.full(values.shape, fill, dtype=dtype)
        ok = np.flatnonzero(self.pos >= k)
        out[ok] = values[ok - k]
        return out

    def cumsum(self, values):
        # running sum inside each sequence (including the current row)
        values = np.asarray(values, dtype=float)
        summed = pd.DataFrame(values.reshape(len(values), -1)).groupby(self.starts).cumsum()
        return summed.to_numpy().reshape(values.shape)

    def window_sum(self, values, window):
        # sum of the last `window` rows of the same sequence
        running = self.cumsum(values)
        return running - self.lag(running, window, 0.0)

    def ffill(self, values):
        # carry the last non-missing value forward inside each sequence
        return pd.DataFrame(values).groupby(self.starts).ffill().to_numpy()

    def decayed_sum(self, values, halflife):
        # s_i = decay * s_(i-1) + x_i, with decay = 0.5 ** (1 / halflife)
        decay = 0.5 ** (1.0 / halflife)
        out = np.asarray(values, dtype=float).copy()
        order = np.argsort(self.pos, kind="stable")
        bounds = np.searchsorted(self.pos[order], np.arange(1, self.pos.max() + 2))
        for lo, hi in zip(bounds[:-1], bounds[1:]):  # all rows at position 1, then 2, ...
            rows = order[lo:hi]
            out[rows] += decay * out[rows - 1]
        return out


def history_features(table, idx, cfg):
    codes = table.event_codes
    feats = {f"event_lag{k}": idx.lag(codes, k, -1) for k in range(cfg.history_lags)}
    repeat = (idx.pos > 0) & (codes == idx.lag(codes, 1, -1))
    rows = np.arange(len(codes))
    run_start = np.maximum.accumulate(np.where(repeat, 0, rows))
    feats["event_run_length"] = (rows - run_start + 1).astype(float)
    return feats


def count_features(table, idx, cfg):
    onehot = np.eye(table.n_classes)[table.event_codes]
    seen = idx.pos + 1.0
    blocks = {"share_all": idx.cumsum(onehot) / seen[:, None]}
    for w in cfg.count_windows:
        blocks[f"share_last{w}"] = idx.window_sum(onehot, w) / np.minimum(seen, w)[:, None]
    for h in cfg.decay_halflives:
        weight = idx.decayed_sum(np.ones(len(onehot)), h)
        blocks[f"share_decay{h:g}"] = idx.decayed_sum(onehot, h) / weight[:, None]
    return per_class(blocks, table.classes)


def recency_features(table, idx, cfg):
    happened = np.eye(table.n_classes, dtype=bool)[table.event_codes]
    time = table.frame[table.schema.time].to_numpy(float)
    last_pos = idx.ffill(np.where(happened, idx.pos[:, None], np.nan))
    last_time = idx.ffill(np.where(happened, time[:, None], np.nan))
    blocks = {"events_since": idx.pos[:, None] - last_pos, "time_since": time[:, None] - last_time}
    return per_class(blocks, table.classes)


def timing_features(table, idx, cfg):
    time = table.frame[table.schema.time].to_numpy(float)
    gap = time - idx.lag(time, 1, np.nan)
    elapsed = time - time[idx.starts]
    seen = idx.pos + 1.0
    feats = {
        "timestamp": time,
        "prefix_length": seen,
        "elapsed": elapsed,
        "event_rate": seen / np.maximum(elapsed, 1e-6),
        "gap": gap,
        "log_gap": np.log1p(np.maximum(gap, 0)),
    }
    for k in (1, 2):
        feats[f"gap_lag{k}"] = idx.lag(gap, k, np.nan)
    for w in cfg.count_windows:
        feats[f"mean_gap_last{w}"] = (time - idx.lag(time, w, np.nan)) / w
    return feats


def sensor_features(table, idx, cfg):
    names = list(table.schema.numeric)
    if not names:
        return {}
    x = table.frame[names].to_numpy(float)
    ok = ~np.isnan(x)
    last = idx.ffill(x)
    count = idx.cumsum(ok)
    total = idx.cumsum(np.where(ok, x, 0.0))
    squares = idx.cumsum(np.where(ok, x**2, 0.0))
    w = cfg.sensor_window
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = total / count
        std = np.sqrt(np.maximum(squares / count - mean**2, 0.0))
        recent = idx.window_sum(np.where(ok, x, 0.0), w) / idx.window_sum(ok, w)
        blocks = {
            "last": last,
            "mean_all": mean,
            "z": (last - mean) / np.where(std > 0, std, np.nan),
            f"mean_last{w}": recent,
            f"change_last{w}": last - recent,
            "diff": last - idx.lag(last, 1, np.nan),
        }
    return per_column(blocks, names)


def quality_features(table, idx, cfg):
    names = list(table.schema.numeric)
    if not names:
        return {}
    missing = table.frame[names].isna().to_numpy()
    w = cfg.sensor_window
    seen = np.minimum(idx.pos + 1.0, w)
    feats = per_column({"missing": missing.astype(float)}, names)
    feats["n_missing"] = missing.sum(axis=1).astype(float)
    feats[f"missing_rate_last{w}"] = idx.window_sum(missing.sum(axis=1), w) / (seen * len(names))
    return feats


def context_features(table, idx, cfg):
    feats = {}
    for col in table.schema.categorical:
        labels = as_category(table.frame[col]).to_numpy(dtype=object)
        feats[col] = labels
        feats[f"{col}_lag1"] = idx.lag(labels, 1, None)
    return feats


def per_class(blocks, classes):
    return {f"{prefix}_{name}": block[:, j]
            for prefix, block in blocks.items() for j, name in enumerate(classes)}


def per_column(blocks, names):
    return {f"{name}_{suffix}": block[:, j]
            for suffix, block in blocks.items() for j, name in enumerate(names)}


BUILDERS = {
    "history": history_features,
    "counts": count_features,
    "recency": recency_features,
    "timing": timing_features,
    "sensors": sensor_features,
    "quality": quality_features,
    "context": context_features,
}
