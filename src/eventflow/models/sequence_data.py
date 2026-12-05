"""Turning events into numbers for the neural sequence models (GRU, Transformer).

Every event becomes: its event type, its categorical fields (as vocabulary ids),
its sensor readings (scaled, plus a missing flag each) and log1p of the time since
the previous event. Vocabularies and scaling are fitted on training sequences only.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from eventflow.data import as_category
from eventflow.features import SeqIndex


@dataclass
class Encoded:
    events: np.ndarray       # (n,) event codes
    categorical: np.ndarray  # (n, n_fields) vocabulary ids, 0 = value never seen in training
    numeric: np.ndarray      # (n, 2 * n_numeric) scaled values, then missing flags
    log_gaps: np.ndarray     # (n,) log1p of time since the previous event


class EventEncoder:
    def __init__(self, position_input=False, time_input=True):
        self.position_input = position_input  # also give log position and elapsed time
        self.time_input = time_input          # False = set every gap to 0 (ablation)

    def fit(self, table, sequence_ids):
        starts, offsets = table.all_rows(sequence_ids)
        rows = starts + offsets
        frame = table.frame.iloc[rows]
        self.fields = list(table.schema.categorical)
        self.n_sensors = len(table.schema.numeric)
        self.vocabs = [pd.Index(sorted(as_category(frame[c]).unique())) for c in self.fields]
        raw = self.raw_numeric(table)[rows]
        self.mean = np.nanmean(raw, axis=0)
        std = np.nanstd(raw, axis=0)
        self.std = np.where(std > 0, std, 1.0)
        return self

    def cardinalities(self):
        return [len(v) + 1 for v in self.vocabs]  # +1 for "unseen"

    def n_numeric(self):
        return 2 * len(self.mean)

    def transform(self, table):
        cat = np.zeros((len(table.frame), len(self.fields)), dtype=np.int64)
        for j, (col, vocab) in enumerate(zip(self.fields, self.vocabs)):
            cat[:, j] = vocab.get_indexer(as_category(table.frame[col])) + 1
        raw = self.raw_numeric(table)
        return Encoded(table.event_codes, cat, self.scale(raw), raw[:, -1])

    def encode_history(self, events, log_gaps):
        # inputs for generated histories, where we only have event codes and gaps.
        # only works for an encoder without categorical fields and sensors
        if self.fields or self.n_sensors:
            raise ValueError("encode_history needs an events-and-time-only encoder")
        if not self.time_input:
            log_gaps = np.zeros_like(log_gaps)
        cat = np.zeros((*events.shape, 0), dtype=np.int64)
        cols = [log_gaps]
        if self.position_input:
            pos = np.broadcast_to(np.arange(events.shape[-1], dtype=float), events.shape)
            elapsed = np.cumsum(np.expm1(log_gaps), axis=-1)
            cols = [np.log1p(pos), np.log1p(elapsed), log_gaps]
        raw = np.stack(cols, axis=-1).reshape(-1, len(cols))
        numeric = self.scale(raw).reshape(*events.shape, -1)
        return Encoded(events, cat, numeric, log_gaps)

    def scale(self, raw):
        # standardise, missing -> 0 plus a flag column, clip crazy values
        missing = np.isnan(raw)
        x = np.clip(np.where(missing, 0.0, (raw - self.mean) / self.std), -10.0, 10.0)
        return np.concatenate([x, missing], axis=-1).astype(np.float32)

    def raw_numeric(self, table):
        # sensors, (optional) position + elapsed time, and last column = log1p gap
        idx = SeqIndex(table)
        time = table.frame[table.schema.time].to_numpy(float)
        gap = np.nan_to_num(time - idx.lag(time, 1, np.nan), nan=0.0)  # 0 at the start
        if not self.time_input:
            gap = np.zeros_like(gap)
        cols = [table.frame[list(table.schema.numeric)].to_numpy(float)]
        if self.position_input:
            elapsed = time - time[idx.starts]
            cols += [np.log1p(idx.pos), np.log1p(np.maximum(elapsed, 0.0))]
        return np.column_stack([*cols, np.log1p(np.maximum(gap, 0.0))])


@dataclass
class Batch:
    events: torch.Tensor       # (B, L)
    categorical: torch.Tensor  # (B, L, n_fields)
    numeric: torch.Tensor      # (B, L, n_numeric)
    log_gaps: torch.Tensor     # (B, L)


def make_batch(enc, starts, lengths, device):
    # window i = lengths[i] events starting at frame row starts[i].
    # short windows are padded by repeating their last event, the loss masks those out
    steps = np.arange(lengths.max())
    rows = starts[:, None] + np.minimum(steps[None, :], lengths[:, None] - 1)
    return to_batch(enc.events[rows], enc.categorical[rows], enc.numeric[rows],
                    enc.log_gaps[rows], device)


def to_batch(events, categorical, numeric, log_gaps, device):
    return Batch(torch.from_numpy(events).to(device),
                 torch.from_numpy(categorical).to(device),
                 torch.from_numpy(numeric).to(device),
                 torch.from_numpy(log_gaps.astype(np.float32)).to(device))
