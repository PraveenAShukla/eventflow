import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Schema:
    # which column is which. categorical/numeric = None means guess from the dtypes
    sequence: str = "sequence_id"
    order: str = "event_index"
    time: str = "timestamp"
    event: str = "event_type"
    label: str = None
    categorical: tuple = None
    numeric: tuple = None

    @classmethod
    def from_config(cls, cfg):
        values = dict(cfg.get("schema", {}))
        for key in ["categorical", "numeric"]:
            if values.get(key) is not None:
                values[key] = tuple(values[key])
        return cls(**values)

    def resolve(self, frame):
        fixed = [self.sequence, self.order, self.time, self.event]
        missing = sorted(set(fixed) - set(frame.columns))
        if missing:
            raise KeyError(f"columns missing from data: {missing}")
        others = [c for c in frame.columns if c not in fixed]
        numeric = self.numeric
        if numeric is None:
            numeric = tuple(c for c in others if is_numeric(frame[c]))
        categorical = self.categorical
        if categorical is None:
            categorical = tuple(c for c in others if c not in numeric)
        return replace(self, categorical=categorical, numeric=numeric)


class EventTable:
    """All events sorted by (sequence, order).

    Event k of sequence sequence_ids[i] is row starts[i] + k of frame.
    A cutoff c means "the first c events", and we predict event c.
    """

    def __init__(self, frame, schema, classes=None):
        schema = schema.resolve(frame)
        frame = frame.sort_values([schema.sequence, schema.order], kind="stable").reset_index(drop=True)
        if classes is None:
            classes = sorted(frame[schema.event].astype(str).unique())

        self.frame = frame
        self.schema = schema
        self.classes = tuple(classes)
        self.event_codes = encode_events(frame[schema.event], self.classes)

        ids = frame[schema.sequence].to_numpy()
        self.starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
        self.lengths = np.diff(np.r_[self.starts, len(frame)])
        self.sequence_ids = ids[self.starts]
        self.position = {sid: i for i, sid in enumerate(self.sequence_ids)}
        self.cache = {}  # features etc. computed once per table

    @property
    def n_classes(self):
        return len(self.classes)

    def subset(self, sequence_ids):
        # a new table with only these sequences (used so a model only sees its training data)
        keep = self.frame[self.schema.sequence].isin(set(sequence_ids))
        return EventTable(self.frame[keep], self.schema, self.classes)

    def locate(self, sequence_ids):
        try:
            return np.array([self.position[sid] for sid in sequence_ids], dtype=np.int64)
        except KeyError as err:
            raise KeyError(f"unknown sequence id {err.args[0]!r}") from None

    def row_index(self, sequence_ids, offsets):
        # frame row of event number `offset` inside each sequence
        pos = self.locate(sequence_ids)
        offsets = np.asarray(offsets, dtype=np.int64)
        if np.any(offsets < 0) or np.any(offsets >= self.lengths[pos]):
            raise IndexError("event offset outside its sequence")
        return self.starts[pos] + offsets

    def last_rows(self, queries):
        # row of the last event the model is allowed to see for each (sequence_id, cutoff)
        return self.row_index(queries["sequence_id"], queries["cutoff"].to_numpy() - 1)

    def all_rows(self, sequence_ids):
        # start row and offset of every event of these sequences, as two flat arrays
        pos = self.locate(sequence_ids)
        lengths = self.lengths[pos]
        starts = np.repeat(self.starts[pos], lengths)
        offsets = np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths)
        return starts, offsets


def encode_events(events, classes):
    names = events.astype(str)
    codes = pd.Categorical(names, categories=list(classes)).codes.astype(np.int64)
    if np.any(codes < 0):
        raise ValueError(f"events not in the training vocabulary: {sorted(set(names[codes < 0]))}")
    return codes


def data_path(cfg, key):
    return Path(cfg["data"]["dir"]) / cfg["data"][key]


def read_csv(cfg, path):
    # read a csv, keeping a parquet copy in data/cache so the next read is fast
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found, put the course data in {path.parent}/")
    cache_dir = cfg["data"].get("cache_dir")
    if not cache_dir:
        return pd.read_csv(path)
    stat = path.stat()
    cached = Path(cache_dir) / f"{path.stem}-{stat.st_size}-{int(stat.st_mtime)}.parquet"
    if cached.exists():
        return pd.read_parquet(cached)
    frame = pd.read_csv(path)
    cached.parent.mkdir(parents=True, exist_ok=True)
    tmp = cached.with_name(f"{cached.name}.{os.getpid()}.tmp")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, cached)
    return frame


def load_train(cfg):
    frame = read_csv(cfg, data_path(cfg, "train_file"))
    return EventTable(frame, Schema.from_config(cfg))


def load_test(cfg, train):
    # test prefixes, coded with the training vocabulary
    frame = read_csv(cfg, data_path(cfg, "test_file"))
    return EventTable(frame, train.schema, train.classes)


def test_queries(test):
    # one query per test sequence: predict the event after the whole prefix
    return pd.DataFrame({"sequence_id": test.sequence_ids, "cutoff": test.lengths})


def load_test_labels(cfg, test):
    # only the evaluator calls this, at the very end
    labels = read_csv(cfg, data_path(cfg, "test_labels_file"))
    id_col = test.schema.sequence
    label_col = test.schema.label
    if label_col is None:
        others = [c for c in labels.columns if c != id_col]
        if len(others) != 1:
            raise ValueError(f"set schema.label, can't guess it from {others}")
        label_col = others[0]
    labels = labels.set_index(id_col)[label_col]
    missing = set(test.sequence_ids) - set(labels.index)
    if missing:
        raise ValueError(f"{len(missing)} test sequences have no label")
    return encode_events(labels.loc[test.sequence_ids], test.classes)


def as_category(column):
    # same string for 3, 3.0 and "3", so int/float columns give the same categories
    def to_str(value):
        if pd.isna(value):
            return "<missing>"
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)

    return column.map(to_str)


def is_numeric(column):
    return pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column)
