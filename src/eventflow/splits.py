from pathlib import Path

import numpy as np
import pandas as pd

from eventflow.data import encode_events

MANIFEST_COLUMNS = ["sequence_id", "fold", "cutoff", "target", "weight"]


def cv_settings(cfg):
    cv = {"n_folds": 5, "fold_seed": 2026, "val_cutoffs_per_sequence": 3, "min_prefix": 90,
          "max_prefix": 250, "manifest_path": "data/splits/manifest.csv"}
    cv.update(cfg.get("cv", {}))
    return cv


def assign_folds(n_sequences, n_folds, seed):
    # shuffle the sequences and deal them out to folds like cards
    order = np.random.default_rng(seed).permutation(n_sequences)
    folds = np.empty(n_sequences, dtype=np.int64)
    folds[order] = np.arange(n_sequences) % n_folds
    return folds


def sample_cutoffs(table, sequence_ids, per_sequence, min_prefix, max_prefix, rng):
    """Pick up to `per_sequence` different cutoffs from each sequence.

    Cutoffs are between min_prefix and max_prefix (the last one is length - 1, so there is
    always a next event). Each sequence's rows share a total weight of 1.
    """
    lengths = table.lengths[table.locate(sequence_ids)]
    ids, cutoffs, weights = [], [], []
    for sid, length in zip(sequence_ids, lengths):
        last = length - 1
        if last < 1:
            continue
        low = min(min_prefix, last)
        high = last if max_prefix is None else min(max_prefix, last)
        k = min(per_sequence, high - low + 1)
        chosen = np.sort(rng.choice(np.arange(low, high + 1), size=k, replace=False))
        ids.extend([sid] * k)
        cutoffs.append(chosen)
        weights.extend([1.0 / k] * k)
    if not cutoffs:
        raise ValueError("no sequence has at least two events")

    rows = pd.DataFrame({"sequence_id": ids, "cutoff": np.concatenate(cutoffs), "weight": weights})
    rows["target"] = table.event_codes[table.row_index(rows["sequence_id"], rows["cutoff"])]
    return rows


def make_manifest(table, cfg):
    # the validation set: every sequence in one fold, 3 cutoffs each, like the test prefixes
    cv = cv_settings(cfg)
    folds = assign_folds(len(table.sequence_ids), cv["n_folds"], cv["fold_seed"])
    folds = pd.Series(folds, index=table.sequence_ids)
    rng = np.random.default_rng(cv["fold_seed"] + 1)
    rows = sample_cutoffs(table, table.sequence_ids, cv["val_cutoffs_per_sequence"],
                          cv["min_prefix"], cv["max_prefix"], rng)
    rows["fold"] = folds.loc[rows["sequence_id"]].to_numpy()
    rows["target"] = np.asarray(table.classes)[rows["target"]]
    return rows[MANIFEST_COLUMNS]


def save_manifest(manifest, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(path, index=False)


def load_manifest(cfg, table):
    # read the frozen manifest and check it still matches the data
    path = Path(cv_settings(cfg)["manifest_path"])
    if not path.exists():
        raise FileNotFoundError(f"{path} not found, make it with `eventflow make-splits`")
    manifest = pd.read_csv(path)
    codes = encode_events(manifest["target"], table.classes)
    actual = table.event_codes[table.row_index(manifest["sequence_id"], manifest["cutoff"])]
    if not np.array_equal(codes, actual):
        raise ValueError(f"{path} doesn't match the training data, rebuild it")
    manifest["target"] = codes
    return manifest


def fold_split(manifest, fold):
    # training sequences and validation rows for one fold
    is_val = manifest["fold"] == fold
    train_ids = manifest.loc[~is_val, "sequence_id"].unique()
    return train_ids, is_val
