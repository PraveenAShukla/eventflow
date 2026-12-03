"""Data statistics for the report. Uses train events and test prefixes only, never test labels.

Writes to results/eda/:
  summary.json  - sizes, lengths, time gaps, entropy of the event types
  classes.csv   - how often each event type happens, gap before it, self-transition rate
  fields.csv    - per column: missing rate, cardinality, mutual information with the
                  current and the next event type
  position.csv  - how much the event mix changes along the sequence (JS to overall)
  lengths.csv   - train sequence lengths and test prefix lengths, for histograms
  run_hazard.csv - P(a run of the same event ends next | run length so far)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from eventflow.data import load_test, load_train
from eventflow.utils import save_text

POSITION_BINS = (0, 25, 50, 90, 120, 150, 180, 220, 10_000)


def describe_data(cfg, out=Path("results/eda")):
    out = Path(out)
    train = load_train(cfg)
    test = load_test(cfg, train)
    schema, frame, codes = train.schema, train.frame, train.event_codes
    nxt, has_next = next_codes(train)
    gaps = time_gaps(train)
    K = train.n_classes

    marginal = np.bincount(codes, minlength=K) / len(codes)
    classes = pd.DataFrame({
        "event": train.classes,
        "frequency": marginal,
        "median_log_gap_before": [float(np.nanmedian(np.log1p(gaps[codes == k]))) for k in range(K)],
        "self_transition_rate": [float(np.mean(nxt[has_next & (codes == k)] == k)) for k in range(K)],
    })
    save_text(classes.to_csv(index=False), out / "classes.csv")

    rows = []
    for col in [*schema.categorical, *schema.numeric]:
        values = frame[col]
        binned = to_bins(values, numeric=col in schema.numeric)
        constant = values.groupby(frame[schema.sequence]).nunique(dropna=False).eq(1).mean()
        rows.append({
            "column": col,
            "kind": "numeric" if col in schema.numeric else "categorical",
            "missing_rate": float(values.isna().mean()),
            "test_missing_rate": float(test.frame[col].isna().mean()),
            "cardinality": int(values.nunique()),
            "constant_within_sequence": float(constant),
            "mi_current_event": mutual_info(binned, codes),
            "mi_next_event": mutual_info(binned[has_next], nxt[has_next]),
        })
    gap_bins = to_bins(pd.Series(gaps), numeric=True)
    rows.append({
        "column": "time_gap",
        "kind": "numeric",
        "missing_rate": float(np.isnan(gaps).mean()),
        "test_missing_rate": float("nan"),
        "cardinality": int(pd.Series(gaps).nunique()),
        "constant_within_sequence": 0.0,
        "mi_current_event": mutual_info(gap_bins, codes),
        "mi_next_event": mutual_info(gap_bins[has_next], nxt[has_next]),
    })
    fields = pd.DataFrame(rows)
    save_text(fields.to_csv(index=False), out / "fields.csv")

    # does the mix of event types change with the position in the sequence?
    offsets = np.arange(len(frame)) - np.repeat(train.starts, train.lengths)
    position = pd.cut(offsets, POSITION_BINS, right=False)
    by_pos = pd.crosstab(position, codes, normalize="index")
    pos_table = pd.DataFrame({
        "position": by_pos.index.astype(str),
        "events": pd.Series(position).value_counts().reindex(by_pos.index).to_numpy(),
        "js_to_overall": [js(row, marginal) for row in by_pos.to_numpy()],
    })
    save_text(pos_table.to_csv(index=False), out / "position.csv")

    lengths = pd.concat([pd.DataFrame({"split": "train_sequence", "length": train.lengths}),
                         pd.DataFrame({"split": "test_prefix", "length": test.lengths})])
    save_text(lengths.to_csv(index=False), out / "lengths.csv")
    save_text(run_hazard(train, nxt, has_next).to_csv(index=False), out / "run_hazard.csv")

    ok = gaps[~np.isnan(gaps)]
    summary = {
        "train_sequences": int(len(train.sequence_ids)),
        "train_events": int(len(frame)),
        "test_sequences": int(len(test.sequence_ids)),
        "classes": int(K),
        "train_length": quantiles(train.lengths),
        "test_prefix_length": quantiles(test.lengths),
        "gap": {**quantiles(ok), "zero_fraction": float(np.mean(ok == 0)),
                "cv": float(np.nanstd(gaps) / np.nanmean(gaps))},
        "marginal_entropy_nats": float(-(marginal * np.log(marginal)).sum()),
        "majority_class_rate": float(marginal.max()),
        "mean_self_transition_rate": float(np.mean(nxt[has_next] == codes[has_next])),
        "strongest_next_event_fields": fields.nlargest(5, "mi_next_event")["column"].tolist(),
    }
    save_text(json.dumps(summary, indent=2) + "\n", out / "summary.json")
    return summary


def run_hazard(table, nxt, has_next, max_length=12):
    # for runs of one repeated event: chance that the run ends at the next event,
    # given how long it is now. flat curve = the end of a run is not predictable
    codes = table.event_codes
    new_run = np.r_[True, codes[1:] != codes[:-1]]
    new_run[table.starts] = True
    run_id = np.cumsum(new_run)
    length = pd.Series(1, index=np.arange(len(codes))).groupby(run_id).cumsum().to_numpy()
    frame = pd.DataFrame({"event": np.asarray(table.classes)[codes],
                          "length": np.minimum(length, max_length)})
    frame = frame[has_next].assign(ends=(nxt != codes)[has_next])
    hazard = frame.groupby(["event", "length"])["ends"].agg(["mean", "size"]).reset_index()
    return hazard.rename(columns={"mean": "hazard", "size": "events"})


def next_codes(table):
    # event type of the next event in the same sequence (-1 if there is none)
    nxt = np.r_[table.event_codes[1:], -1]
    has_next = np.ones(len(nxt), dtype=bool)
    has_next[table.starts + table.lengths - 1] = False
    return np.where(has_next, nxt, -1), has_next


def time_gaps(table):
    # time since the previous event, nan for the first event of a sequence
    times = table.frame[table.schema.time].to_numpy(dtype=float)
    gaps = np.r_[np.nan, np.diff(times)]
    gaps[table.starts] = np.nan
    return gaps


def to_bins(values, numeric, n_bins=10):
    # deciles for numbers, categories otherwise. missing gets its own code -1
    if numeric:
        codes = pd.qcut(values.rank(method="first"), n_bins, labels=False).to_numpy()
    else:
        codes = pd.factorize(values.astype(str))[0].astype(float)
    return np.where(pd.isna(codes), -1, codes).astype(np.int64)


def mutual_info(x, y):
    # plug-in mutual information in nats
    joint = pd.crosstab(x, y).to_numpy(dtype=float)
    joint /= joint.sum()
    px, py = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    mask = joint > 0
    return float((joint[mask] * np.log(joint[mask] / (px @ py)[mask])).sum())


def js(p, q):
    m = (p + q) / 2

    def kl(a):
        mask = a > 0
        return float((a[mask] * np.log(a[mask] / m[mask])).sum())

    return (kl(p) + kl(q)) / 2


def quantiles(values):
    q = np.quantile(values, [0.0, 0.1, 0.5, 0.9, 1.0])
    return dict(zip(["min", "p10", "median", "p90", "max"], map(float, q)))


def add_command(add, name, help_text):
    # called by cli.py to add `eventflow eda`
    from eventflow.config import load_config

    def run(args):
        summary = describe_data(load_config(args.config, args.set, machine=args.machine), args.out)
        print(json.dumps(summary, indent=2))

    add(name, run, help_text).add_argument("--out", default="results/eda")
