"""Error analysis of a run's out-of-fold predictions: where does the log loss come from?

Writes next to oof.parquet:
  analysis_per_class.csv        - loss by true next event
  analysis_by_prefix_length.csv - loss by prefix length bin
  analysis_reliability.csv      - confidence bins for a reliability diagram (+ ECE)
  analysis_confusion.csv        - weighted confusion matrix of the top class
  analysis_confident_errors.csv - the 25 most confident wrong predictions
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from eventflow.metrics import log_loss, nll, per_class_log_loss
from eventflow.utils import save_text


def analyze_run(run, prefix_bins=(90, 120, 150, 180, 221)):
    run = Path(run)
    oof = pd.read_parquet(run / "oof.parquet")
    cols = [c for c in oof.columns if c.startswith("p_")]
    classes = [c.removeprefix("p_") for c in cols]
    names = np.asarray(classes)
    probs = oof[cols].to_numpy()
    y = oof["target"].to_numpy()
    w = oof["weight"].to_numpy()
    losses = nll(probs, y)

    save_text(per_class_log_loss(probs, y, classes, w).to_csv(index=False),
              run / "analysis_per_class.csv")

    by_len = (oof.assign(loss=losses * w, bin=pd.cut(oof["cutoff"], prefix_bins, right=False))
              .groupby("bin", observed=True)
              .agg(weight=("weight", "sum"), loss=("loss", "sum"), rows=("loss", "size")))
    by_len["mean_log_loss"] = by_len["loss"] / by_len["weight"]
    save_text(by_len.drop(columns="loss").to_csv(), run / "analysis_by_prefix_length.csv")

    reliability, ece = reliability_table(probs, y, w)
    save_text(reliability.to_csv(index=False), run / "analysis_reliability.csv")

    pred = probs.argmax(axis=1)
    confusion = pd.crosstab(pd.Categorical(names[y], categories=classes),
                            pd.Categorical(names[pred], categories=classes),
                            values=w, aggfunc="sum", dropna=False).fillna(0.0)
    confusion.index.name, confusion.columns.name = "true", "predicted"
    save_text(confusion.to_csv(), run / "analysis_confusion.csv")

    wrong = pred != y
    confident = (oof.loc[wrong, ["sequence_id", "cutoff"]]
                 .assign(true=names[y[wrong]], predicted=names[pred[wrong]],
                         confidence=probs[wrong].max(axis=1), p_true=probs[wrong, y[wrong]])
                 .sort_values("confidence", ascending=False)
                 .head(25))
    save_text(confident.to_csv(index=False), run / "analysis_confident_errors.csv")

    summary = {
        "log_loss": log_loss(probs, y, w),
        "accuracy": float(np.average(pred == y, weights=w)),
        "ece": ece,
        "mean_confidence": float(np.average(probs.max(axis=1), weights=w)),
    }
    save_text(json.dumps(summary, indent=2) + "\n", run / "analysis_summary.json")
    return summary


def reliability_table(probs, y, w, n_bins=10):
    # bin by top-class confidence, compare confidence with accuracy in each bin
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y).astype(float)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    g = pd.DataFrame({"bin": bins, "w": w, "wc": w * conf, "wa": w * correct}).groupby("bin").sum()
    table = pd.DataFrame({"bin_low": g.index / n_bins,
                          "weight": g["w"],
                          "mean_confidence": g["wc"] / g["w"],
                          "accuracy": g["wa"] / g["w"]}).reset_index(drop=True)
    gap = (table["mean_confidence"] - table["accuracy"]).abs()
    ece = float((table["weight"] * gap).sum() / table["weight"].sum())
    return table, ece


def add_command(add, name, help_text):
    # called by cli.py to add `eventflow analyze outputs/<name>/seed_0 ...`
    def run(args):
        for r in args.runs:
            print(r, json.dumps(analyze_run(r)))

    add(name, run, help_text, config=False).add_argument(
        "runs", nargs="+", help="run folders, e.g. outputs/gru/seed_0")
