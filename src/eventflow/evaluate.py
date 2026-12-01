"""Scoring. Only reads saved prediction files, it never trains or imports a model."""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from eventflow.data import load_test, load_test_labels, load_train
from eventflow.metrics import bootstrap_mean, log_loss, nll, paired_bootstrap
from eventflow.runner import KEY, prob_columns, read_status, run_folder
from eventflow.utils import git_commit, load_json, now, save_json, save_parquet

log = logging.getLogger(__name__)


def evaluate_cv(cfg, seed):
    out = run_folder(cfg, seed)
    status = read_status(out)
    folds = sorted(k for k in status if k.startswith("fold_"))
    not_done = [k for k in folds if status[k]["status"] not in ("success", "skipped")]
    if not folds or not_done:
        raise RuntimeError(f"{out}: can't score, these folds are not done: {not_done or 'all'}")

    oof = pd.concat([pd.read_parquet(out / f"{k}.parquet") for k in folds])
    # same row order as the manifest file, so runs can be compared row by row
    oof = oof.sort_values("row").drop(columns="row").reset_index(drop=True)
    cols = [c for c in oof.columns if c.startswith("p_")]
    probs, y, w = oof[cols].to_numpy(), oof["target"].to_numpy(), oof["weight"].to_numpy()

    fold_loss = {}
    for k in folds:
        part = oof["fold"] == int(k.split("_")[1])
        fold_loss[int(k.split("_")[1])] = log_loss(probs[part], y[part], w[part])

    run = load_json(out / "run.json")
    metrics = {
        "name": cfg["name"],
        "seed": seed,
        "cv_log_loss": log_loss(probs, y, w),
        "fold_log_loss": fold_loss,
        "n_rows": len(oof),
        "duration_s": round(sum(status[k].get("seconds", 0) for k in folds), 1),
        "git_commit": run.get("git_commit", git_commit()),
        "finished_at": now(),
        "model": cfg["model"],
    }
    save_parquet(oof, out / "oof.parquet")
    save_json(metrics, out / "metrics.json")
    log.info("%s seed %d: cv log loss %.4f", cfg["name"], seed, metrics["cv_log_loss"])
    return metrics


def evaluate_test(cfg, seed):
    # the only place that reads the test labels. run it once, at the end
    table = load_train(cfg)
    test = load_test(cfg, table)
    labels = load_test_labels(cfg, test)
    out = run_folder(cfg, seed)
    preds = pd.read_parquet(out / "test_pred.parquet").set_index("sequence_id")
    probs = preds.loc[test.sequence_ids, prob_columns(table.classes)].to_numpy()
    losses = nll(probs, labels)
    low, high = bootstrap_mean(losses, seed=seed)
    metrics = {"name": cfg["name"], "seed": seed, "test_log_loss": float(losses.mean()),
               "ci95": [low, high], "n": len(losses), "git_commit": git_commit(), "finished_at": now()}
    save_json(metrics, out / "test_metrics.json")
    log.warning("test labels were used. report this number, don't tune on it")
    return metrics


def compare_runs(run_a, run_b, n_boot=2000):
    # paired bootstrap of (A - B), resampling whole sequences
    a = pd.read_parquet(Path(run_a) / "oof.parquet")
    b = pd.read_parquet(Path(run_b) / "oof.parquet")
    if not a[KEY].equals(b[KEY]):
        raise ValueError("the two runs were scored on different rows")
    cols = [c for c in a.columns if c.startswith("p_")]
    y = a["target"].to_numpy()
    return paired_bootstrap(nll(a[cols].to_numpy(), y), nll(b[cols].to_numpy(), y),
                            groups=a["sequence_id"].to_numpy(), weights=a["weight"].to_numpy(),
                            n_boot=n_boot)


def summarize(output_dir, results_dir):
    # every run's metrics.json -> results/experiments.csv (the experiment log) and summary.csv
    paths = sorted(Path(output_dir).glob("*/seed_*/metrics.json"))
    if not paths:
        raise FileNotFoundError(f"no metrics.json under {output_dir}")
    runs = pd.DataFrame([json.loads(p.read_text()) for p in paths])
    runs = runs[["name", "seed", "cv_log_loss", "n_rows", "duration_s", "git_commit", "finished_at"]]
    summary = (runs.groupby("name")["cv_log_loss"]
               .agg(cv_log_loss_mean="mean", cv_log_loss_std="std", n_seeds="count")
               .sort_values("cv_log_loss_mean").reset_index())
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    runs.sort_values(["name", "seed"]).to_csv(Path(results_dir) / "experiments.csv", index=False)
    summary.to_csv(Path(results_dir) / "summary.csv", index=False)
    return summary


def seed_average(output_dir, name, filename="oof.parquet"):
    # average the probabilities of all seeds of one experiment
    paths = sorted((Path(output_dir) / name).glob(f"seed_*/{filename}"))
    if not paths:
        raise FileNotFoundError(f"no {filename} for {name!r} under {output_dir}")
    frames = [pd.read_parquet(p) for p in paths]
    cols = [c for c in frames[0].columns if c.startswith("p_")]
    for f in frames[1:]:
        if not f[KEY].equals(frames[0][KEY]):
            raise ValueError(f"seeds of {name!r} were scored on different rows")
    probs = np.mean([f[cols].to_numpy() for f in frames], axis=0)
    return frames[0].drop(columns=cols), probs, [c.removeprefix("p_") for c in cols], len(paths)
