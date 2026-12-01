"""Hyperparameter search with Optuna (TPE) on a few folds.

The search space is in the config under tuning.space, e.g.

    tuning:
      folds: [0, 1]
      trials: 40
      space:
        model.params.params.num_leaves: {type: int, low: 15, high: 255, log: true}

Trials go into a journal file, so a search that gets killed picks up where it stopped.
The best settings are written to best.yaml, copied into a *_tuned.yaml config and then run
on all 5 folds with fresh seeds (the best trial's own score is too optimistic to report).
"""

import copy
import logging
from pathlib import Path

import optuna

from eventflow.config import set_key
from eventflow.data import load_train
from eventflow.metrics import log_loss
from eventflow.runner import run_fold
from eventflow.splits import load_manifest
from eventflow.utils import save_yaml, seed_everything

log = logging.getLogger(__name__)


def run_tuning(cfg, seed=0):
    spec = cfg["tuning"]
    folds = list(spec.get("folds", [0, 1]))
    seed_everything(seed)
    table = load_train(cfg)  # loaded once, features get cached on it between trials
    manifest = load_manifest(cfg, table)

    out = Path(cfg["output_dir"]) / "tuning" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    storage = optuna.storages.JournalStorage(
        optuna.storages.journal.JournalFileBackend(str(out / "journal.log")))
    study = optuna.create_study(study_name=cfg["name"], storage=storage, load_if_exists=True,
                                direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True))

    def objective(trial):
        trial_cfg = copy.deepcopy(cfg)
        for key, dist in spec["space"].items():
            set_key(trial_cfg, key, suggest(trial, key, dist))
        total, weight = 0.0, 0.0
        for fold in folds:
            preds, _ = run_fold(trial_cfg, table, manifest, fold, seed)
            probs = preds[[c for c in preds.columns if c.startswith("p_")]].to_numpy()
            total += log_loss(probs, preds["target"], preds["weight"]) * preds["weight"].sum()
            weight += preds["weight"].sum()
        log.info("trial %d: log loss %.4f", trial.number, total / weight)
        return total / weight

    left = int(spec.get("trials", 40)) - len(study.trials)
    if left > 0:
        study.optimize(objective, n_trials=left)

    trials = study.trials_dataframe()
    trials.to_csv(out / "trials.csv", index=False)
    best = {key: study.best_params[key] for key in spec["space"]}
    save_yaml({"best_log_loss": study.best_value, "overrides": best}, out / "best.yaml")
    log.info("best log loss %.4f with %s", study.best_value, best)
    return trials


def suggest(trial, name, dist):
    kind = dist["type"]
    if kind == "float":
        return trial.suggest_float(name, dist["low"], dist["high"], log=dist.get("log", False))
    if kind == "int":
        return trial.suggest_int(name, dist["low"], dist["high"], log=dist.get("log", False))
    if kind == "categorical":
        return trial.suggest_categorical(name, dist["choices"])
    raise ValueError(f"unknown distribution type {kind!r} for {name}")
