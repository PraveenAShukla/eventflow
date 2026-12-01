"""The shared runner. Every model is trained and scored through here, the same way.

One "item" is one fold of one experiment (or the final test fit). For every item we
fit, predict, save the predictions right away and write down a status:
success, skipped (done in an earlier run), infeasible or error.
If the run crashes, running it again continues from the folds that are not done.
"""

import logging
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from eventflow.data import load_test, load_train, test_queries
from eventflow.metrics import check_probabilities
from eventflow.models import Infeasible, build_model
from eventflow.splits import cv_settings, fold_split, load_manifest
from eventflow.utils import (
    code_hash,
    dict_hash,
    file_hash,
    git_commit,
    load_json,
    now,
    save_json,
    save_parquet,
    save_text,
    save_yaml,
    seed_everything,
)

log = logging.getLogger(__name__)

KEY = ["sequence_id", "cutoff"]
DONE = ("success", "skipped")


class RunChanged(Exception):
    pass


class LeakageError(Exception):
    pass


def run_folder(cfg, seed):
    return Path(cfg["output_dir"]) / cfg["name"] / f"seed_{seed}"


def prob_columns(classes):
    return [f"p_{c}" for c in classes]


def run_cv(cfg, seed, restart=False):
    seed_everything(seed)
    table = load_train(cfg)
    manifest = load_manifest(cfg, table)
    out = run_folder(cfg, seed)
    if restart:
        clear_run(out)
    check_hashes(cfg, seed, out)
    status = read_status(out)

    for fold in sorted(manifest["fold"].unique()):
        item = f"fold_{fold}"
        if status.get(item, {}).get("status") in DONE and (out / f"{item}.parquet").exists():
            status[item]["status"] = "skipped"
            log.info("%s seed %d %s: already done, skipping", cfg["name"], seed, item)
            save_json(status, out / "status.json")
            continue

        started = time.perf_counter()
        try:
            preds, model = run_fold(cfg, table, manifest, fold, seed)
            save_parquet(preds, out / f"{item}.parquet")
            for name, frame in model.diagnostics().items():
                save_parquet(frame, out / f"{name}_{item}.parquet")
            status[item] = {"status": "success"}
        except Infeasible as err:
            status[item] = {"status": "infeasible", "reason": str(err)}
        except Exception as err:  # keep going with the next fold, but keep the traceback
            save_text(traceback.format_exc(), out / f"{item}_error.txt")
            status[item] = {"status": "error", "reason": f"{type(err).__name__}: {err}"}
        status[item]["seconds"] = round(time.perf_counter() - started, 1)
        status[item]["finished_at"] = now()
        save_json(status, out / "status.json")
        log.info("%s seed %d %s: %s", cfg["name"], seed, item, status[item]["status"])

    save_yaml(cfg, out / "config.yaml")
    return status


def run_fold(cfg, table, manifest, fold, seed):
    train_ids, is_val = fold_split(manifest, fold)
    rng = np.random.default_rng([seed, fold])

    # the model only gets the training sequences, validation ones are not in its table
    model = build_model(cfg["model"]).fit(table.subset(train_ids), rng)

    queries = manifest.loc[is_val, KEY]  # no target column, so no answers in the input
    probs = model.predict_proba(table, queries)
    check_probabilities(probs, table.n_classes)
    check_no_peeking(model, table, queries, seed)

    # keep the manifest row number so the evaluator can put all folds back in manifest order
    rows = manifest.loc[is_val].reset_index().rename(columns={"index": "row"})
    preds = pd.concat([rows, pd.DataFrame(probs, columns=prob_columns(table.classes))], axis=1)
    return preds, model


def check_no_peeking(model, table, queries, seed, n=50):
    """Cheat check: change every event after the cutoff and the prediction must not change.

    We take a few validation queries, scramble their future events and sensors, and predict
    again. A fair model only looks at events before the cutoff, so nothing should move.
    """
    sample = queries.drop_duplicates("sequence_id").sample(min(n, queries["sequence_id"].nunique()),
                                                           random_state=seed)
    clean = table.subset(sample["sequence_id"])
    scrambled = scramble_future(clean, sample, seed)
    a = model.predict_proba(clean, sample)
    b = model.predict_proba(scrambled, sample)
    if not np.allclose(a, b, atol=1e-5):
        raise LeakageError("predictions changed when future events were scrambled")


def scramble_future(table, queries, seed):
    from eventflow.data import EventTable

    frame = table.frame.copy()
    rng = np.random.default_rng(seed + 12345)
    for sid, cutoff in zip(queries["sequence_id"], queries["cutoff"]):
        i = table.position[sid]
        start, length = table.starts[i], table.lengths[i]
        future = np.arange(start + cutoff, start + length)
        frame.loc[future, table.schema.event] = rng.choice(table.classes, len(future))
        for col in table.schema.numeric:
            frame.loc[future, col] = rng.normal(size=len(future))
    return EventTable(frame, table.schema, table.classes)


def fit_test(cfg, seed, restart=False):
    """Fit on every training sequence and predict the test prefixes. Never reads test labels."""
    seed_everything(seed)
    table = load_train(cfg)
    test = load_test(cfg, table)
    out = run_folder(cfg, seed)
    if restart:
        (out / "test_pred.parquet").unlink(missing_ok=True)
    check_hashes(cfg, seed, out)
    status = read_status(out)
    if status.get("test", {}).get("status") in DONE and (out / "test_pred.parquet").exists():
        status["test"]["status"] = "skipped"
        save_json(status, out / "status.json")
        return status

    started = time.perf_counter()
    try:
        train_ids = table.sequence_ids[table.lengths >= 2]
        rng = np.random.default_rng([seed, cv_settings(cfg)["n_folds"]])
        model = build_model(cfg["model"]).fit(table.subset(train_ids), rng)
        queries = test_queries(test)
        probs = model.predict_proba(test, queries)
        check_probabilities(probs, table.n_classes)
        preds = pd.concat([queries, pd.DataFrame(probs, columns=prob_columns(table.classes))], axis=1)
        save_parquet(preds, out / "test_pred.parquet")
        status["test"] = {"status": "success"}
    except Infeasible as err:
        status["test"] = {"status": "infeasible", "reason": str(err)}
    except Exception as err:
        save_text(traceback.format_exc(), out / "test_error.txt")
        status["test"] = {"status": "error", "reason": f"{type(err).__name__}: {err}"}
    status["test"]["seconds"] = round(time.perf_counter() - started, 1)
    status["test"]["finished_at"] = now()
    save_json(status, out / "status.json")
    return status


# ---- status and hashes ----

def read_status(out):
    path = out / "status.json"
    return load_json(path) if path.exists() else {}


def run_hashes(cfg, seed):
    from eventflow.data import data_path

    # machine settings (paths) are left out, so the same run can move between laptop and hpc
    portable = {k: v for k, v in cfg.items() if k not in ("output_dir", "data")}
    manifest = Path(cv_settings(cfg)["manifest_path"])
    return {
        "seed": seed,
        "data": file_hash(data_path(cfg, "train_file")) + "-" + file_hash(manifest),
        "config": dict_hash(portable),
        "code": code_hash(),
    }


def check_hashes(cfg, seed, out):
    # a half-finished run can only be resumed if data, config and code are exactly the same
    hashes = run_hashes(cfg, seed)
    path = out / "run.json"
    if path.exists():
        old = load_json(path)
        changed = [k for k in ("seed", "data", "config", "code") if old.get(k) != hashes[k]]
        if changed:
            raise RunChanged(f"{out} was made with a different {', '.join(changed)}. "
                             "Use a new experiment name or --restart.")
        return
    save_json({**hashes, "git_commit": git_commit(), "started_at": now()}, path)


def clear_run(out):
    if out.exists():
        for f in out.iterdir():
            if f.is_file():
                f.unlink()
