# end to end on the small data slice with simple fake models: cv -> evaluate -> compare -> test
import json
from pathlib import Path

import helpers  # noqa: F401  (registers the fake test models)
import numpy as np
import pandas as pd
import pytest

from eventflow import tuning
from eventflow.cli import main
from eventflow.data import load_test, load_train
from eventflow.evaluate import compare_runs, evaluate_cv, evaluate_test, summarize
from eventflow.runner import fit_test, run_cv, run_folder


def with_model(cfg, name, spec):
    return {**cfg, "name": name, "model": spec}


def cv(cfg, name, spec, seed=0):
    run = with_model(cfg, name, spec)
    run_cv(run, seed)
    return evaluate_cv(run, seed)


def test_cv_writes_files_in_manifest_order(cfg):
    uniform = cv(cfg, "p_uniform", {"type": "test_uniform"})
    prior = cv(cfg, "p_prior", {"type": "test_prior"})
    assert uniform["cv_log_loss"] == pytest.approx(np.log(14), abs=1e-9)
    assert prior["cv_log_loss"] < uniform["cv_log_loss"]

    out = run_folder(with_model(cfg, "p_prior", {}), 0)
    oof = pd.read_parquet(out / "oof.parquet")
    assert len(oof) == prior["n_rows"]
    # oof rows are in the same order as the manifest file
    manifest = pd.read_csv(cfg["cv"]["manifest_path"])
    assert oof["sequence_id"].tolist() == manifest["sequence_id"].tolist()
    assert oof["cutoff"].tolist() == manifest["cutoff"].tolist()
    assert json.loads((out / "metrics.json").read_text())["cv_log_loss"] == prior["cv_log_loss"]
    assert (out / "config.yaml").exists()


def test_compare_and_summarize(cfg, tmp_path):
    cv(cfg, "p_u", {"type": "test_uniform"})
    cv(cfg, "p_p", {"type": "test_prior"})
    out = cfg["output_dir"]
    result = compare_runs(f"{out}/p_p/seed_0", f"{out}/p_u/seed_0", n_boot=200)
    assert result["ci_low"] <= result["mean_diff"] <= result["ci_high"]
    summary = summarize(out, tmp_path / "results")
    assert {"p_u", "p_p"} <= set(summary["name"])
    assert (tmp_path / "results" / "experiments.csv").exists()


def test_fit_and_evaluate_test(cfg):
    run = with_model(cfg, "p_prior_test", {"type": "test_prior"})
    assert fit_test(run, seed=0)["test"]["status"] == "success"
    preds = pd.read_parquet(run_folder(run, 0) / "test_pred.parquet")
    test = load_test(run, load_train(run))
    assert preds["sequence_id"].tolist() == list(test.sequence_ids)
    metrics = evaluate_test(run, seed=0)
    assert metrics["ci95"][0] <= metrics["test_log_loss"] <= metrics["ci95"][1]


def test_cli_make_jobs(tmp_path):
    out = tmp_path / "jobs.txt"
    main(["make-jobs", "--configs", "a.yaml", "b.yaml", "--seeds", "0", "1", "--out", str(out)])
    lines = out.read_text().splitlines()
    assert lines[0] == "eventflow cv --config a.yaml --seed 0"
    assert len(lines) == 4


def test_tuning_runs_trials_and_writes_best(cfg):
    tune_cfg = {**cfg, "name": "p_tune", "model": {"type": "test_uniform"},
                "tuning": {"folds": [0], "trials": 3,
                           "space": {"model.params.alpha": {"type": "float", "low": 0.1, "high": 2.0}}}}
    assert len(tuning.run_tuning(tune_cfg)) == 3
    assert (Path(cfg["output_dir"]) / "tuning" / "p_tune" / "best.yaml").exists()
