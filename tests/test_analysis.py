import numpy as np
import pandas as pd
import pytest

from eventflow import analysis
from eventflow.evaluate import evaluate_cv
from eventflow.runner import run_cv, run_folder


def test_error_analysis_writes_tables(cfg):
    run = {**cfg, "name": "a_transition", "model": {"type": "transition"}}
    run_cv(run, 0)
    evaluate_cv(run, 0)
    out = run_folder(run, 0)
    summary = analysis.analyze_run(out)
    assert 0 <= summary["ece"] <= 1
    assert pd.read_csv(out / "analysis_per_class.csv")["loss_share"].sum() == pytest.approx(1.0)
    assert (out / "analysis_confusion.csv").exists()


def test_perfectly_calibrated_has_zero_ece():
    probs = np.array([[1.0, 0.0], [0.0, 1.0]])
    _, ece = analysis.reliability_table(probs, np.array([0, 1]), np.ones(2))
    assert ece == pytest.approx(0.0)
