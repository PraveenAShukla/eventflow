import numpy as np
import pandas as pd

from eventflow import ensemble
from eventflow.evaluate import evaluate_cv, evaluate_test
from eventflow.runner import fit_test, run_cv, run_folder


def test_blend_weights_are_learned():
    # member 0 is right, member 1 is noise: the blend should trust member 0 more
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 300)
    good = np.full((300, 3), 0.1)
    good[np.arange(300), y] = 0.8
    noise = rng.dirichlet(np.ones(3), 300)
    blend = ensemble.LogLinearBlend().fit([good, noise], y, np.ones(300))
    assert blend.weights[0] > blend.weights[1] >= 0
    assert np.allclose(blend.predict([good, noise]).sum(axis=1), 1.0)


def test_ensemble_nested_cv_and_test_blend(cfg):
    names = ["e_transition", "e_ngram"]
    specs = [{"type": "transition"}, {"type": "ngram", "params": {"order": 3}}]
    for name, spec in zip(names, specs):
        run = {**cfg, "name": name, "model": spec}
        run_cv(run, 0)
        evaluate_cv(run, 0)
        fit_test(run, seed=0)
    blend = {**cfg, "name": "e_blend", "ensemble": {"members": names, "class_bias": True}}
    metrics = ensemble.run_ensemble(blend)
    assert set(metrics["cv_log_loss_without"]) == set(names)
    assert all(w >= 0 for w in metrics["member_weights"].values())
    oof = pd.read_parquet(run_folder(blend, 0) / "oof.parquet")
    assert np.allclose(oof[[c for c in oof.columns if c.startswith("p_")]].sum(axis=1), 1.0)
    assert np.isfinite(evaluate_test(blend, seed=0)["test_log_loss"])
