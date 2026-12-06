import numpy as np

from eventflow import diagnostics, rollout
from eventflow.runner import run_folder


def test_js_divergence_basics():
    a = diagnostics.ngram_counts(np.array([[0, 1, 0, 1]]), 1, 3)
    b = diagnostics.ngram_counts(np.array([[2, 2, 2, 2]]), 1, 3)
    assert diagnostics.js_divergence(a, a) == 0
    assert np.isclose(diagnostics.js_divergence(a, b), 1.0)  # nothing in common = 1 bit


def test_generation_rollouts_and_diagnostics(cfg):
    gen_cfg = {
        **cfg, "name": "g_gen",
        "schema": {**cfg["schema"], "categorical": [], "numeric": []},
        "model": {"type": "sequence", "params": {
            "backbone_params": {"hidden_size": 16, "num_layers": 1}, "d_model": 16, "epochs": 1,
            "valid_min_prefix": 20, "valid_max_prefix": 60, "time_components": 2,
            "position_input": True}},
        "generation": {"prefix_length": 30, "horizon": 12, "n_prefixes": 6,
                       "samples_per_prefix": 3, "n_boot": 5},
    }
    m = rollout.run_generation(gen_cfg, seed=0).set_index("generator")
    assert {"sample_t1.0", "greedy", "baseline_shuffled_real", "real_reference"} <= set(m.index)
    # shuffling keeps the event mix but breaks the order
    assert m.loc["baseline_shuffled_real", "js_unigram"] < 1e-9 < m.loc["baseline_shuffled_real", "js_bigram"]
    assert m.loc["greedy", "duplicate_rate"] == 1.0
    no_w1 = m.drop(columns="w1_log_gap")
    assert ((no_w1 >= 0) & (no_w1 <= 1)).all().all()
    assert (run_folder(gen_cfg, 0) / "rollouts.npz").exists()
