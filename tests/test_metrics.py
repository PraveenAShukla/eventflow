import numpy as np
import pytest

from eventflow.metrics import check_probabilities, log_loss, paired_bootstrap, per_class_log_loss


def test_uniform_log_loss_is_log_n_classes():
    probs = np.full((10, 14), 1 / 14)
    assert log_loss(probs, np.arange(10) % 14) == pytest.approx(np.log(14))


def test_weights_change_the_average():
    probs = np.array([[0.9, 0.1], [0.5, 0.5]])
    targets = np.array([0, 0])
    assert log_loss(probs, targets, weights=[1, 0]) == pytest.approx(-np.log(0.9))


def test_check_probabilities_rejects_bad_rows():
    with pytest.raises(ValueError):
        check_probabilities(np.array([[0.7, 0.7]]), 2)


def test_per_class_shares_sum_to_one():
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(4), size=50)
    table = per_class_log_loss(probs, rng.integers(0, 4, 50), list("abcd"))
    assert table["loss_share"].sum() == pytest.approx(1.0)
    assert table["weight_share"].sum() == pytest.approx(1.0)


def test_paired_bootstrap_detects_a_clear_winner():
    rng = np.random.default_rng(0)
    worse = rng.uniform(1.0, 2.0, 400)
    better = worse - 0.3
    result = paired_bootstrap(better, worse, groups=np.arange(400) // 4)
    assert result["mean_diff"] == pytest.approx(-0.3)
    assert result["ci_high"] < 0
    assert result["p_a_better"] == 1.0
