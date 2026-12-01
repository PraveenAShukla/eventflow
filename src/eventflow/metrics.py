import numpy as np
import pandas as pd

FLOOR = 1e-15  # so log(0) never happens


def check_probabilities(probs, n_classes, atol=1e-6):
    if probs.ndim != 2 or probs.shape[1] != n_classes:
        raise ValueError(f"expected shape (n, {n_classes}), got {probs.shape}")
    if not np.all(np.isfinite(probs)) or np.any(probs < 0):
        raise ValueError("probabilities must be finite and >= 0")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=atol):
        raise ValueError("every row of probabilities must sum to 1")


def nll(probs, targets):
    # -log(probability given to the true class), one value per row
    p_true = probs[np.arange(len(targets)), np.asarray(targets)]
    return -np.log(np.clip(p_true, FLOOR, 1.0))


def log_loss(probs, targets, weights=None):
    return float(np.average(nll(probs, targets), weights=weights))


def per_class_log_loss(probs, targets, classes, weights=None):
    weights = np.ones(len(targets)) if weights is None else np.asarray(weights)
    df = pd.DataFrame({"target": targets, "w": weights, "wl": weights * nll(probs, targets)})
    g = df.groupby("target")[["w", "wl"]].sum()
    return pd.DataFrame({
        "event": np.asarray(classes)[g.index],
        "weight_share": g["w"] / g["w"].sum(),
        "mean_log_loss": g["wl"] / g["w"],
        "loss_share": g["wl"] / g["wl"].sum(),
    }).reset_index(drop=True)


def bootstrap_mean(losses, n_boot=2000, seed=0):
    # 95% interval for the mean loss
    rng = np.random.default_rng(seed)
    means = np.array([losses[rng.integers(0, len(losses), len(losses))].mean()
                      for _ in range(n_boot)])
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def paired_bootstrap(loss_a, loss_b, groups, weights=None, n_boot=2000, seed=0):
    """Bootstrap of mean(loss_a - loss_b), resampling whole sequences (groups).

    Negative means A is better. p_a_better = share of resamples where A wins.
    """
    weights = np.ones(len(loss_a)) if weights is None else np.asarray(weights)
    df = pd.DataFrame({"g": groups, "w": weights, "wd": weights * (loss_a - loss_b)})
    per_group = df.groupby("g")[["w", "wd"]].sum().to_numpy()
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for start in range(0, n_boot, 200):
        stop = min(start + 200, n_boot)
        draws = rng.integers(0, len(per_group), size=(stop - start, len(per_group)))
        totals = per_group[draws].sum(axis=1)
        diffs[start:stop] = totals[:, 1] / totals[:, 0]
    observed = per_group[:, 1].sum() / per_group[:, 0].sum()
    low, high = np.quantile(diffs, [0.025, 0.975])
    return {"mean_diff": float(observed), "ci_low": float(low), "ci_high": float(high),
            "p_a_better": float(np.mean(diffs < 0))}
