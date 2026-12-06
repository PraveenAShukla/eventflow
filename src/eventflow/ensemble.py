"""Final blend: combine saved predictions of a few experiments into one.

blend logits = sum_m w_m * log p_m + b      (w_m >= 0, b = one bias per class)

Weights are fitted by minimising log loss. The score we report is nested: the weights used
for fold k are fitted on the other folds only, so they never see the rows they're scored on.
Only reads saved prediction files, no model is retrained.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from eventflow.evaluate import seed_average
from eventflow.metrics import log_loss
from eventflow.runner import KEY, prob_columns
from eventflow.utils import git_commit, now, save_json, save_parquet

log = logging.getLogger(__name__)

FLOOR = 1e-12


class LogLinearBlend:
    def __init__(self, class_bias=True):
        self.class_bias = class_bias

    def fit(self, members, y, w):
        logs = log_stack(members)
        n_members, _, n_classes = logs.shape
        # weights are exp(raw) so they stay positive, start them all equal
        raw = torch.full((n_members,), float(np.log(1.0 / n_members)), dtype=torch.float64)
        bias = torch.zeros(n_classes, dtype=torch.float64)
        params = [raw.requires_grad_()] + ([bias.requires_grad_()] if self.class_bias else [])
        y = torch.as_tensor(y)
        w = torch.as_tensor(w, dtype=torch.float64)
        opt = torch.optim.LBFGS(params, max_iter=500, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            logits = torch.einsum("m,mnc->nc", raw.exp(), logs) + bias
            loss = -(torch.log_softmax(logits, dim=1)[torch.arange(len(y)), y] * w).sum() / w.sum()
            loss.backward()
            return loss

        opt.step(closure)
        self.weights = raw.detach().exp().numpy()
        self.bias = bias.detach().numpy()
        return self

    def predict(self, members):
        logits = np.einsum("m,mnc->nc", self.weights, log_stack(members).numpy()) + self.bias
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        return probs / probs.sum(axis=1, keepdims=True)


def log_stack(members):
    return torch.as_tensor(np.log(np.clip(np.stack(members), FLOOR, 1.0)))


def nested_blend(members, y, w, folds, class_bias):
    out = np.zeros_like(members[0])
    for fold in np.unique(folds):
        test = folds == fold
        blend = LogLinearBlend(class_bias).fit([p[~test] for p in members], y[~test], w[~test])
        out[test] = blend.predict([p[test] for p in members])
    return out


def run_ensemble(cfg):
    names = list(cfg["ensemble"]["members"])
    class_bias = bool(cfg["ensemble"].get("class_bias", True))
    output_dir = Path(cfg["output_dir"])

    members = [seed_average(output_dir, name) for name in names]
    index, _, classes, _ = members[0]
    for name, (other, _, _, _) in zip(names, members):
        if not other[KEY].equals(index[KEY]):
            raise ValueError(f"{name!r} was scored on different rows")
    probs = [m[1] for m in members]
    y, w, folds = index["target"].to_numpy(), index["weight"].to_numpy(), index["fold"].to_numpy()

    blended = nested_blend(probs, y, w, folds, class_bias)
    without = {}
    if len(names) > 1:
        for i, name in enumerate(names):
            rest = [p for j, p in enumerate(probs) if j != i]
            without[name] = log_loss(nested_blend(rest, y, w, folds, class_bias), y, w)
    final = LogLinearBlend(class_bias).fit(probs, y, w)

    metrics = {
        "name": cfg["name"],
        "seed": 0,
        "cv_log_loss": log_loss(blended, y, w),
        "member_cv_log_loss": {n: log_loss(p, y, w) for n, p in zip(names, probs)},
        "member_seeds": {n: m[3] for n, m in zip(names, members)},
        "cv_log_loss_without": without,
        "member_weights": dict(zip(names, final.weights.round(4).tolist())),
        "class_bias": dict(zip(classes, final.bias.round(4).tolist())),
        "n_rows": len(index),
        "git_commit": git_commit(),
        "finished_at": now(),
    }
    out = output_dir / cfg["name"] / "seed_0"
    frame = pd.concat([index.reset_index(drop=True),
                       pd.DataFrame(blended, columns=prob_columns(classes))], axis=1)
    save_parquet(frame, out / "oof.parquet")
    save_json(metrics, out / "metrics.json")
    log.info("%s: nested cv log loss %.4f", cfg["name"], metrics["cv_log_loss"])

    # blend the test predictions too, if every member has them
    try:
        test = [seed_average(output_dir, name, "test_pred.parquet") for name in names]
    except FileNotFoundError:
        log.info("not every member has test predictions, skipping the test blend")
        return metrics
    test_index = test[0][0]
    test_probs = final.predict([t[1] for t in test])
    frame = pd.concat([test_index.reset_index(drop=True),
                       pd.DataFrame(test_probs, columns=prob_columns(classes))], axis=1)
    save_parquet(frame, out / "test_pred.parquet")
    return metrics


def add_command(add, name, help_text):
    # called by cli.py to add `eventflow ensemble`
    import json

    from eventflow.config import load_config

    def run(args):
        print(json.dumps(run_ensemble(load_config(args.config, args.set, machine=args.machine)), indent=2))

    add(name, run, help_text)
