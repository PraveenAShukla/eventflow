"""Generating whole event sequences (brief 4.4).

We train a GRU on event types and time gaps only (sensors don't exist for generated
steps), then from real held-out prefixes of 100 events we sample 50 more events, 20 times
each, and compare them with what really happened (see diagnostics.py).

To know what "good" looks like we also score some dumb generators:
  baseline_unigram       - events drawn from the overall frequencies
  baseline_markov1       - first order markov chain from the last prefix event
  baseline_shuffled_real - the real continuation, shuffled
  baseline_train_window  - a random window copied from a training sequence
  real_reference         - real continuations of other prefixes (the noise floor)
"""

import logging
import math
import os

import numpy as np
import pandas as pd
import torch

from eventflow.data import load_train
from eventflow.diagnostics import bootstrap_js, examples_markdown, novelty, score_rollouts, training_ngrams
from eventflow.features import SeqIndex
from eventflow.metrics import log_loss
from eventflow.models import build_model
from eventflow.models.baselines import event_pairs
from eventflow.models.sequence_data import to_batch
from eventflow.runner import run_folder
from eventflow.splits import load_manifest
from eventflow.utils import git_commit, save_json, save_text, seed_everything

log = logging.getLogger(__name__)

DEFAULTS = {
    "holdout_fold": 0,
    "prefix_length": 100,
    "horizon": 50,
    "n_prefixes": 200,
    "samples_per_prefix": 20,
    "settings": [
        {"name": "sample_t1.0", "temperature": 1.0, "top_p": 1.0},
        {"name": "sample_t0.8", "temperature": 0.8, "top_p": 1.0},
        {"name": "nucleus_p0.9", "temperature": 1.0, "top_p": 0.9},
        {"name": "greedy", "temperature": 0.0, "top_p": 1.0},
    ],
    "novelty_n": 8,
    "n_boot": 200,
}


def run_generation(cfg, seed):
    seed_everything(seed)
    g = {**DEFAULTS, **cfg.get("generation", {})}
    rng = np.random.default_rng(seed)
    table = load_train(cfg)
    manifest = load_manifest(cfg, table)

    # train on every fold except the holdout one, take prefixes from the holdout fold
    fold_of = manifest.groupby("sequence_id")["fold"].first()
    train_ids = fold_of.index[fold_of != g["holdout_fold"]].to_numpy()
    held_out = fold_of.index[fold_of == g["holdout_fold"]].to_numpy()
    long_enough = table.lengths[table.locate(held_out)] >= g["prefix_length"] + g["horizon"]
    candidates = rng.permutation(held_out[long_enough])
    chosen = candidates[:g["n_prefixes"]]
    reference = candidates[g["n_prefixes"]:2 * g["n_prefixes"]]

    model = build_model(cfg["model"]).fit(table.subset(train_ids), rng)
    if getattr(model, "net", None) is None or model.net.time_head is None:
        raise TypeError("generation needs a sequence model with time_components > 0")
    val = manifest[manifest["fold"] == g["holdout_fold"]]
    model_loss = log_loss(model.predict_proba(table, val), val["target"], val["weight"])

    n, H, S = len(chosen), g["horizon"], g["samples_per_prefix"]
    prefix = windows(table, chosen, 0, g["prefix_length"])
    real = windows(table, chosen, g["prefix_length"], H)

    samples = {}
    for s in g["settings"]:
        samples[s["name"]] = sample_continuations(model, *prefix, H, S, s["temperature"],
                                                  s["top_p"], seed)
    base = Baselines(table, train_ids, H, S, rng)
    samples["baseline_unigram"] = base.unigram(n)
    samples["baseline_markov1"] = base.markov(prefix[0][:, -1])
    samples["baseline_shuffled_real"] = base.shuffled(real)
    samples["baseline_train_window"] = base.training_windows(n)
    ref_ev, ref_gaps = windows(table, reference, g["prefix_length"], H)
    samples["real_reference"] = (ref_ev[:, None, :], ref_gaps[:, None, :])  # 1 sample each

    seen = training_ngrams(table, train_ids, g["novelty_n"], table.n_classes)
    rows = []
    for name, rollouts in samples.items():
        rows.append({"generator": name,
                     **score_rollouts(real, rollouts, table.n_classes, seen, g["novelty_n"])})
        log.info("generated %s", name)
    metrics = pd.DataFrame(rows)
    intervals = pd.DataFrame([
        {"generator": s["name"],
         **bootstrap_js(real[0], samples[s["name"]][0], table.n_classes, g["n_boot"], rng)}
        for s in g["settings"]])

    out = run_folder(cfg, seed)
    save_text(metrics.to_csv(index=False), out / "generation_metrics.csv")
    save_text(intervals.to_csv(index=False), out / "generation_bootstrap.csv")
    first = g["settings"][0]["name"]
    save_text(examples_markdown(table.classes, prefix[0], real[0], samples[first][0]),
              out / "generation_examples.md")
    tmp = out / f"rollouts.{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp, prefix_events=prefix[0], real_events=real[0],
                        **{f"{name}_events": r[0] for name, r in samples.items()})
    os.replace(tmp, out / "rollouts.npz")
    save_json({
        "name": cfg["name"],
        "seed": seed,
        "generator_next_event_log_loss": model_loss,
        "real_continuation_novelty": novelty(real[0][:, None, :], seen, g["novelty_n"],
                                             table.n_classes),
        "n_prefixes": n,
        "samples_per_prefix": S,
        "prefix_length": g["prefix_length"],
        "horizon": H,
        "git_commit": git_commit(),
    }, out / "generation.json")
    return metrics


@torch.no_grad()
def sample_continuations(model, events, log_gaps, horizon, n_samples, temperature, top_p, seed,
                         chunk_size=512):
    # roll the model forward `horizon` steps after every prefix, n_samples times each.
    # every step feeds the prefix + everything sampled so far. temperature 0 = greedy
    net = model.net
    net.eval()
    gen = torch.Generator(device=model.device).manual_seed(seed)
    hist = np.repeat(events, n_samples, axis=0)
    gaps = np.repeat(log_gaps, n_samples, axis=0)
    out_ev, out_gaps = [], []
    for chunk in np.array_split(np.arange(len(hist)), math.ceil(len(hist) / chunk_size)):
        h, gp = hist[chunk], gaps[chunk]
        for _ in range(horizon):
            enc = model.encoder.encode_history(h, gp)
            batch = to_batch(enc.events, enc.categorical, enc.numeric, enc.log_gaps, model.device)
            state = net.hidden(batch)[:, -1]
            nxt = sample_event(net.head(state), temperature, top_p, gen)
            if temperature == 0:
                nxt_gap = net.time_head.expected(state)
            else:
                nxt_gap = net.time_head.sample(state, gen)
            h = np.concatenate([h, nxt.cpu().numpy()[:, None]], axis=1)
            gp = np.concatenate([gp, nxt_gap.cpu().numpy()[:, None]], axis=1)
        out_ev.append(h[:, -horizon:])
        out_gaps.append(gp[:, -horizon:])
    shape = (len(events), n_samples, horizon)
    return np.concatenate(out_ev).reshape(shape), np.concatenate(out_gaps).reshape(shape)


def sample_event(logits, temperature, top_p, gen):
    # one class per row, with temperature and nucleus (top-p) cut
    if temperature == 0:
        return logits.argmax(dim=-1)
    probs = torch.softmax(logits.double() / temperature, dim=-1)
    if top_p < 1.0:
        sorted_p, order = probs.sort(dim=-1, descending=True)
        keep = sorted_p.cumsum(dim=-1) - sorted_p < top_p  # top class is always kept
        probs = torch.zeros_like(probs).scatter(-1, order, sorted_p * keep)
        probs = probs / probs.sum(dim=-1, keepdim=True)
    return torch.multinomial(probs, 1, generator=gen).squeeze(-1)


class Baselines:
    # simple reference generators, fitted on training sequences only
    def __init__(self, table, train_ids, horizon, n_samples, rng):
        self.table, self.train_ids, self.rng = table, train_ids, rng
        self.horizon, self.n_samples = horizon, n_samples
        prev, nxt = event_pairs(table.subset(train_ids))
        k = table.n_classes
        self.prior = np.bincount(nxt, minlength=k) + 1.0
        self.prior /= self.prior.sum()
        counts = np.full((k, k), 1.0)
        np.add.at(counts, (prev, nxt), 1.0)
        self.trans = counts / counts.sum(axis=1, keepdims=True)
        starts, offsets = table.all_rows(train_ids)
        self.train_gaps = log_gaps(table)[(starts + offsets)[offsets > 0]]

    def shape(self, n):
        return n, self.n_samples, self.horizon

    def gaps(self, shape):
        return self.rng.choice(self.train_gaps, size=shape)

    def unigram(self, n):
        shape = self.shape(n)
        events = self.rng.choice(len(self.prior), size=shape, p=self.prior)
        return events, self.gaps(shape)

    def markov(self, last):
        shape = self.shape(len(last))
        events = np.empty(shape, dtype=np.int64)
        cur = np.repeat(last[:, None], shape[1], axis=1)
        cdf = self.trans.cumsum(axis=1)
        for step in range(shape[2]):
            u = self.rng.random(cur.shape)[..., None]
            cur = np.minimum((u > cdf[cur]).sum(axis=-1), len(self.prior) - 1)
            events[:, :, step] = cur
        return events, self.gaps(shape)

    def shuffled(self, real):
        real_ev, real_gaps = real
        shape = self.shape(len(real_ev))
        events = np.repeat(real_ev[:, None, :], shape[1], axis=1).copy()
        gaps = np.repeat(real_gaps[:, None, :], shape[1], axis=1).copy()
        for i in range(shape[0]):
            for j in range(shape[1]):
                order = self.rng.permutation(shape[2])
                events[i, j], gaps[i, j] = events[i, j, order], gaps[i, j, order]
        return events, gaps

    def training_windows(self, n):
        t, shape = self.table, self.shape(n)
        lengths = t.lengths[t.locate(self.train_ids)]
        usable = self.train_ids[lengths >= self.horizon]
        ids = self.rng.choice(usable, size=shape[0] * shape[1])
        pos = t.locate(ids)
        offsets = (self.rng.random(len(ids)) * (t.lengths[pos] - self.horizon + 1)).astype(np.int64)
        rows = (t.starts[pos] + offsets)[:, None] + np.arange(self.horizon)
        return t.event_codes[rows].reshape(shape), log_gaps(t)[rows].reshape(shape)


def windows(table, ids, offset, length):
    # events and log gaps from position offset to offset + length of each sequence
    rows = table.starts[table.locate(ids)][:, None] + offset + np.arange(length)
    return table.event_codes[rows], log_gaps(table)[rows]


def log_gaps(table):
    if "log_gaps" not in table.cache:
        idx = SeqIndex(table)
        time = table.frame[table.schema.time].to_numpy(float)
        gap = np.nan_to_num(time - idx.lag(time, 1, np.nan), nan=0.0)
        table.cache["log_gaps"] = np.log1p(np.maximum(gap, 0.0))
    return table.cache["log_gaps"]


def add_command(add, name, help_text):
    # called by cli.py to add `eventflow generate`
    from eventflow.config import load_config

    def run(args):
        cfg = load_config(args.config, args.set, machine=args.machine)
        for seed in args.seed:
            print(run_generation(cfg, seed).to_string(index=False, float_format="%.4f"))

    add(name, run, help_text, seeds=True)
