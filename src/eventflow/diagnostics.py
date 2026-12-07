"""How good are generated rollouts? Compare them with the real continuations.

- js_unigram / js_bigram / js_trigram: Jensen-Shannon divergence of n-gram frequencies
- js_first10 / js_last10: unigram JS on the first and last 10 steps (does it drift?)
- distinct_4: share of distinct 4-grams (diversity)
- duplicate_rate: rollouts identical to another rollout of the same prefix
- novelty: share of 8-grams never seen in training (memorisation check)
- w1_log_gap: Wasserstein-1 distance between real and generated log time gaps
"""

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance


def score_rollouts(real, gen, n_classes, seen, novelty_n):
    # real and gen are (events, log_gaps) pairs. real events: (P, H), gen events: (P, S, H)
    real_ev, real_gaps = real
    gen_ev, gen_gaps = gen
    flat = gen_ev.reshape(-1, gen_ev.shape[-1])
    edge = min(10, gen_ev.shape[-1])

    def js(a, b, n):
        return js_divergence(ngram_counts(a, n, n_classes), ngram_counts(b, n, n_classes))

    out = {
        "js_unigram": js(real_ev, flat, 1),
        "js_bigram": js(real_ev, flat, 2),
        "js_trigram": js(real_ev, flat, 3),
        "js_first10": js(real_ev[:, :edge], flat[:, :edge], 1),
        "js_last10": js(real_ev[:, -edge:], flat[:, -edge:], 1),
        "distinct_4": distinct_ngrams(flat, 4, n_classes),
        "duplicate_rate": duplicate_rate(gen_ev),
        "novelty": novelty(gen_ev, seen, novelty_n, n_classes),
        "w1_log_gap": wasserstein_distance(real_gaps.ravel(), gen_gaps.ravel()),
    }
    return {k: float(v) for k, v in out.items()}


def bootstrap_js(real_ev, gen_ev, n_classes, n_boot, rng):
    # 95% intervals for the JS numbers, resampling whole prefixes
    draws = {"js_unigram": [], "js_bigram": [], "js_trigram": []}
    n = len(real_ev)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        sample = gen_ev[idx].reshape(-1, gen_ev.shape[-1])
        for order, key in enumerate(draws, start=1):
            draws[key].append(js_divergence(ngram_counts(real_ev[idx], order, n_classes),
                                            ngram_counts(sample, order, n_classes)))
    out = {}
    for key, values in draws.items():
        out[f"{key}_low"], out[f"{key}_high"] = np.quantile(values, [0.025, 0.975])
    return out


def pack_ngrams(seqs, n, n_classes):
    # every n-gram inside each row, written as one number in base n_classes
    windows = np.lib.stride_tricks.sliding_window_view(seqs, n, axis=-1)
    weights = n_classes ** np.arange(n - 1, -1, -1, dtype=np.int64)
    return (windows.astype(np.int64) * weights).sum(axis=-1).ravel()


def ngram_counts(seqs, n, n_classes):
    values, counts = np.unique(pack_ngrams(seqs, n, n_classes), return_counts=True)
    return pd.Series(counts, index=values)


def js_divergence(p, q):
    # base 2, so it is between 0 and 1
    p, q = p.align(q, fill_value=0)
    p = p.to_numpy(float) / p.sum()
    q = q.to_numpy(float) / q.sum()
    m = 0.5 * (p + q)
    return 0.5 * (kl(p, m) + kl(q, m))


def kl(p, q):
    mask = p > 0
    return float(np.sum(p[mask] * np.log2(p[mask] / q[mask])))


def distinct_ngrams(seqs, n, n_classes):
    codes = pack_ngrams(seqs, n, n_classes)
    return len(np.unique(codes)) / len(codes)


def duplicate_rate(events):
    dup = 0
    for samples in events:  # samples of one prefix
        _, counts = np.unique(samples, axis=0, return_counts=True)
        dup += counts[counts > 1].sum()
    return dup / (events.shape[0] * events.shape[1])


def training_ngrams(table, train_ids, n, n_classes):
    # all distinct n-grams inside the training sequences
    codes = []
    for pos in table.locate(train_ids):
        s, length = table.starts[pos], table.lengths[pos]
        codes.append(pack_ngrams(table.event_codes[s:s + length][None, :], n, n_classes))
    return np.unique(np.concatenate(codes))


def novelty(events, seen, n, n_classes):
    codes = pack_ngrams(events.reshape(-1, events.shape[-1]), n, n_classes)
    return float(np.mean(~np.isin(codes, seen)))


def examples_markdown(classes, prefix_ev, real_ev, gen_ev, n_examples=3, shown=12):
    names = np.asarray(classes)
    lines = ["# Representative rollouts", ""]
    for i in range(min(n_examples, len(prefix_ev))):
        lines += [f"## Prefix {i + 1}", "",
                  f"- **Last prefix events:** {' → '.join(names[prefix_ev[i, -6:]])}",
                  f"- **Real continuation:** {' → '.join(names[real_ev[i, :shown]])}"]
        for j in range(min(3, gen_ev.shape[1])):
            lines.append(f"- **Sample {j + 1}:** {' → '.join(names[gen_ev[i, j, :shown]])}")
        lines.append("")
    return "\n".join(lines)
