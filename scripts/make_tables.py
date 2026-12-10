"""Tables for the report, computed from the run outputs (CSV in results/, LaTeX in report/).

Usage: python scripts/make_tables.py [--outputs outputs] [--results results]
                                     [--dest report/tables] [--config configs/base.yaml]
                                     [--with-test]

- ``models``: CV log loss per experiment (mean and std over seeds) and the loss of the
  seed-averaged prediction. With ``--with-test`` (only once the final model is frozen) also the
  test log loss of each experiment's seed-averaged ``test_pred.parquet``.
- ``per_class``: seed-averaged loss by true next event for the main model families.
- ``generation``: rollout diagnostics of the generator and the reference generators.
- ``ablations``: one-factor changes against their reference experiment. The difference is the
  mean over the seeds both runs share; the 95% interval comes from a paired bootstrap over
  validation sequences of the seed-averaged per-row loss difference.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eventflow.config import load_config
from eventflow.data import load_test, load_test_labels, load_train
from eventflow.metrics import log_loss, nll, paired_bootstrap

MODELS = {
    "transition": ("Markov transition table", "baseline"),
    "logreg": ("Logistic regression (last event)", "baseline"),
    "ngram_kn5": ("Kneser--Ney 5-gram", "$n$-gram"),
    "lgbm": ("LightGBM", "GBDT"),
    "lgbm_tuned": ("LightGBM (tuned)", "GBDT"),
    "gru": ("GRU", "sequence"),
    "gru_tuned": ("GRU (tuned)", "sequence"),
    "transformer": ("Transformer", "sequence"),
    "transformer_tuned": ("Transformer (tuned)", "sequence"),
    "ensemble_final": ("Log-linear ensemble", "ensemble"),
}

PER_CLASS_MODELS = ("ngram_kn5", "lgbm_tuned", "gru_tuned", "transformer_tuned", "ensemble_final")

GENERATORS = {
    "sample_t1.0": "GRU, sampling $T{=}1$",
    "sample_t0.8": "GRU, sampling $T{=}0.8$",
    "nucleus_p0.9": "GRU, nucleus $p{=}0.9$",
    "greedy": "GRU, greedy",
    "baseline_markov1": "Markov chain (order 1)",
    "baseline_unigram": "i.i.d.\\ event frequencies",
    "baseline_shuffled_real": "real continuation, shuffled",
    "baseline_train_window": "copied training window",
    "real_reference": "other real continuations",
}

# (reference experiment, ablation experiment, label)
ABLATIONS = [
    ("lgbm", "lgbm_no_history", "LightGBM: $-$ last-event lags"),
    ("lgbm", "lgbm_no_counts", "LightGBM: $-$ windowed event counts"),
    ("lgbm", "lgbm_no_recency", "LightGBM: $-$ recency / decayed counts"),
    ("lgbm", "lgbm_no_timing", "LightGBM: $-$ time-gap features"),
    ("lgbm", "lgbm_no_sensors", "LightGBM: $-$ sensor features"),
    ("lgbm", "lgbm_no_quality", "LightGBM: $-$ missingness features"),
    ("lgbm", "lgbm_no_context", "LightGBM: $-$ sequence context fields"),
    ("lgbm", "lgbm_no_ngram", "LightGBM: $-$ out-of-fold n-gram features"),
    ("lgbm", "lgbm_test_range_cutoffs", "LightGBM: train cutoffs only in 90--220"),
    ("gru", "gru_no_sensors", "GRU: $-$ sensor readings"),
    ("gru", "gru_no_fields", "GRU: $-$ categorical fields"),
    ("gru", "gru_no_time", "GRU: $-$ time gaps"),
    ("gru", "gru_events_only", "GRU: event types and gaps only"),
    ("gru", "gru_context_32", "GRU: last 32 events only"),
    ("gru", "gru_context_8", "GRU: last 8 events only"),
    ("gru", "gru_position", "GRU: + position / elapsed-time inputs"),
    ("gru", "gru_ema", "GRU: + weight EMA"),
    ("transformer", "transformer_position", "Transformer: + position / elapsed-time inputs"),
    ("transformer", "transformer_ema", "Transformer: + weight EMA"),
    ("transformer_tuned", "transformer_tuned_time_head", "Transformer (tuned): + next-gap loss"),
]


def seed_losses(outputs: Path, name: str) -> dict[int, tuple[pd.DataFrame, np.ndarray]]:
    """Per seed: the OOF frame and its per-row negative log likelihood."""
    runs = {}
    for path in sorted((outputs / name).glob("seed_*/oof.parquet")):
        frame = pd.read_parquet(path)
        columns = [c for c in frame.columns if c.startswith("p_")]
        runs[int(path.parent.name.removeprefix("seed_"))] = (
            frame,
            nll(frame[columns].to_numpy(), frame["target"].to_numpy()),
        )
    return runs


def test_labels(config: str) -> pd.Series:
    """True next event code of every test sequence (reads the held-out labels)."""
    cfg = load_config(config, [])
    test = load_test(cfg, load_train(cfg))
    return pd.Series(load_test_labels(cfg, test), index=test.sequence_ids)


def _test_loss(outputs: Path, name: str, labels: pd.Series) -> float:
    """Test log loss of the seed-averaged test predictions, if every seed has them."""
    cv_seeds = sorted((outputs / name).glob("seed_*/oof.parquet"))
    paths = sorted((outputs / name).glob("seed_*/test_pred.parquet"))
    if not paths or len(paths) != len(cv_seeds):
        return np.nan
    frames = [pd.read_parquet(p).set_index("sequence_id").loc[labels.index] for p in paths]
    columns = [c for c in frames[0].columns if c.startswith("p_")]
    probs = np.mean([f[columns].to_numpy() for f in frames], axis=0)
    return float(nll(probs, labels.to_numpy()).mean())


def model_table(outputs: Path, labels: pd.Series | None = None) -> pd.DataFrame:
    rows = []
    for name, (label, family) in MODELS.items():
        runs = seed_losses(outputs, name)
        if not runs:
            continue
        frame = next(iter(runs.values()))[0]
        weights = frame["weight"].to_numpy()
        per_seed = [float(np.average(loss, weights=weights)) for _, loss in runs.values()]
        averaged = _seed_averaged_loss(outputs, name)
        rows.append(
            {
                "name": name,
                "model": label,
                "family": family,
                "seeds": len(runs),
                "cv_mean": float(np.mean(per_seed)),
                "cv_std": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else np.nan,
                "cv_seed_averaged": averaged,
                "test": _test_loss(outputs, name, labels) if labels is not None else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _seed_averaged_loss(outputs: Path, name: str) -> float:
    frames = [pd.read_parquet(p) for p in sorted((outputs / name).glob("seed_*/oof.parquet"))]
    columns = [c for c in frames[0].columns if c.startswith("p_")]
    probs = np.mean([f[columns].to_numpy() for f in frames], axis=0)
    return log_loss(probs, frames[0]["target"].to_numpy(), frames[0]["weight"].to_numpy())


def per_class_table(outputs: Path, names: tuple[str, ...]) -> pd.DataFrame:
    """Mean log loss by true next event of each model's seed-averaged prediction."""
    columns = {}
    for name in names:
        frames = [pd.read_parquet(p) for p in sorted((outputs / name).glob("seed_*/oof.parquet"))]
        if not frames:
            continue
        probs_columns = [c for c in frames[0].columns if c.startswith("p_")]
        probs = np.mean([f[probs_columns].to_numpy() for f in frames], axis=0)
        frame = frames[0].assign(loss=nll(probs, frames[0]["target"].to_numpy()))
        frame["weighted"] = frame["loss"] * frame["weight"]
        grouped = frame.groupby("target")[["weighted", "weight"]].sum()
        columns[name] = grouped["weighted"] / grouped["weight"]
        columns["share"] = grouped["weight"] / grouped["weight"].sum()
        classes = [c.removeprefix("p_") for c in probs_columns]
    table = pd.DataFrame(columns)
    table.index = [classes[i] for i in table.index]
    return table.rename_axis("event").reset_index()


def ablation_table(outputs: Path) -> pd.DataFrame:
    rows = []
    for reference, name, label in ABLATIONS:
        ref_runs, abl_runs = seed_losses(outputs, reference), seed_losses(outputs, name)
        seeds = sorted(set(ref_runs) & set(abl_runs))
        if not seeds:
            continue
        frame = ref_runs[seeds[0]][0]
        weights = frame["weight"].to_numpy()
        ablated = np.mean([abl_runs[s][1] for s in seeds], axis=0)
        base = np.mean([ref_runs[s][1] for s in seeds], axis=0)
        test = paired_bootstrap(ablated, base, frame["sequence_id"].to_numpy(), weights)
        rows.append(
            {
                "reference": reference,
                "ablation": name,
                "label": label,
                "seeds": len(seeds),
                "reference_loss": float(np.average(base, weights=weights)),
                "ablation_loss": float(np.average(ablated, weights=weights)),
                "delta": float(np.average(ablated - base, weights=weights)),
                "ci_low": test["ci_low"],
                "ci_high": test["ci_high"],
            }
        )
    return pd.DataFrame(rows)


def generation_table(outputs: Path, name: str = "generation_gru") -> pd.DataFrame:
    path = outputs / name / "seed_0" / "generation_metrics.csv"
    if not path.exists():
        return pd.DataFrame()
    metrics = pd.read_csv(path).set_index("generator").reindex(list(GENERATORS)).dropna(how="all")
    return metrics.reset_index()


def write_generation_latex(metrics: pd.DataFrame, dest: Path) -> None:
    columns = ["js_unigram", "js_bigram", "js_trigram", "js_last10", "duplicate_rate", "novelty"]
    rows = [
        f"{GENERATORS[row['generator']]} & "
        + " & ".join(f"{row[c]:.3f}" for c in columns)
        + f" & {row['w1_log_gap']:.3f} \\\\"
        for _, row in metrics.iterrows()
    ]
    header = (
        "Generator & JS$_1$ & JS$_2$ & JS$_3$ & JS$_1$ last 10 & dup. & novel 8-grams & "
        "$W_1$ log gap"
    )
    (dest / "generation.tex").write_text(_tabular("lccccccc", header, rows))


def write_latex(models: pd.DataFrame, ablations: pd.DataFrame, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in models.itertuples():
        std = f"{row.cv_std:.4f}" if np.isfinite(row.cv_std) else "--"
        test = f"{row.test:.4f}" if np.isfinite(row.test) else "--"
        seeds = "--" if row.family == "ensemble" else row.seeds
        rows.append(
            f"{row.model} & {row.family} & {seeds} & {row.cv_mean:.4f} & {std} & "
            f"{row.cv_seed_averaged:.4f} & {test} \\\\"
        )
    header = "Model & Family & Seeds & CV mean & CV s.d. & Seed avg. & Test"
    (dest / "models.tex").write_text(_tabular("llrcccc", header, rows))

    rows = [
        f"{row.label} & {row.seeds} & {row.ablation_loss:.4f} & {_signed(row.delta)} & "
        f"[{_signed(row.ci_low)}, {_signed(row.ci_high)}] \\\\"
        for row in ablations.itertuples()
    ]
    header = r"Change & Seeds & CV & $\Delta$ & 95\% CI"
    (dest / "ablations.tex").write_text(_tabular("lcccc", header, rows))


def _signed(value: float) -> str:
    """A signed 4-decimal number in math mode (true minus sign, no "-0.0000")."""
    text = f"{value:+.4f}"
    return "$0.0000$" if text in ("+0.0000", "-0.0000") else f"${text}$"


def _tabular(columns: str, header: str, rows: list[str]) -> str:
    body = "\n".join(rows)
    return (
        f"\\begin{{tabular}}{{{columns}}}\n\\toprule\n{header} \\\\\n\\midrule\n"
        f"{body}\n\\bottomrule\n\\end{{tabular}}\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--results", default="results")
    parser.add_argument("--dest", default="report/tables")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument(
        "--with-test", action="store_true", help="add test log loss (final model frozen)"
    )
    args = parser.parse_args()
    outputs, results = Path(args.outputs), Path(args.results)
    results.mkdir(parents=True, exist_ok=True)

    models = model_table(outputs, test_labels(args.config) if args.with_test else None)
    ablations = ablation_table(outputs)
    per_class = per_class_table(outputs, PER_CLASS_MODELS)
    models.to_csv(results / "models.csv", index=False)
    per_class.to_csv(results / "per_class.csv", index=False)
    ablations.to_csv(results / "ablations.csv", index=False)
    write_latex(models, ablations, Path(args.dest))
    generation = generation_table(outputs)
    if not generation.empty:
        generation.to_csv(results / "generation.csv", index=False)
        write_generation_latex(generation, Path(args.dest))
    print(models.to_string(index=False, float_format="%.4f"))
    print(ablations.drop(columns="label").to_string(index=False, float_format="%.4f"))
    print(per_class.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
