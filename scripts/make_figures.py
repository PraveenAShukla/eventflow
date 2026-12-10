"""Figures for the report, drawn from the run outputs.

Usage: python scripts/make_figures.py [--outputs outputs] [--results results]
                                      [--dest report/figures] [--final ensemble_final]

Run ``eventflow eda``, ``eventflow summarize`` and ``eventflow analyze <final run>`` first.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

MODELS = {
    "ngram_kn5": "KN 5-gram",
    "logreg": "Logistic regr.",
    "lgbm": "LightGBM",
    "lgbm_tuned": "LightGBM (tuned)",
    "gru": "GRU",
    "gru_tuned": "GRU (tuned)",
    "transformer": "Transformer",
    "transformer_tuned": "Transformer (tuned)",
}
ABLATIONS = {
    "lgbm_no_recency": "recency",
    "lgbm_no_counts": "counts",
    "lgbm_no_sensors": "sensors",
    "lgbm_no_timing": "timing",
    "lgbm_no_history": "history",
    "lgbm_no_ngram": "n-gram feats",
    "lgbm_no_quality": "quality",
    "lgbm_no_context": "context",
    "lgbm_test_range_cutoffs": "test-range cutoffs",
}

plt.rcParams.update(
    {"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False}
)


def data_overview(eda: Path, dest: Path) -> None:
    classes = pd.read_csv(eda / "classes.csv").sort_values("frequency")
    fields = pd.read_csv(eda / "fields.csv").nlargest(10, "mi_next_event").iloc[::-1]
    lengths = pd.read_csv(eda / "lengths.csv")
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(7.2, 2.6))
    left.barh(classes["event"].str.lower(), classes["frequency"], color="#4C72B0")
    left.set_xlabel("share of training events")
    left.tick_params(axis="y", labelsize=6)
    middle.barh(fields["column"], fields["mi_next_event"], color="#55A868")
    middle.set_xlabel("MI with next event (nats)")
    middle.tick_params(axis="y", labelsize=6)
    for split, color in [("train_sequence", "#4C72B0"), ("test_prefix", "#DD8452")]:
        values = lengths.loc[lengths["split"] == split, "length"]
        right.hist(values, bins=30, alpha=0.6, color=color, label=split.replace("_", " "))
    right.set_xlabel("events")
    right.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(dest / "data_overview.pdf")


def model_comparison(runs: pd.DataFrame, dest: Path) -> None:
    stats = (
        runs[runs["name"].isin(MODELS)]
        .groupby("name")["cv_log_loss"]
        .agg(["mean", "std", "count"])
        .reindex([m for m in MODELS if m in set(runs["name"])])
    )
    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    ax.barh(
        [MODELS[m] for m in stats.index],
        stats["mean"],
        xerr=stats["std"].fillna(0),
        color="#4C72B0",
    )
    ax.set_xlim(stats["mean"].min() - 0.05, stats["mean"].max() + 0.03)
    ax.invert_yaxis()
    ax.set_xlabel("5-fold CV log loss (mean ± std over seeds)")
    fig.tight_layout()
    fig.savefig(dest / "model_comparison.pdf")


def ablations(runs: pd.DataFrame, dest: Path) -> None:
    by_name = runs.groupby("name")["cv_log_loss"]
    reference = runs.loc[(runs["name"] == "lgbm") & (runs["seed"] == 0), "cv_log_loss"].item()
    deltas = {
        label: by_name.get_group(name).iloc[0] - reference
        for name, label in ABLATIONS.items()
        if name in by_name.groups
    }
    series = pd.Series(deltas).sort_values()
    fig, ax = plt.subplots(figsize=(4.5, 2.6))
    ax.barh(
        series.index,
        series.values,
        color=["#C44E52" if v > 0 else "#55A868" for v in series.values],
    )
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Δ CV log loss when the group is removed (LightGBM, seed 0)")
    fig.tight_layout()
    fig.savefig(dest / "ablations.pdf")


def reliability(run: Path, dest: Path) -> None:
    table = pd.read_csv(run / "analysis_reliability.csv")
    fig, ax = plt.subplots(figsize=(2.8, 2.8))
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=0.8)
    ax.plot(table["mean_confidence"], table["accuracy"], "o-", color="#4C72B0")
    ax.set_xlabel("confidence")
    ax.set_ylabel("accuracy")
    fig.tight_layout()
    fig.savefig(dest / "reliability.pdf")


def loss_breakdown(run: Path, dest: Path) -> None:
    per_class = pd.read_csv(run / "analysis_per_class.csv").sort_values("loss_share")
    by_length = pd.read_csv(run / "analysis_by_prefix_length.csv")
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(6.8, 2.8), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.45}
    )
    left.barh(per_class["event"].str.lower(), per_class["mean_log_loss"], color="#4C72B0")
    left.tick_params(axis="y", labelsize=6)
    left.set_xlabel("log loss, by true next event")
    right.plot(by_length["bin"].astype(str), by_length["mean_log_loss"], "o-", color="#4C72B0")
    right.set_xlabel("prefix length")
    right.set_ylabel("log loss")
    right.tick_params(axis="x", rotation=30)
    fig.savefig(dest / "loss_breakdown.pdf", bbox_inches="tight")


def training_curves(outputs: Path, dest: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    curves = [("gru_tuned", "#4C72B0"), ("transformer_tuned", "#DD8452")]
    for name, color in curves:
        run = outputs / name / "seed_0"
        new, old = run / "training_history_fold_0.parquet", run / "training_history_fold0.csv"
        if new.exists() or old.exists():  # old runs saved csv, the new runner saves parquet
            history = pd.read_parquet(new) if new.exists() else pd.read_csv(old)
            ax.plot(history["epoch"], history["valid_log_loss"], color=color, label=MODELS[name])
    ax.set_xlabel("epoch")
    ax.set_ylabel("held-out log loss (fold 0)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(dest / "training_curves.pdf")


def generation(outputs: Path, dest: Path) -> None:
    path = outputs / "generation_gru" / "seed_0" / "generation_metrics.csv"
    if not path.exists():
        return
    metrics = pd.read_csv(path).set_index("generator")
    shown = ["js_unigram", "js_bigram", "js_trigram"]
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    metrics[shown].plot.bar(ax=ax, width=0.8)
    ax.set_ylabel("Jensen–Shannon divergence to real")
    ax.tick_params(axis="x", rotation=35)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    ax.legend(["unigram", "bigram", "trigram"], frameon=False)
    fig.tight_layout()
    fig.savefig(dest / "generation_divergences.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--results", default="results")
    parser.add_argument("--dest", default="report/figures")
    parser.add_argument("--final", default="ensemble_final", help="run analysed for error plots")
    args = parser.parse_args()
    outputs, dest = Path(args.outputs), Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    if (Path(args.results) / "eda" / "classes.csv").exists():
        data_overview(Path(args.results) / "eda", dest)
    runs = pd.read_csv(Path(args.results) / "experiments.csv")
    model_comparison(runs, dest)
    ablations(runs, dest)
    final = outputs / args.final / "seed_0"
    if (final / "analysis_reliability.csv").exists():
        reliability(final, dest)
        loss_breakdown(final, dest)
    training_curves(outputs, dest)
    generation(outputs, dest)
    print(f"Figures written to {dest}/")


if __name__ == "__main__":
    main()
