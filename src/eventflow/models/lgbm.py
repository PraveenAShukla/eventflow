import os

import lightgbm as lgb
import numpy as np
import pandas as pd

from eventflow.features import FeatureConfig, event_features
from eventflow.models.base import NextEventModel
from eventflow.models.ngram import KneserNeyModel
from eventflow.models.registry import register
from eventflow.splits import assign_folds, sample_cutoffs

KEY = ["sequence_id", "cutoff"]

DEFAULT_PARAMS = {
    "objective": "multiclass",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbosity": -1,
    "deterministic": True,
    "force_row_wise": True,
}


@register("lgbm")
class LightGBMModel(NextEventModel):
    def __init__(self, params=None, num_boost_round=5000, early_stopping_rounds=100,
                 train_cutoffs_per_sequence=20, train_min_prefix=10, train_max_prefix=None,
                 valid_fraction=0.1, features=None, ngram_orders=(3, 5), ngram_inner_folds=5):
        self.params = dict(params or {})
        self.n_rounds = num_boost_round
        self.patience = early_stopping_rounds
        self.n_cutoffs = train_cutoffs_per_sequence
        self.min_prefix = train_min_prefix
        self.max_prefix = train_max_prefix
        self.valid_fraction = valid_fraction
        self.feat_cfg = FeatureConfig.from_params(features)
        self.ngram_orders = tuple(ngram_orders)
        self.inner_folds = ngram_inner_folds

    def fit(self, train_table, rng):
        t = train_table
        # trees need one row per example, so take random cutoffs from every sequence
        rows = sample_cutoffs(t, t.sequence_ids, self.n_cutoffs, self.min_prefix, self.max_prefix,
                              rng)

        # n-gram probabilities as extra features. for training rows they come from n-gram
        # models that never saw that row's sequence (inner folds), otherwise they'd be too good
        ngram = self.out_of_fold_ngram(t, rows, rng)
        self.ngram_models = [KneserNeyModel(order).fit(t, rng) for order in self.ngram_orders]

        X = self.make_X(t, rows, ngram, fit=True)
        y = rows["target"].to_numpy()
        w = rows["weight"].to_numpy()

        # keep 10% of sequences aside for early stopping
        seqs = rows["sequence_id"].unique()
        val_ids = rng.choice(seqs, size=max(1, int(self.valid_fraction * len(seqs))), replace=False)
        is_val = rows["sequence_id"].isin(val_ids).to_numpy()

        seed = int(rng.integers(2**31 - 1))
        self.train_model(X[~is_val], y[~is_val], w[~is_val], X[is_val], y[is_val], w[is_val],
                         t.n_classes, seed)
        return self

    def predict_proba(self, table, queries):
        ngram = [m.predict_proba(table, queries) for m in self.ngram_models]
        return self.predict_X(self.make_X(table, queries, ngram))

    # catboost and tabm use the same rows and features, they only replace these two

    def train_model(self, X, y, w, X_val, y_val, w_val, n_classes, seed):
        params = {**DEFAULT_PARAMS, **self.params, "num_class": n_classes,
                  "seed": seed, "num_threads": slurm_cpus()}
        train_set = lgb.Dataset(X, y, weight=w, categorical_feature=self.cat_cols)
        val_set = lgb.Dataset(X_val, y_val, weight=w_val, reference=train_set)
        self.booster = lgb.train(params, train_set, num_boost_round=self.n_rounds,
                                 valid_sets=[val_set],
                                 callbacks=[lgb.early_stopping(self.patience, verbose=False)])

    def predict_X(self, X):
        return self.booster.predict(X, num_iteration=self.booster.best_iteration)

    def out_of_fold_ngram(self, t, rows, rng):
        ids = t.sequence_ids
        folds = assign_folds(len(ids), self.inner_folds, int(rng.integers(2**31 - 1)))
        row_fold = pd.Series(folds, index=ids).loc[rows["sequence_id"]].to_numpy()
        out = [np.zeros((len(rows), t.n_classes)) for _ in self.ngram_orders]
        for fold in range(self.inner_folds):
            here = row_fold == fold
            for block, order in zip(out, self.ngram_orders):
                model = KneserNeyModel(order).fit(t.subset(ids[folds != fold]), rng)
                block[here] = model.predict_proba(t, rows.loc[here, KEY])
        return out

    def make_X(self, table, queries, ngram, fit=False):
        # one row per query: the features of the last event before the cutoff
        feats = event_features(table, self.feat_cfg)
        X = feats.iloc[table.last_rows(queries)].reset_index(drop=True)
        for order, probs in zip(self.ngram_orders, ngram):
            names = [f"ngram{order}_{e}" for e in table.classes]
            X = pd.concat([X, pd.DataFrame(probs, columns=names)], axis=1)

        if fit:
            text = [c for c in X.columns if X[c].dtype == object]
            self.vocabs = {c: pd.Index(sorted(X[c].dropna().unique())) for c in text}
            self.cat_cols = [c for c in X.columns if c.startswith("event_lag")] + text
            self.columns = list(X.columns)
        for col, vocab in self.vocabs.items():
            X[col] = vocab.get_indexer(X[col])  # text -> number, unseen or missing -> -1
        return X[self.columns]

    def diagnostics(self):
        imp = pd.DataFrame({
            "feature": self.booster.feature_name(),
            "gain": self.booster.feature_importance("gain"),
            "split": self.booster.feature_importance("split"),
        }).sort_values("gain", ascending=False)
        imp["best_iteration"] = self.booster.best_iteration
        return {"feature_importance": imp}


def slurm_cpus():
    # cpus slurm gave this job, 0 means "use all" when not on slurm
    return int(os.environ.get("SLURM_CPUS_PER_TASK", 0))
