import pandas as pd
from catboost import CatBoostClassifier, Pool

from eventflow.models.lgbm import LightGBMModel, slurm_cpus
from eventflow.models.registry import register

DEFAULT_PARAMS = {
    "loss_function": "MultiClass",
    "learning_rate": 0.05,
    "depth": 8,
    "l2_leaf_reg": 3.0,
    "border_count": 254,
}


@register("catboost")
class CatBoostModel(LightGBMModel):
    # same rows and features as lightgbm, only the tree library changes

    def __init__(self, params=None, iterations=5000, early_stopping_rounds=100, **kwargs):
        super().__init__(params=params, num_boost_round=iterations,
                         early_stopping_rounds=early_stopping_rounds, **kwargs)

    def train_model(self, X, y, w, X_val, y_val, w_val, n_classes, seed):
        self.booster = CatBoostClassifier(
            **{**DEFAULT_PARAMS, **self.params},
            iterations=self.n_rounds,
            early_stopping_rounds=self.patience,
            class_names=list(range(n_classes)),
            random_seed=seed,
            thread_count=slurm_cpus() or -1,  # -1 = all cpus
            use_best_model=True,
            allow_writing_files=False,
            verbose=False,
        )
        # catboost turns the categorical columns into target statistics by itself
        train_pool = Pool(X, y, weight=w, cat_features=self.cat_cols)
        val_pool = Pool(X_val, y_val, weight=w_val, cat_features=self.cat_cols)
        self.booster.fit(train_pool, eval_set=val_pool)

    def predict_X(self, X):
        return self.booster.predict_proba(Pool(X, cat_features=self.cat_cols))

    def diagnostics(self):
        imp = pd.DataFrame({
            "feature": self.booster.feature_names_,
            "importance": self.booster.get_feature_importance(),
        }).sort_values("importance", ascending=False)
        imp["best_iteration"] = self.booster.get_best_iteration()
        return {"feature_importance": imp}
