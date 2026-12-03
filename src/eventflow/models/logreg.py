from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from eventflow.data import as_category
from eventflow.models.base import NextEventModel, expand_classes
from eventflow.models.registry import register
from eventflow.splits import sample_cutoffs


@register("logreg")
class LogRegModel(NextEventModel):
    # course template baseline (~1.75): logistic regression on the last event only

    def __init__(self, C=1.0, max_iter=2000, train_cutoffs_per_sequence=20, train_min_prefix=1,
                 train_max_prefix=None):
        self.C = C
        self.max_iter = max_iter
        self.n_cutoffs = train_cutoffs_per_sequence
        self.min_prefix = train_min_prefix
        self.max_prefix = train_max_prefix

    def fit(self, train_table, rng):
        # one row per sampled cutoff: last event record -> next event
        rows = sample_cutoffs(train_table, train_table.sequence_ids, self.n_cutoffs,
                              self.min_prefix, self.max_prefix, rng)
        self.pipe = make_pipeline(preprocessor(train_table),
                                  LogisticRegression(C=self.C, max_iter=self.max_iter))
        X = last_event_features(train_table, rows)
        self.pipe.fit(X, rows["target"], logisticregression__sample_weight=rows["weight"].to_numpy())
        return self

    def predict_proba(self, table, queries):
        probs = self.pipe.predict_proba(last_event_features(table, queries))
        return expand_classes(probs, self.pipe.classes_, table.n_classes)


def cat_columns(table):
    return [table.schema.event, *table.schema.categorical]


def last_event_features(table, queries):
    cols = cat_columns(table) + list(table.schema.numeric)
    X = table.frame.loc[table.last_rows(queries), cols].reset_index(drop=True)
    X[cat_columns(table)] = X[cat_columns(table)].apply(as_category)
    return X


def preprocessor(table):
    # one-hot for categories, fill missing sensors with the median and scale them
    parts = [("categorical", OneHotEncoder(handle_unknown="ignore"), cat_columns(table))]
    if table.schema.numeric:
        numeric = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                            ("scale", StandardScaler())])
        parts.append(("numeric", numeric, list(table.schema.numeric)))
    return ColumnTransformer(parts)
