# copy this file to add a new model:
#   1. copy it to models/my_model.py (no _ at the start) and rename the class
#   2. change the name in @register(...)
#   3. add configs/experiments/my_model.yaml:
#        base: ../base.yaml
#        name: my_model
#        model:
#          type: my_model
#          params: {alpha: 1.0}
#   4. run: eventflow cv --config configs/experiments/my_model.yaml --seed 0
# nothing else has to change.

import numpy as np

from eventflow.models.base import NextEventModel
from eventflow.models.registry import register


@register("my_model")
class MyModel(NextEventModel):
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, train_table, rng):
        # train_table only has training sequences
        counts = np.bincount(train_table.event_codes, minlength=train_table.n_classes) + self.alpha
        self.probs = counts / counts.sum()
        return self

    def predict_proba(self, table, queries):
        # one row of probabilities per query, each row sums to 1
        return np.tile(self.probs, (len(queries), 1))
