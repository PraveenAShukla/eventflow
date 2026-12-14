# Third-party code

We don't copy or vendor anyone else's code. Everything in `src/` is written by us on top of
these libraries, all pinned in `requirements.txt`:

| Library | Version | Used for |
|---|---|---|
| numpy, pandas, scipy, pyarrow | see `requirements.txt` | data handling, Wasserstein distance, parquet files |
| scikit-learn | 1.5.1 | logistic regression baseline |
| lightgbm | 4.5.0 | gradient boosted trees |
| catboost | 1.2.7 | gradient boosted trees (comparison with LightGBM) |
| torch | 2.5.1 | GRU, Transformer, log-linear blend |
| optuna | 4.1.0 | hyperparameter search |
| pyyaml | 6.0.1 | configs |
| matplotlib | 3.9.2 | report figures |
| pytest, ruff | dev only | tests and lint |

Methods we re-implemented from papers (no code taken): modified Kneser-Ney smoothing
(Chen & Goodman 1998) in `models/ngram.py`, rotary position embeddings (Su et al. 2021) in
`models/transformer.py`, and TabM (Gorishniy et al. 2025) in `models/tabm.py`.

Earlier versions also used `mambapy` (Mamba backbone). It was removed on 2026-12-01 together with
that model.
