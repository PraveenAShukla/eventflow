# Decision log

Short notes on what we decided and why, newest at the bottom. Numbers are 5-fold CV log loss
on the frozen manifest unless it says otherwise.

| Date | Decision | Why |
|---|---|---|
| 2026-10 | Validation cutoffs between events 90 and 220, 3 per sequence, weight 1 per sequence | The released test prefixes are 90–220 long (the brief says 90–250). Only the test prefix lengths were used, never the labels. |
| 2026-10 | Folds grouped by `sequence_id`, written once to `data/splits/manifest.csv` | No history in both train and validation, and every model is scored on the same rows. |
| 2026-10 | Markov table and logistic regression kept as course references | They match the course's ~1.81 and ~1.75, so they check that our pipeline is right. |
| 2026-11 | LightGBM uses only the counts, recency and sensor feature groups, no n-gram features (`lgbm_core`) | In the one-at-a-time ablations only these three groups hurt when removed; the others and the n-gram features slightly hurt when kept. |
| 2026-11 | Transformer: 6 layers, no position inputs | All six best Optuna trials used 6 layers and no position inputs, which overrode a single-seed ablation that had favoured them. |
| 2026-11 | A new setting must gain at least 0.002 per seed before it replaces a final member | Seed-to-seed spread is 0.001–0.002. The deeper Transformer search gained only 0.0007, so it was not adopted. |
| 2026-11 | Final model: log-linear blend of tuned LightGBM (3 seeds), GRU (5 seeds) and Transformer (10 seeds) | Best nested CV (1.3952) against adding the untuned Transformer (1.3953), dropping LightGBM (1.3959) or using every model (1.3955). Frozen before test labels were read. Test: 1.4230. |
| 2026-12-01 | Code restructured: shared runner with per-fold saving, statuses, resume and hashes; separate evaluator; leakage check at run time; one file per model | So a new model is one file and one YAML, and a crash never loses finished folds. Checked on a data slice: old and new code give bit-identical predictions and `oof.parquet` for every kept model. |
| 2026-12-01 | Dropped CatBoost, TabM, Mamba, the continuous-time SSM, uniform, prior and the 3-gram from the code | None of them is in the final blend, so no reported final number changes. Their rows were also removed from `results/` and the report, so every reported number can be reproduced from this repository. |
| 2026-12-13 | Put CatBoost and TabM back as comparison models (`catboost`, `tabm`) | We tried both on 22 Nov and left them out at first because they did not improve the results. Added after the 10 Dec deadline for completeness, so they are not in the report and nothing in it changes. Both use the LightGBM features and were run with seed 0: CatBoost 1.4924 and TabM 1.5047, against 1.4906 for untuned LightGBM with the same seed. Neither was tuned and neither is in the blend. On a data slice the code gives bit-identical predictions to the version that made those runs. |
