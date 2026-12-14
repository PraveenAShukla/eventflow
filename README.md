# EventFlow: next-event prediction

AI2210 Deep Learning group project, Team Paradox.

Each sequence in the EventFlow data is the event log of one simulated machine. Every event has a
timestamp, one of 14 event types, six categorical fields and 16 sensor readings. Given the first
90 to 220 events of a sequence, the task is to predict a probability distribution over the type
of the next event. Predictions are scored by multiclass log loss (lower is better).

Our final model is a log-linear blend of a tuned Transformer, a tuned GRU and tuned LightGBM.
It scores **1.3952** in nested 5-fold cross-validation and **1.4230** on the test set.

## Results

| Model | CV log loss (5-fold, seed-averaged) | Test log loss |
|---|---|---|
| Transition table (course reference ~1.81) | 1.7645 | 1.8071 |
| Logistic regression (course reference ~1.75) | 1.7208 | 1.7549 |
| Kneser-Ney 5-gram | 1.6356 | 1.6812 |
| LightGBM, tuned (3 seeds) | 1.4639 | 1.4818 |
| GRU, tuned (5 seeds) | 1.4132 | 1.4484 |
| Transformer, tuned (10 seeds) | 1.3966 | 1.4237 |
| **Final: log-linear blend of the three tuned models** | **1.3952** (nested) | **1.4230** (95% CI 1.340–1.505) |

Everything behind these numbers is in `results/`:

| File | Contents |
|---|---|
| `models.csv` | every model's CV mean, seed spread, seed-averaged CV and test loss |
| `experiments.csv` | the experiment log: one row per run and seed |
| `summary.csv` | one row per experiment, averaged over seeds |
| `ablations.csv` | one-factor ablations with paired-bootstrap confidence intervals |
| `per_class.csv` | log loss per true event type for the main models |
| `generation.csv` | diagnostics of the generated event sequences |
| `eda/` | the data statistics used in the report |

The report source is in `report/` (`main.tex`, tables and figures). `make report` rebuilds it.

## Setup

You need Python 3.10 or newer and [uv](https://docs.astral.sh/uv/) (`pip install uv`).

```bash
make setup                 # creates .venv with the pinned versions in requirements.txt
source .venv/bin/activate
```

Put the three course files from LMS into `data/raw/`. They are not committed.

```
data/raw/eventflow_train.csv
data/raw/eventflow_test.csv
data/raw/eventflow_test_labels.csv
```

A symlink works too: `ln -s /path/to/eventflow_train.csv data/raw/`. The roles of the columns
(sequence id, order, timestamp, event, categorical fields, sensors) are set in the `schema` block
of `configs/base.yaml`.

Then check that everything works:

```bash
make test                  # unit and end-to-end tests on a small slice of the data
make lint
```

## Reproducing the results

```bash
make splits        # writes data/splits/manifest.csv (already committed, so normally skip this)
make reproduce     # baselines: transition table, logistic regression, 5-gram (CPU, minutes)
make final         # CV and test refits of the three final models, the blend, its test score (GPU)
make generation    # rollouts and diagnostics for the generative analysis (GPU)
make report        # data statistics, error analysis, tables, figures and the report
```

Any other reported run is a single command. For example, the GRU without time gaps:

```bash
eventflow cv --config configs/experiments/ablations_sequence/gru_no_time.yaml --seed 0 1 2
```

Runs are deterministic given the config and the seed. LightGBM reproduces bit for bit, and the
GPU models use deterministic kernels wherever PyTorch provides them.

## How the evaluation works

**Grouped folds.** The training data is split into 5 folds by `sequence_id`, so no machine's
history appears in both training and validation.

**Test-like cutoffs.** Each validation sequence contributes 3 cutoffs between event 90 and event
220, the length range of the test prefixes. The model sees the events before the cutoff and
predicts the event at it. The 3 cutoffs share a weight of 1, so long sequences do not count more
than short ones.

**One frozen manifest.** The folds and cutoffs are written once to `data/splits/manifest.csv`
(19,500 rows), and every experiment is scored on exactly those rows. This makes the out-of-fold
predictions of different models directly comparable, and lets the blend be fitted on them.

**No leakage.** A model's `fit` receives a table that holds only the training-fold sequences, so
every learned statistic (vocabularies, n-gram counts, scalers, imputers) comes from them. The
prediction queries contain no target column. On every fold the runner also scrambles everything
after the cutoff for 50 validation sequences, predicts again, and fails the fold if any
probability changes.

**Test set used once.** `fit-test` never reads the test labels. `evaluate-test` is the only
command that does, and it was run once, for the final model.

## Running experiments

```bash
eventflow cv --config configs/experiments/ngram_kn5.yaml --seed 0 1 2
eventflow cv --config configs/experiments/ngram_kn5.yaml --set model.params.order=4
eventflow compare outputs/ngram_kn5/seed_0 outputs/transition/seed_0   # paired bootstrap
eventflow summarize                                                      # refreshes results/
eventflow fit-test --config configs/experiments/ngram_kn5.yaml
eventflow evaluate-test --config configs/experiments/ngram_kn5.yaml     # final model only
```

Configs are layered: `configs/base.yaml`, then `configs/machines/<laptop|hpc>.yaml` (chosen with
`--machine` or `EVENTFLOW_MACHINE`), then the experiment file, then any `--set key=value`
overrides. Later layers win.

What happens during a run (`src/eventflow/runner.py`):

- Each fold is trained and predicted on its own. Its predictions are saved straight away
  (`fold_<k>.parquet`), and `status.json` records `success`, `skipped`, `infeasible` (for
  example, no GPU) or `error` (with the traceback in `fold_<k>_error.txt`). One broken fold does
  not stop the others.
- Running the same command again only redoes the folds that are not finished.
- `run.json` stores hashes of the data, the config and the code. If any of them changed,
  resuming is refused; use a new experiment name or `--restart`.
- `src/eventflow/evaluate.py` then reads the saved folds and writes `oof.parquet` and
  `metrics.json`. It never imports a model.

## Models

| Config | Model | Code |
|---|---|---|
| `transition` | First-order transition table (course reference) | `models/baselines.py` |
| `logreg` | Logistic regression on the last event (course reference) | `models/logreg.py` |
| `ngram_kn5` | Interpolated modified Kneser-Ney 5-gram | `models/ngram.py` |
| `lgbm`, `lgbm_core`, `lgbm_tuned` | LightGBM on about 300 history features and out-of-fold n-gram probabilities | `models/lgbm.py`, `features.py` |
| `catboost` | CatBoost on the same features as `lgbm` (comparison only, not in the blend) | `models/catboost_model.py` |
| `tabm` | TabM, an ensemble of small MLPs with shared weights, on the same features (comparison only, not in the blend) | `models/tabm.py` |
| `gru`, `gru_tuned` | GRU over the raw event sequence (event types, fields, sensors, time gaps) | `models/gru.py`, `models/sequence_*.py` |
| `transformer`, `transformer_tuned` | Causal pre-norm Transformer with rotary positions, same inputs | `models/transformer.py`, `models/sequence_*.py` |
| `ensembles/final.yaml` | Log-linear blend of the three tuned models, scored with nested CV | `ensemble.py` |

Ablations are in `configs/experiments/ablations/` (LightGBM feature groups) and
`configs/experiments/ablations_sequence/` (GRU and Transformer inputs, context length, weight
averaging, position inputs, time head). The tuning search spaces are in `configs/tuning/`. The
generative analysis uses `configs/generation/gru_events.yaml` with `rollout.py` and
`diagnostics.py`.

## Adding a model

1. Copy `src/eventflow/models/_template.py` to `src/eventflow/models/my_model.py`, rename the
   class and change `@register("my_model")`.
2. Write `fit(train_table, rng)`, which only receives the training sequences, and
   `predict_proba(table, queries)`, which returns one row of 14 probabilities per
   `(sequence_id, cutoff)` and may use only the first `cutoff` events.
3. Add `configs/experiments/my_model.yaml`:

   ```yaml
   base: ../base.yaml
   name: my_model
   model:
     type: my_model
     params: {}
   ```

4. Run `eventflow cv --config configs/experiments/my_model.yaml`. Nothing else needs to change:
   the model is found automatically, and the runner, evaluator and leakage check are shared.

A new sequence backbone works the same way: a file with an `nn.Module` marked
`@add_backbone("name")` (see `models/gru.py`), then `backbone: name` in the config.

## Repository layout

```
configs/                base.yaml, machines/, experiments/, tuning/, ensembles/, generation/
data/raw/               course CSVs (not committed)
data/splits/            frozen validation manifest (committed)
docs/                   decision log, third-party code, cluster guide
report/                 report source, tables and figures
results/                experiment log and result tables (committed)
scripts/                make_tables.py and make_figures.py for the report
slurm/                  job-array scripts for running on a SLURM cluster
src/eventflow/          data, splits, metrics, runner, evaluate, features, ensemble, rollout, cli
src/eventflow/models/   one file per model, plus registry.py and _template.py
tests/                  pytest suite (runs on a slice of data/raw)
```

## Team

- **Praveen A. Shukla:** shared runner and evaluator, sequence-model training code, Transformer,
  final blend, generative analysis.
- **Ananthicha Vimalkumar:** data analysis, transition and logistic-regression baselines,
  n-gram model, GRU and its ablations.
- **Abhra Dubey:** history features, LightGBM, feature ablations and tuning.

## Use of AI tools

We used Claude (Anthropic), an AI assistant, for literature search, for writing, restructuring
and testing parts of the code, for the scripts that build the tables and figures, and for
editing the report. We take full responsibility for all submitted work.
