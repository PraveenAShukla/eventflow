# EventFlow: next-event prediction

AI2210 group project. Given a system's event history (90–250 events with subsystem, severity,
sensor readings and timestamps), predict a probability distribution over its next event
(14 classes). The metric is multiclass log loss.

## Setup

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
make setup                 # .venv with the pinned versions in requirements.txt
source .venv/bin/activate
make test                  # unit and end-to-end tests on a small slice of the course data
```

Download the course files from LMS into `data/raw/`:

```
data/raw/eventflow_train.csv
data/raw/eventflow_test.csv
data/raw/eventflow_test_labels.csv
```

Column roles (sequence id, order, timestamp, event, categorical fields, sensors) are set in the
`schema` block of `configs/base.yaml`. A symlink to a dataset folder elsewhere works too:
`ln -s /path/to/eventflow_train.csv data/raw/`.

## Validation protocol

- **Grouped folds.** 5 folds by `sequence_id`: no history appears in both training and
  validation.
- **Test-like cutoffs.** Each validation sequence contributes 3 cutoffs drawn from
  90–220 events, mirroring the released test prefixes (the brief says 90–250, but the test
  file's prefixes span 90–220; only their lengths, never the labels, informed this). The model sees events before the cutoff and
  predicts the event at it. The 3 cutoffs share a weight of 1, so long sequences do not
  dominate.
- **Frozen manifest.** Folds and cutoffs are written once to `data/splits/manifest.csv` and
  every experiment is scored on exactly those rows. Loading checks the manifest against the
  data.
- **No leakage.** `fit` gets a table that only holds the training-fold sequences, so every
  learned statistic (vocabularies, n-gram counts, scalers, imputers) comes from those. The
  runner checks on every fold that scrambling events after the cutoff never changes a
  prediction.
- **Test set used once.** `fit-test` never reads labels; `evaluate-test` is the only command
  that does, and is reserved for the final report.

## Running experiments

```bash
eventflow cv --config configs/experiments/ngram_kn5.yaml --seed 0 1 2
eventflow cv --config configs/experiments/ngram_kn5.yaml --set model.params.order=4
eventflow cv --config configs/experiments/gru.yaml --machine hpc        # paths from configs/machines/
eventflow compare outputs/ngram_kn5/seed_0 outputs/transition/seed_0   # paired bootstrap
eventflow summarize                                                      # -> results/
eventflow fit-test --config configs/experiments/ngram_kn5.yaml
eventflow evaluate-test --config configs/experiments/ngram_kn5.yaml     # final only
```

How a run works (`src/eventflow/runner.py`):

- Every fold is one item. After each fold its predictions are saved (`fold_<k>.parquet`) and
  `status.json` says `success`, `skipped`, `infeasible` (e.g. no GPU) or `error` (traceback in
  `fold_<k>_error.txt`). One broken fold does not stop the others.
- Running the same command again only redoes folds that are not finished.
- `run.json` keeps hashes of the data, config and code. If any of them changed, resuming is
  refused; use a new experiment name or `--restart`.
- On every fold the runner scrambles the future events of 50 validation sequences and checks
  that the predictions do not move (leakage check).
- `src/eventflow/evaluate.py` then reads the saved folds and writes `oof.parquet` and
  `metrics.json`. It never imports a model, and it is the only code that reads test labels.

Configs are layered: `configs/base.yaml` → `configs/machines/<laptop|hpc>.yaml` (`--machine` or
`EVENTFLOW_MACHINE`) → the experiment YAML → `--set` overrides.

All reported experiments run on the MBZUAI HPC; see [docs/hpc.md](docs/hpc.md) (`slurm/push.sh`,
`make jobs`, `slurm/submit.sh`, `slurm/pull.sh`).

## How to add a model

1. Copy `src/eventflow/models/_template.py` to `src/eventflow/models/my_model.py`, rename the
   class and change `@register("my_model")`.
2. Write `fit(train_table, rng)` (it only gets the training sequences) and
   `predict_proba(table, queries)` (one row of 14 probabilities per `(sequence_id, cutoff)`,
   using only the first `cutoff` events).
3. Add `configs/experiments/my_model.yaml`:

   ```yaml
   base: ../base.yaml
   name: my_model
   model:
     type: my_model
     params: {}
   ```

4. Run `eventflow cv --config configs/experiments/my_model.yaml`. Nothing else changes: the
   model is found automatically, and the runner, evaluator and leakage check are shared.

A new sequence backbone is the same idea: a file with an `nn.Module` marked
`@add_backbone("name")` (see `models/gru.py`), then `backbone: name` in the config.

## Layout

```
configs/            base.yaml, machines/, experiments/, tuning/, ensembles/, generation/
data/raw/           course CSVs (not committed)
data/splits/        frozen validation manifest (committed)
docs/               HPC guide, decision log, third-party code
results/            experiment log and summary (committed)
slurm/              job-array scripts for the cluster
src/eventflow/      data, splits, metrics, runner, evaluate, features, ensemble, rollout, cli
src/eventflow/models/   one file per model, registry.py, _template.py
tests/              pytest suite (runs on a slice of data/raw)
```

