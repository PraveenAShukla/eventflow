BASELINES := transition logreg ngram_kn5
SEEDS := 0
EXP := configs/experiments

.PHONY: setup test lint format splits baselines summarize reproduce final generation report jobs

setup:  ## create .venv with pinned dependencies
	uv venv --python 3.12
	uv pip install -r requirements.txt
	uv pip install -e .

test:
	pytest

lint:
	ruff check .

format:
	ruff check --fix .

splits:  ## frozen fold/cutoff manifest (run once; commit data/splits/manifest.csv)
	eventflow make-splits --config configs/base.yaml

baselines:
	for name in $(BASELINES); do \
		eventflow cv --config $(EXP)/$$name.yaml --seed $(SEEDS) || exit 1; \
	done

summarize:
	eventflow summarize

reproduce: baselines summarize  ## regenerate the baseline CV numbers from data/raw

# Final model (configs/ensembles/final.yaml): each member's CV runs and test refits with the
# reported seeds, the nested-CV blend, and the one test evaluation. Needs a GPU.
final:
	eventflow cv --config $(EXP)/lgbm_tuned.yaml --seed 0 1 2
	eventflow fit-test --config $(EXP)/lgbm_tuned.yaml --seed 0 1 2
	eventflow cv --config $(EXP)/gru_tuned.yaml --seed 0 1 2 3 4
	eventflow fit-test --config $(EXP)/gru_tuned.yaml --seed 0 1 2 3 4
	eventflow cv --config $(EXP)/transformer_tuned.yaml --seed 0 1 2 3 4 5 6 7 8 9
	eventflow fit-test --config $(EXP)/transformer_tuned.yaml --seed 0 1 2 3 4 5 6 7 8 9
	eventflow ensemble --config configs/ensembles/final.yaml
	eventflow evaluate-test --config configs/ensembles/final.yaml

generation:  ## sampled rollouts and their diagnostics (brief section 4.4; GPU)
	eventflow generate --config configs/generation/gru_events.yaml --seed 0

report:  ## data statistics, experiment log, error analysis, tables, figures, report/main.pdf
	eventflow eda --config configs/base.yaml
	eventflow summarize
	eventflow analyze outputs/ensemble_final/seed_0
	python scripts/make_tables.py --with-test
	python scripts/make_figures.py
	cd report && tectonic main.tex

jobs:  ## SLURM job-array files for the cluster (docs/hpc.md)
	eventflow make-jobs --out jobs/baselines.txt --seeds 0 \
		--configs $(addprefix $(EXP)/,$(addsuffix .yaml,$(BASELINES)))
	eventflow make-jobs --out jobs/lgbm.txt --seeds 0 1 2 --configs $(EXP)/lgbm.yaml
	eventflow make-jobs --out jobs/gru.txt --seeds 0 1 2 --configs $(EXP)/gru.yaml
	eventflow make-jobs --out jobs/transformer.txt --seeds 0 1 2 --configs $(EXP)/transformer.yaml
	eventflow make-jobs --out jobs/lgbm_ablations.txt --seeds 0 \
		--configs $(EXP)/ablations/*.yaml
	eventflow make-jobs --out jobs/sequence_ablations.txt --seeds 0 \
		--configs $(EXP)/ablations_sequence/*.yaml
	eventflow make-jobs --out jobs/final_cpu.txt --seeds 0 1 2 --configs $(EXP)/lgbm_tuned.yaml
	eventflow make-jobs --out jobs/final_gpu.txt --seeds 0 1 2 3 4 \
		--configs $(EXP)/gru_tuned.yaml $(EXP)/transformer_tuned.yaml
	eventflow make-jobs --out jobs/final_gpu_extra.txt --seeds 5 6 7 8 9 \
		--configs $(EXP)/transformer_tuned.yaml
