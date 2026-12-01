# Running experiments on the MBZUAI HPC

All experiments run on the cluster as SLURM job arrays: each line of a jobs file is one
`eventflow` command and each array task runs one line. Partition, QoS and account names live
in `slurm/cluster.env`, which is not committed. The examples use the SSH alias `mbzu-hpc`
(`login-student-lab.mbzu.ae`).

## 1. Copy the code and data to the cluster

From your laptop, in the repo:

```bash
slurm/push.sh mbzu-hpc eventflow
```

This copies the repo to `~/eventflow` on the cluster, including the course CSVs from
`data/raw/` (symlinks are resolved) and the frozen `data/splits/manifest.csv`. It never
touches `outputs/`, `results/` or `logs/` on the cluster. Re-run it after every code change.

## 2. One-time setup on the cluster

```bash
ssh mbzu-hpc
cd ~/eventflow
pip install --user uv          # if `uv` is not available
make setup                     # .venv with the pinned requirements
cp slurm/cluster.env.example slurm/cluster.env
sinfo -s                       # pick a partition
sacctmgr show assoc user=$USER format=account,partition,qos
nano slurm/cluster.env         # SLURM_PARTITION (CPU, e.g. ws-ia), SLURM_GPU_PARTITION (e.g. gpu), ...
make test                      # quick checks on a small slice of the course data
```

## 3. Submit

```bash
make jobs                                                     # writes jobs/*.txt
slurm/submit.sh jobs/baselines.txt --cpus 8 --mem 32G --time 01:00:00
slurm/submit.sh jobs/lgbm.txt --cpus 16 --mem 48G --time 06:00:00 --name lgbm
slurm/submit.sh jobs/lgbm_ablations.txt --cpus 16 --mem 48G --time 06:00:00 --name ablate
```

| Jobs file | Runs | Notes |
|---|---|---|
| `baselines.txt` | Markov table, logreg, 5-gram | seed 0; minutes each |
| `lgbm.txt` | LightGBM, seeds 0–2 | seed spread goes into the report as mean ± std |
| `transformer.txt` | Transformer, seeds 0–2 | GPU: `--gpus 1` |
| `gru.txt` | GRU, seeds 0–2 | GPU: `--gpus 1` |
| `sequence_ablations.txt` | GRU/Transformer input and context ablations | GPU, seed 0 |
| `lgbm_ablations.txt` | LightGBM without each feature group, without n-grams, and with test-range-only training cutoffs | one factor at a time, seed 0 |
| `final_cpu.txt` | tuned LightGBM, seeds 0–2 | final member (`make final` runs everything in one go) |
| `final_gpu.txt`, `final_gpu_extra.txt` | tuned GRU seeds 0–4, tuned Transformer seeds 0–9 | final members, GPU |

For the test refits, write the same lines with `eventflow make-jobs ... --command fit-test`.

`submit.sh` flags: `--gpus N`, `--cpus N`, `--mem SIZE`, `--time HH:MM:SS`,
`--max-parallel N` (array throttle, default 8), `--name NAME`, `--partition P` (overrides
`cluster.env`). Jobs with `--gpus` go to `SLURM_GPU_PARTITION` automatically. Logs go to `logs/slurm/<name>-<job>_<task>.out`, each starting with the host,
git commit, command and GPU model.

## 4. Monitor and collect

```bash
squeue --me
sacct -j <job_id> --format=JobID,State,Elapsed,MaxRSS
eventflow summarize                # on the cluster: results/experiments.csv and summary.csv
eventflow compare outputs/lgbm/seed_0 outputs/ngram_kn5/seed_0
```

Back on your laptop:

```bash
slurm/pull.sh mbzu-hpc eventflow   # fetch outputs/, results/, logs/, report figures and tables
```

## Throughput on the student cluster

The `gpu` partition's QoS allows one GPU per user at a time, and per-user caps also limit CPUs
and the number of running jobs. The neural models are small (a 5-fold GRU run takes about 2–5
GPU-minutes), so we packed several runs into one GPU job by putting several `&`-separated
commands on one jobs-file line, ending with `wait`, for example
`eventflow cv --config A --seed 0 1 & eventflow cv --config B --seed 0 1 & wait`. Each
array task runs its line with `eval`. `scontrol update JobId=<id> Nice=<n>` reorders your own
pending jobs. Tuning runs (`eventflow tune`) write an Optuna journal under
`outputs/tuning/<name>/`, so an interrupted search resumes where it stopped.

## Conventions

- Commit before pushing. Every `metrics.json` records the git commit, with `-dirty` when
  there were uncommitted changes; results from dirty runs should not go in the report.
- One job per (config, seed). Each job runs all five folds.
- The first job to read a CSV writes a parquet copy to `data/cache/`; later jobs load that
  in seconds. Writes are atomic, so parallel jobs can share it.
- `slurm/env.sh` sets `PYTHONHASHSEED`, `CUBLAS_WORKSPACE_CONFIG` and thread counts;
  LightGBM uses exactly the CPUs SLURM allocated.
- `fit-test` only for final candidates; `evaluate-test` once, by hand, for the report.
