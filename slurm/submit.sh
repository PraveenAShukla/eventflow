#!/bin/bash
# Submit every line of a jobs file as one SLURM job array.
#
# Usage: slurm/submit.sh JOBS_FILE [--gpus N] [--max-parallel N] [--time HH:MM:SS]
#                                  [--mem SIZE] [--cpus N] [--name NAME] [--partition P]
# Example:
#   eventflow make-jobs --configs configs/experiments/*.yaml --seeds 0 1 2 --out jobs/baselines.txt
#   slurm/submit.sh jobs/baselines.txt --max-parallel 8

set -euo pipefail
cd "$(dirname "$0")/.."

usage() { sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }
[[ $# -ge 1 ]] || usage
jobs_file=$1
shift
[[ -f "${jobs_file}" ]] || { echo "No such jobs file: ${jobs_file}" >&2; exit 1; }

gpus=0 max_parallel=8 time_limit="" mem="" cpus="" name="eventflow" partition=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --gpus) gpus=$2; shift 2 ;;
        --max-parallel) max_parallel=$2; shift 2 ;;
        --time) time_limit=$2; shift 2 ;;
        --mem) mem=$2; shift 2 ;;
        --cpus) cpus=$2; shift 2 ;;
        --name) name=$2; shift 2 ;;
        --partition) partition=$2; shift 2 ;;
        *) usage ;;
    esac
done

if [[ -f slurm/cluster.env ]]; then
    source slurm/cluster.env
fi

n_jobs=$(grep -c . "${jobs_file}")
args=(
    --job-name="${name}"
    --array="0-$((n_jobs - 1))%${max_parallel}"
    --export="ALL,JOBS_FILE=${jobs_file}"
)
if [[ "${gpus}" -gt 0 ]]; then
    partition=${partition:-${SLURM_GPU_PARTITION:-${SLURM_PARTITION:-}}}
else
    partition=${partition:-${SLURM_PARTITION:-}}
fi
[[ -n "${partition}" ]] && args+=(--partition="${partition}")
[[ -n "${SLURM_QOS:-}" ]] && args+=(--qos="${SLURM_QOS}")
[[ -n "${SLURM_ACCOUNT:-}" ]] && args+=(--account="${SLURM_ACCOUNT}")
[[ "${gpus}" -gt 0 ]] && args+=(--gres="gpu:${gpus}")
[[ -n "${time_limit}" ]] && args+=(--time="${time_limit}")
[[ -n "${mem}" ]] && args+=(--mem="${mem}")
[[ -n "${cpus}" ]] && args+=(--cpus-per-task="${cpus}")

mkdir -p logs/slurm
echo "Submitting ${n_jobs} jobs from ${jobs_file}"
sbatch "${args[@]}" slurm/run_array.sbatch
