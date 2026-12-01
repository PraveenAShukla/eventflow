#!/bin/bash
# One array task = one line of $JOBS_FILE. Submit through slurm/submit.sh, not directly.
#SBATCH --job-name=eventflow
#SBATCH --output=logs/slurm/%x-%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00

set -euo pipefail
: "${JOBS_FILE:?JOBS_FILE must be set}"

cd "${SLURM_SUBMIT_DIR}"
source slurm/env.sh

command=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${JOBS_FILE}")
echo "[$(date -Is)] ${SLURM_JOB_NAME} task ${SLURM_ARRAY_TASK_ID} on $(hostname)"
echo "commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown): ${command}"
if command -v nvidia-smi >/dev/null && [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
fi

eval "${command}"
echo "[$(date -Is)] done"
