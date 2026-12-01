#!/bin/bash
# Copy the repo and the course data (data/raw, symlinks resolved) to the cluster.
# Run outputs, results and generated report figures/tables on the cluster are never
# overwritten or deleted.
#
# Usage: slurm/push.sh HOST [REMOTE_DIR]        e.g. slurm/push.sh mbzu-hpc eventflow

set -euo pipefail
cd "$(dirname "$0")/.."
host=${1:?usage: slurm/push.sh HOST [REMOTE_DIR]}
remote=${2:-eventflow}

rsync -az --copy-links --delete \
    --exclude .venv/ --exclude outputs/ --exclude results/ --exclude logs/ \
    --exclude data/cache/ --exclude jobs/ --exclude slurm/cluster.env \
    --exclude report/figures/ --exclude report/tables/ --exclude 'report/*.pdf' \
    --exclude __pycache__/ --exclude .pytest_cache/ --exclude .ruff_cache/ --exclude '*.egg-info/' \
    ./ "${host}:${remote}/"
echo "Synced to ${host}:${remote}"
