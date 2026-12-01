#!/bin/bash
# Fetch run outputs, the experiment log, SLURM logs and generated report figures/tables
# back from the cluster.
#
# Usage: slurm/pull.sh HOST [REMOTE_DIR]        e.g. slurm/pull.sh mbzu-hpc eventflow

set -euo pipefail
cd "$(dirname "$0")/.."
host=${1:?usage: slurm/pull.sh HOST [REMOTE_DIR]}
remote=${2:-eventflow}

for dir in outputs results logs report/figures report/tables; do
    rsync -az "${host}:${remote}/${dir}/" "${dir}/"
done
echo "Fetched outputs/, results/, logs/ and report figures/tables from ${host}:${remote}"
