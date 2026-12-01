# Sourced by job scripts: loads modules, activates the venv and fixes determinism settings.

if [[ -f slurm/cluster.env ]]; then
    source slurm/cluster.env
fi

if [[ -n "${MODULES:-}" ]]; then
    module load ${MODULES}
fi

source "${VENV_PATH:-.venv}/bin/activate"

export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
