#!/bin/bash
#SBATCH -p general
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --job-name=bx-h5ad
#SBATCH --output=logs/bx-h5ad-%j.log
#SBATCH --error=logs/bx-h5ad-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="${DATA_ROOT:?export DATA_ROOT=/path/to/the Breast Xenium h5ad folder (see the Data section of the top-level README)}"
command -v "$PYTHON_BIN" >/dev/null 2>&1 || {
  echo "Python not found: $PYTHON_BIN (export PYTHON_BIN=/path/to/the/python that has spatiaq installed)" >&2
  exit 2
}
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}" PYTHONUNBUFFERED=1
"$PYTHON_BIN" -u export_results_h5ad.py --data-root "$DATA_ROOT"
