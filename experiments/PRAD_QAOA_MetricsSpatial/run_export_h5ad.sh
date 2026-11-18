#!/bin/bash
#SBATCH -p general
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --job-name=prad-export-h5ad
#SBATCH --output=logs/prad-export-h5ad-%j.log
#SBATCH --error=logs/prad-export-h5ad-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python environment is missing or not executable: ${PYTHON_BIN}" >&2
  exit 1
fi
mkdir -p logs results/final
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}" PYTHONUNBUFFERED=1 MPLBACKEND=Agg
"$PYTHON_BIN" -u export_h5ad.py --qaoa-results results/qaoa --out results/final
