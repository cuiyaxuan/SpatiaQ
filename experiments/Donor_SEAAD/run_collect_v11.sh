#!/bin/bash
#SBATCH -p h100-single
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=2-00:00:00
#SBATCH --job-name=v11collect
#SBATCH --output=logs/v11collect-%j.log
#SBATCH --error=logs/v11collect-%j.log

set -o pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
PYTHON_BIN="${PYTHON_BIN:-python}"
command -v "$PYTHON_BIN" >/dev/null 2>&1 || {
  echo "Python not found: $PYTHON_BIN (export PYTHON_BIN=/path/to/the/python that has spatiaq installed)" >&2
  exit 2
}
mkdir -p .matplotlib-cache
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-$(pwd)/.matplotlib-cache}"
"$PYTHON_BIN" -u collect.py --inputs \
  results/seed42/final_predictions.h5ad \
  results/seed43/final_predictions.h5ad \
  results/seed44/final_predictions.h5ad \
  --output-dir results/final
