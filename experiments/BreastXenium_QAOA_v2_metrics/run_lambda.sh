#!/bin/bash
#SBATCH -p general
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --job-name=bx-lambda
#SBATCH --output=logs/bx-lambda-%A_%a.log
#SBATCH --error=logs/bx-lambda-%A_%a.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
command -v "$PYTHON_BIN" >/dev/null 2>&1 || {
  echo "Python not found: $PYTHON_BIN (export PYTHON_BIN=/path/to/the/python that has spatiaq installed)" >&2
  exit 2
}
SEEDS=(42 43 44)
SEED="${SEEDS[${SLURM_ARRAY_TASK_ID:-0}]}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}" PYTHONUNBUFFERED=1
"$PYTHON_BIN" -u step2_select_lambda.py --seed "$SEED" --k 50
