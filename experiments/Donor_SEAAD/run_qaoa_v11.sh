#!/bin/bash
#SBATCH -p h100-single
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=2-00:00:00
#SBATCH --job-name=v11qaoa
#SBATCH --output=logs/v11qaoa-%A_%a.log
#SBATCH --error=logs/v11qaoa-%A_%a.log

set -o pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
PYTHON_BIN="${PYTHON_BIN:-python}"
command -v "$PYTHON_BIN" >/dev/null 2>&1 || {
  echo "Python not found: $PYTHON_BIN (export PYTHON_BIN=/path/to/the/python that has spatiaq installed)" >&2
  exit 2
}
SEEDS=(42 43 44)
SEED=${SEEDS[${SLURM_ARRAY_TASK_ID:-0}]}
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" PYTHONUNBUFFERED=1 MPLBACKEND=Agg
TRAIN_FRACTIONS="${TRAIN_FRACTIONS:-0.1,0.2,0.3,0.4,0.5,0.6,0.7}"  # must match the fractions run_train_v11.sh trained
"$PYTHON_BIN" -u qaoa.py \
  --input "results/seed${SEED}/classifier_predictions.h5ad" \
  --output "results/seed${SEED}/final_predictions.h5ad" \
  --train-fractions "$TRAIN_FRACTIONS"
