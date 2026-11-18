#!/usr/bin/env bash
#SBATCH -p h100-single
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=2-00:00:00
#SBATCH --job-name=slibd-loso-qaoa
#SBATCH --output=logs/slibd-loso-qaoa-%A_%a.log
#SBATCH --error=logs/slibd-loso-qaoa-%A_%a.log

set -euo pipefail
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source "$PROJECT_DIR/common.sh"
SEEDS=(42 43 44)
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
FOLD_INDEX=$((TASK_ID / ${#SEEDS[@]}))
SEED_INDEX=$((TASK_ID % ${#SEEDS[@]}))
SEED="${SEEDS[$SEED_INDEX]}"
FOLD_ID=$("$PYTHON_BIN" folds.py --donor-map "$DONOR_MAP" --fold-index "$FOLD_INDEX" --field fold_id)
RUN_DIR="results/folds/$FOLD_ID/seed$SEED"

echo "array_task=$TASK_ID fold_index=$FOLD_INDEX fold_id=$FOLD_ID seed=$SEED"
"$PYTHON_BIN" -u qaoa.py \
  --calibration "$RUN_DIR/calibration_predictions.h5ad" \
  --test "$RUN_DIR/classifier_test_predictions.h5ad" \
  --output "$RUN_DIR/final_predictions.h5ad"

