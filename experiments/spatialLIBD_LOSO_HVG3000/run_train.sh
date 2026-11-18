#!/usr/bin/env bash
#SBATCH -p h100-single
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=2-00:00:00
#SBATCH --job-name=slibd-loso-train
#SBATCH --output=logs/slibd-loso-train-%A_%a.log
#SBATCH --error=logs/slibd-loso-train-%A_%a.log
#SBATCH --signal=B:USR1@180
#SBATCH --requeue

set -euo pipefail
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source "$PROJECT_DIR/common.sh"
SEEDS=(42 43 44)
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
FOLD_INDEX=$((TASK_ID / ${#SEEDS[@]}))
SEED_INDEX=$((TASK_ID % ${#SEEDS[@]}))
SEED="${SEEDS[$SEED_INDEX]}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

requeue_job() {
  echo "USR1 received; requeueing ${SLURM_JOB_ID}. Training resumes from checkpoint."
  scontrol requeue "$SLURM_JOB_ID"
}
trap requeue_job USR1

echo "array_task=$TASK_ID fold_index=$FOLD_INDEX seed=$SEED"
"$PYTHON_BIN" -u train.py \
  --fold-index "$FOLD_INDEX" --data-dir "$DATA_DIR" --donor-map "$DONOR_MAP" \
  --output-dir results --device cuda:0 --seed "$SEED" --n-hvg 3000 &
TRAIN_PID=$!
wait "$TRAIN_PID"

