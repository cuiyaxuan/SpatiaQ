#!/bin/bash
#SBATCH -p h100-single
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=36:00:00
#SBATCH --job-name=v11train
#SBATCH --output=logs/v11train-%A_%a.log
#SBATCH --error=logs/v11train-%A_%a.log
#SBATCH --signal=B:USR1@180
#SBATCH --requeue

set -o pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
mkdir -p logs
PYTHON_BIN="${PYTHON_BIN:-python}"
command -v "$PYTHON_BIN" >/dev/null 2>&1 || {
  echo "Python not found: $PYTHON_BIN (export PYTHON_BIN=/path/to/the/python that has spatiaq installed)" >&2
  exit 2
}
SEEDS=(42 43 44)
SEED=${SEEDS[${SLURM_ARRAY_TASK_ID:-0}]}
DATA_PATH="${DATA_PATH:?export DATA_PATH=/path/to/SEAAD_MTG_MERFISH.2024-12-11.h5ad (see the Data section of the top-level README)}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$PYTHON_BIN" -m unittest tests.test_model tests.test_donor_split || exit 3
requeue_v11() {
  echo "USR1 received: requeueing job ${SLURM_JOB_ID}; the next run resumes from the latest checkpoint"
  scontrol requeue "$SLURM_JOB_ID"
}
trap requeue_v11 USR1
# TRAIN_FRACTIONS: comma-separated train fractions (default: all seven). Seeding happens once per run, so a
# subset reproduces the full run only when it is a prefix of this order, e.g. TRAIN_FRACTIONS=0.1.
TRAIN_FRACTIONS="${TRAIN_FRACTIONS:-0.1,0.2,0.3,0.4,0.5,0.6,0.7}"
"$PYTHON_BIN" -u train.py --data "$DATA_PATH" --output-dir results --device cuda:0 --seed "$SEED" \
  --train-fractions "$TRAIN_FRACTIONS" &
TRAIN_PID=$!
wait "$TRAIN_PID"
