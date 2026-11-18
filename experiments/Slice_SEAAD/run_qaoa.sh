#!/bin/bash
#SBATCH -p general
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=3-00:00:00
#SBATCH --job-name=v11qaoa
#SBATCH --output=logs/v11qaoa-%A_%a.log
#SBATCH --error=logs/v11qaoa-%A_%a.log

# Step 3 (CPU): whole-Section ordinal-QUBO smoothing (k = 50) solved by QAOA (blocks <= 3 cells, depth 3,
# 16 shots, 3 sweeps, robust transferred angles) + per-cell probabilities.  Array 0-20 as in run_train.sh.
# Every Section is saved when done; resubmitting continues where it stopped (--resume).
set -o pipefail
# Interpreter: PYTHON_BIN if exported, otherwise the cluster's "pipeline" conda env (CONDA_ENV).
if [[ -z "${PYTHON_BIN:-}" ]]; then
  module load conda/26.3.2 || exit 1
  conda activate "${CONDA_ENV:-pipeline}" || exit 1
fi
PYTHON_BIN="${PYTHON_BIN:-python}"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MPLBACKEND=Agg
source array_task.sh
"$PYTHON_BIN" -u step3_qaoa_smoothing.py --seed "$SEED" --ratios "$TRAIN_FRACTION" --k 50 --block-size 3 --depth 3 \
  --shots 16 --sweeps 3 --lambda-dir results/lambda --resume --out results/qaoa
