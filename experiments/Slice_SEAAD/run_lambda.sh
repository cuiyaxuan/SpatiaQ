#!/bin/bash
#SBATCH -p general
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=v11lambda
#SBATCH --output=logs/v11lambda-%A_%a.log
#SBATCH --error=logs/v11lambda-%A_%a.log

# Step 2 (CPU): cross-donor choice of the QUBO weights (lambda, w2), k = 50.  Array 0-20 as in run_train.sh.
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
"$PYTHON_BIN" -u step2_select_lambda.py --seed "$SEED" --ratios "$TRAIN_FRACTION" --k 50 --out results/lambda
