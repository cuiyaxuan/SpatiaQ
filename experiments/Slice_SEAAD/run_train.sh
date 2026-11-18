#!/bin/bash
#SBATCH -p h100-single
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=2-00:00:00
#SBATCH --job-name=v11train
#SBATCH --output=logs/v11train-%A_%a.log
#SBATCH --error=logs/v11train-%A_%a.log
#SBATCH --signal=USR1@180

# Step 1 (GPU): train spatial_q_hybrid from scratch on every Section.
# Array 0-20 = 3 seeds x 7 train fractions (see array_task.sh); every task writes its own test<XX> folder
# inside results/train/spatial_q_hybrid_seed<N>.  Resubmitting a task resumes (finished Sections skipped).
set -o pipefail
# Interpreter: PYTHON_BIN if exported, otherwise the cluster's "pipeline" conda env (CONDA_ENV).
if [[ -z "${PYTHON_BIN:-}" ]]; then
  module load conda/26.3.2 || exit 1
  conda activate "${CONDA_ENV:-pipeline}" || exit 1
fi
PYTHON_BIN="${PYTHON_BIN:-python}"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
source array_task.sh
DATA_PATH="${DATA_PATH:?export DATA_PATH=/path/to/SEAAD_MTG_MERFISH.2024-12-11.h5ad (see the Data section of the top-level README)}"
OUTPUT_DIR="$(pwd)/results/train/spatial_q_hybrid_seed${SEED}"
mkdir -p "$OUTPUT_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
echo "start=$(date)"
srun "$PYTHON_BIN" -u main.py --adata "$DATA_PATH" --output-dir "$OUTPUT_DIR" --device cuda:0 --seed "$SEED" \
  --test-fractions "$TEST_FRACTION" --no-h5ad --head spatial_q_hybrid --spatial-entanglement star
STATUS=$?
echo "exit=$STATUS end=$(date)"
exit $STATUS
