#!/bin/bash
#SBATCH -p h100-single
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --job-name=prad-train-test
#SBATCH --output=logs/prad-train-test-%A_%a.log
#SBATCH --error=logs/prad-train-test-%A_%a.log
#SBATCH --signal=USR1@180

# Array 0-17 = 2 valid training subsets x 3 annotation fields x 3 seeds.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

PYTHON_BIN="${PYTHON_BIN:-python}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python environment is missing or not executable: ${PYTHON_BIN}" >&2
  exit 1
fi

DATA_ROOT="${DATA_ROOT:?export DATA_ROOT=/path/to/the PRAD h5ad folder (see the Data section of the top-level README)}"
TRAINING_SUBSETS=(mid30 annotation_covered_roi5_subset)
TRAINING_FILES=(
  preprocessed_PRAD_mid30.h5ad
  preprocessed_PRAD_annotation_covered_roi5_subset.h5ad
)
LABEL_KEYS=(celltypes cellsubtypes region_annotation)
SEEDS=(42 43 44)
FULL_PATH="$DATA_ROOT/preprocessed_PRAD.h5ad"

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
SUBSET_INDEX=$((TASK_ID / 9))
LABEL_INDEX=$(((TASK_ID % 9) / 3))
SEED_INDEX=$((TASK_ID % 3))
if (( TASK_ID < 0 || TASK_ID > 17 )); then
  echo "SLURM_ARRAY_TASK_ID must be 0-17, got ${TASK_ID}" >&2
  exit 2
fi

TRAINING_SUBSET="${TRAINING_SUBSETS[$SUBSET_INDEX]}"
TRAIN_PATH="$DATA_ROOT/${TRAINING_FILES[$SUBSET_INDEX]}"
LABEL_KEY="${LABEL_KEYS[$LABEL_INDEX]}"
SEED="${SEEDS[$SEED_INDEX]}"
OUTPUT_DIR="$(pwd)/results/train/${TRAINING_SUBSET}/${LABEL_KEY}/seed${SEED}"

for REQUIRED_PATH in "$TRAIN_PATH" "$FULL_PATH"; do
  if [[ ! -f "$REQUIRED_PATH" ]]; then
    echo "Required h5ad file does not exist: ${REQUIRED_PATH}" >&2
    exit 3
  fi
done

mkdir -p "$OUTPUT_DIR" logs
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

echo "training_subset=${TRAINING_SUBSET} label_key=${LABEL_KEY} seed=${SEED} train=${TRAIN_PATH} full=${FULL_PATH} start=$(date)"
"$PYTHON_BIN" -m unittest tests.test_prad tests.test_models tests.test_quantum_circuit
srun "$PYTHON_BIN" -u run_prad.py \
  --train "$TRAIN_PATH" \
  --full "$FULL_PATH" \
  --training-subset "$TRAINING_SUBSET" \
  --output-dir "$OUTPUT_DIR" \
  --label-key "$LABEL_KEY" \
  --device cuda:0 \
  --seed "$SEED" \
  --cpus "${SLURM_CPUS_PER_TASK:-16}" \
  --head spatial_q_hybrid \
  --spatial-entanglement star
echo "training_subset=${TRAINING_SUBSET} label_key=${LABEL_KEY} seed=${SEED} end=$(date)"
