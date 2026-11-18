#!/bin/bash
#SBATCH -p h100-single
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --job-name=bx-train
#SBATCH --output=logs/bx-train-%A_%a.log
#SBATCH --error=logs/bx-train-%A_%a.log
#SBATCH --signal=USR1@180

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="${DATA_ROOT:?export DATA_ROOT=/path/to/the Breast Xenium h5ad folder (see the Data section of the top-level README)}"
command -v "$PYTHON_BIN" >/dev/null 2>&1 || {
  echo "Python not found: $PYTHON_BIN (export PYTHON_BIN=/path/to/the/python that has spatiaq installed)" >&2
  exit 2
}

DATASETS=(Replicate1 Replicate2 Situ)
SEEDS=(42 43 44)
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
DATASET_INDEX=$((TASK_ID / 3))
SEED_INDEX=$((TASK_ID % 3))
(( DATASET_INDEX < 3 )) || { echo "array index must be 0-8" >&2; exit 2; }
DATASET="${DATASETS[$DATASET_INDEX]}"
SEED="${SEEDS[$SEED_INDEX]}"
shopt -s nullglob
DIAG=("$DATA_ROOT"/"$DATASET"*_diag20.h5ad)
FULL=("$DATA_ROOT"/"$DATASET"*_full.h5ad)
(( ${#DIAG[@]} == 1 && ${#FULL[@]} == 1 )) || {
  echo "Expected one diag20 and one full file for $DATASET in $DATA_ROOT" >&2
  printf 'diag: %s\n' "${DIAG[@]:-none}" >&2
  printf 'full: %s\n' "${FULL[@]:-none}" >&2
  exit 3
}

ORDER_ARGS=()
if [[ -n "${ANNOTATION_ORDER_FILE:-}" ]]; then
  [[ -f "$ANNOTATION_ORDER_FILE" ]] || { echo "Order file not found: $ANNOTATION_ORDER_FILE" >&2; exit 4; }
  ORDER_ARGS=(--ordinal-order-file "$ANNOTATION_ORDER_FILE")
fi
OUT="results/train/$DATASET/seed$SEED"
mkdir -p "$OUT" logs
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}" PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
"$PYTHON_BIN" -m unittest tests.test_breast_xenium tests.test_npz_compat \
  tests.test_qubo_qaoa tests.test_requested_metrics
"$PYTHON_BIN" -c "import run_breast_xenium; print('TRAIN_IMPORTS_OK')"
srun "$PYTHON_BIN" -u run_breast_xenium.py \
  --diag "${DIAG[0]}" --full "${FULL[0]}" --dataset "$DATASET" --output-dir "$OUT" \
  --label-key Annotation --device cuda:0 --seed "$SEED" --cpus "${SLURM_CPUS_PER_TASK:-16}" \
  --head spatial_q_hybrid --spatial-entanglement star "${ORDER_ARGS[@]}"
