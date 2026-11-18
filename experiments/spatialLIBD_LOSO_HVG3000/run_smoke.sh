#!/usr/bin/env bash
#SBATCH -p h100-single
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --job-name=slibd-loso-smoke
#SBATCH --output=logs/slibd-loso-smoke-%j.log
#SBATCH --error=logs/slibd-loso-smoke-%j.log

set -euo pipefail
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source "$PROJECT_DIR/common.sh"
rm -rf "$PROJECT_DIR/results/smoke"
"$PYTHON_BIN" -m unittest discover -s tests -v
"$PYTHON_BIN" verify_inputs.py --data-dir "$DATA_DIR" --donor-map "$DONOR_MAP"
"$PYTHON_BIN" -u train.py \
  --fold-index 0 --data-dir "$DATA_DIR" --donor-map "$DONOR_MAP" \
  --output-dir results/smoke --device cuda:0 --seed 42 --epochs 2 --n-hvg 256
FOLD_ID=$("$PYTHON_BIN" folds.py --donor-map "$DONOR_MAP" --fold-index 0 --field fold_id)
RUN_DIR="results/smoke/folds/$FOLD_ID/seed42"
"$PYTHON_BIN" -u qaoa.py \
  --calibration "$RUN_DIR/calibration_predictions.h5ad" \
  --test "$RUN_DIR/classifier_test_predictions.h5ad" \
  --output "$RUN_DIR/final_predictions.h5ad"
"$PYTHON_BIN" -u collect.py \
  --root results/smoke --output-dir results/smoke/final \
  --donor-map "$DONOR_MAP" --fold-indices 0 --seeds 42
"$PYTHON_BIN" verify_outputs.py --root results/smoke/final --expected-folds 1
echo SPATIALLIBD_LOSO_SMOKE_OK

