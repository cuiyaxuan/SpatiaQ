#!/usr/bin/env bash
#SBATCH -p h100-single
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=2-00:00:00
#SBATCH --job-name=slibd-loso-collect
#SBATCH --output=logs/slibd-loso-collect-%j.log
#SBATCH --error=logs/slibd-loso-collect-%j.log

set -euo pipefail
PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source "$PROJECT_DIR/common.sh"
"$PYTHON_BIN" -u collect.py \
  --root results --output-dir results/final --donor-map "$DONOR_MAP" \
  --seeds 42 43 44
"$PYTHON_BIN" inspect_h5ad.py \
  results/final/QuantumReuploadST_spatialLIBD_LOSO_HVG3000_OOF.h5ad
"$PYTHON_BIN" verify_outputs.py --root results/final --expected-folds 12

