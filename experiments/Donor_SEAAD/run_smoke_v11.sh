#!/bin/bash
#SBATCH -p h100-single
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --job-name=v11smoke
#SBATCH --output=logs/v11smoke-%j.log
#SBATCH --error=logs/v11smoke-%j.log

set -o pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
mkdir -p logs
mkdir -p .matplotlib-cache
PYTHON_BIN="${PYTHON_BIN:-python}"
command -v "$PYTHON_BIN" >/dev/null 2>&1 || {
  echo "Python not found: $PYTHON_BIN (export PYTHON_BIN=/path/to/the/python that has spatiaq installed)" >&2
  exit 2
}
DATA_PATH="${DATA_PATH:?export DATA_PATH=/path/to/SEAAD_MTG_MERFISH.2024-12-11.h5ad (see the Data section of the top-level README)}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-$(pwd)/.matplotlib-cache}"
rm -rf results/smoke
"$PYTHON_BIN" -m unittest discover -s tests -v || exit 3
"$PYTHON_BIN" -u train.py --data "$DATA_PATH" --output-dir results/smoke --device cuda:0 \
  --seed 42 --epochs 3 --train-fractions 0.5 --max-donors 2 || exit 4
"$PYTHON_BIN" -u qaoa.py --input results/smoke/seed42/classifier_predictions.h5ad \
  --output results/smoke/seed42/final_predictions.h5ad --train-fractions 0.5 || exit 5
"$PYTHON_BIN" -u collect.py --inputs results/smoke/seed42/final_predictions.h5ad \
  --output-dir results/smoke/final || exit 6
"$PYTHON_BIN" inspect_h5ad.py \
  results/smoke/final/QuantumReuploadST_v11_consensus.h5ad || exit 7
"$PYTHON_BIN" verify_smoke.py || exit 8
echo V11_SMOKE_OK
