#!/bin/bash
#SBATCH -p general
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --job-name=prad-qaoa
#SBATCH --output=logs/prad-qaoa-%A_%a.log
#SBATCH --error=logs/prad-qaoa-%A_%a.log
#SBATCH --signal=USR1@180

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
read -r SUBSET LABEL_KEY SEED < <("$PYTHON_BIN" -c "from prad_io import experiment_from_task; print(*experiment_from_task($TASK_ID))")
SELECTION="$(pwd)/results/selection/${SUBSET}/${LABEL_KEY}/seed${SEED}"
OUT="$(pwd)/results/qaoa/${SUBSET}/${LABEL_KEY}/seed${SEED}"
mkdir -p "$OUT" logs
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}" PYTHONUNBUFFERED=1 MPLBACKEND=Agg
"$PYTHON_BIN" -u run_qaoa_prad.py --subset "$SUBSET" --label-key "$LABEL_KEY" --seed "$SEED" \
  --k 50 --block-size 3 --depth 3 --shots 16 --sweeps 3 \
  --train-results results/train --selection "$SELECTION" --out "$OUT" --resume
