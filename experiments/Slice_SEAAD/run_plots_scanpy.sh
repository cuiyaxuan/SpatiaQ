#!/bin/bash
#SBATCH -p general
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --job-name=v12plotsc
#SBATCH --output=logs/v12plots_scanpy-%j.log
#SBATCH --error=logs/v12plots_scanpy-%j.log

# Redraw the spatial figures in the default scanpy style (scanpy palette + framed panels) into
# results/figures_scanpy2 (the original results/figures is left untouched).  Needs results/final from step 4.
# Seed 42 by default; PLOT_ARGS="--seeds 42 43 44" for all seeds.  Resubmitting skips existing PNGs.
set -o pipefail
# Interpreter: PYTHON_BIN if exported, otherwise the cluster's "pipeline" conda env (CONDA_ENV).
if [[ -z "${PYTHON_BIN:-}" ]]; then
  module load conda/26.3.2 || exit 1
  conda activate "${CONDA_ENV:-pipeline}" || exit 1
fi
PYTHON_BIN="${PYTHON_BIN:-python}"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
"$PYTHON_BIN" -u step5b_plots_scanpy_style.py --out results/figures_scanpy2 --skip-existing ${PLOT_ARGS:-} || exit 1
find results/figures_scanpy2 -name "*.png" | wc -l
echo "PLOTS_SCANPY_OK"
