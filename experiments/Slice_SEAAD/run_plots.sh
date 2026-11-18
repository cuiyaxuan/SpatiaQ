#!/bin/bash
#SBATCH -p general
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --job-name=v11plots
#SBATCH --output=logs/v11plots-%j.log
#SBATCH --error=logs/v11plots-%j.log

# Step 5 (CPU): sc.pl.spatial PNGs (ground truth, train/test split, classified) for every Section and train
# fraction (seed 42 by default; PLOT_ARGS="--seeds 42 43 44" for all seeds) + the metric curves.
# Resubmitting skips PNGs that already exist.
set -o pipefail
# Interpreter: PYTHON_BIN if exported, otherwise the cluster's "pipeline" conda env (CONDA_ENV).
if [[ -z "${PYTHON_BIN:-}" ]]; then
  module load conda/26.3.2 || exit 1
  conda activate "${CONDA_ENV:-pipeline}" || exit 1
fi
PYTHON_BIN="${PYTHON_BIN:-python}"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
"$PYTHON_BIN" -u step5_plots.py --out results/figures --skip-existing ${PLOT_ARGS:-} || exit 1
tar -czf for_claude_v11_figures_sample.tar.gz results/figures/*.png \
  $(ls -d results/figures/spatial/* | head -2)
echo "PLOTS_V11_OK"
