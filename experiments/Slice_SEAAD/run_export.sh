#!/bin/bash
#SBATCH -p general
#SBATCH --cpus-per-task=4
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --job-name=v11export
#SBATCH --output=logs/v11export-%j.log
#SBATCH --error=logs/v11export-%j.log

# Step 4 (CPU): all results -> results/final/SEAAD_MTG_MERFISH_quantum_layer_model.h5ad, the 24 test metrics
# (test_final_* / test_refined_*) per Section, per run and summarised, + a small archive for the evaluation.
set -o pipefail
# Interpreter: PYTHON_BIN if exported, otherwise the cluster's "pipeline" conda env (CONDA_ENV).
if [[ -z "${PYTHON_BIN:-}" ]]; then
  module load conda/26.3.2 || exit 1
  conda activate "${CONDA_ENV:-pipeline}" || exit 1
fi
PYTHON_BIN="${PYTHON_BIN:-python}"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
"$PYTHON_BIN" -u step4_export_h5ad.py --out results/final ${EXPORT_ARGS:-} || exit 1
tar -czf for_claude_v11.tar.gz results/final/*.csv results/qaoa/per_section_*.csv results/qaoa/qaoa_angles_*.json \
  results/lambda/lambda_selection_*.csv
ls -lh results/final for_claude_v11.tar.gz
echo "EXPORT_V11_OK"
