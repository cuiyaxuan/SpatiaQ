#!/bin/bash
#SBATCH -p h100-single
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --job-name=v11smoke
#SBATCH --output=logs/v11smoke-%j.log
#SBATCH --error=logs/v11smoke-%j.log

# Smoke test of the whole pipeline before the full run:
#   0. unit tests + synthetic end-to-end test
#   1-5. real data, 2 small Sections (different donors), 5 epochs, seed 42, train 10 % and 50 %, each fraction
#        run as its own job step exactly like the Slurm arrays: train -> lambda -> QAOA -> h5ad + metrics -> PNGs.
#   Ends with SMOKE_V11_OK.
set -o pipefail
# Interpreter: PYTHON_BIN if exported, otherwise the cluster's "pipeline" conda env (CONDA_ENV).
if [[ -z "${PYTHON_BIN:-}" ]]; then
  module load conda/26.3.2 || exit 1
  conda activate "${CONDA_ENV:-pipeline}" || exit 1
fi
PYTHON_BIN="${PYTHON_BIN:-python}"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MPLBACKEND=Agg
DATA_PATH="${DATA_PATH:?export DATA_PATH=/path/to/SEAAD_MTG_MERFISH.2024-12-11.h5ad (see the Data section of the top-level README)}"
S=results/smoke
rm -rf "$S"; mkdir -p "$S"
echo "== 0. unit tests + synthetic pipeline"
"$PYTHON_BIN" -m unittest -v tests.test_models tests.test_quantum_circuit tests.test_postprocess tests.test_pipeline_smoke || exit 1
SECTIONS=$("$PYTHON_BIN" pick_smoke_sections.py "$DATA_PATH") || exit 1
for TRAIN in 0.1 0.5; do
  TEST=$("$PYTHON_BIN" -c "print(round(1 - $TRAIN, 2))")
  echo "== 1. train $TRAIN on $SECTIONS"
  "$PYTHON_BIN" -u main.py --adata "$DATA_PATH" --output-dir "$S/train/spatial_q_hybrid_seed42" --device cuda:0 --seed 42 \
    --test-fractions "$TEST" --no-h5ad --head spatial_q_hybrid --spatial-entanglement star \
    --sections "$SECTIONS" --epochs 5 || exit 1
  echo "== 2. lambda selection $TRAIN"
  "$PYTHON_BIN" -u step2_select_lambda.py --train-dir "$S/train" --seed 42 --ratios "$TRAIN" --adata "$DATA_PATH" \
    --lams 0.5 2 8 --out "$S/lambda" || exit 1
  echo "== 3. QAOA smoothing $TRAIN"
  "$PYTHON_BIN" -u step3_qaoa_smoothing.py --train-dir "$S/train" --lambda-dir "$S/lambda" --seed 42 --ratios "$TRAIN" \
    --adata "$DATA_PATH" --angle-sections 2 --resume --out "$S/qaoa" || exit 1
done
echo "== 4. h5ad export + test metrics"
"$PYTHON_BIN" -u step4_export_h5ad.py --train-dir "$S/train" --qaoa-dir "$S/qaoa" --lambda-dir "$S/lambda" \
  --adata "$DATA_PATH" --out "$S/final" --no-expression || exit 1
echo "== 5. figures"
"$PYTHON_BIN" -u step5_plots.py --h5ad "$S/final/SEAAD_MTG_MERFISH_quantum_layer_model.h5ad" --metrics-dir "$S/final" \
  --out "$S/figures" --sections ${SECTIONS//,/ } || exit 1
"$PYTHON_BIN" - "$S" <<'PY' || exit 1
import sys, glob, pandas as pd
s = sys.argv[1]
pd.set_option("display.width", 200)
print(pd.read_csv(f"{s}/final/test_metrics_summary_mean.csv").T.to_string())
print(pd.read_csv(f"{s}/final/temperature_selection.csv").to_string())
pngs = sorted(glob.glob(f"{s}/figures/**/*.png", recursive=True))
print(len(pngs), "PNGs, e.g.", pngs[:4])
assert len(pngs) == 1 + 2 * (1 + 2 + 2), len(pngs)
PY
echo "SMOKE_V11_OK"
