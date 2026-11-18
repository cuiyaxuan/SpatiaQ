#!/bin/bash
#SBATCH -p h100-single
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --job-name=spatiaq-check
#SBATCH --output=logs/spatiaq-check-%j.log
#SBATCH --error=logs/spatiaq-check-%j.log

# Slurm partition above (-p h100-single) is the GPU partition on IU Quartz: change it, or pass -p <partition>.
#
# Check the SpatiaQ environment on a GPU compute node (nothing heavy runs on the login node):
#   1. import every dependency, one at a time, with timings (a stuck import prints where it hangs)
#   2. torch sees the GPU and can compute on it
#   3. `spatiaq info`, the package tests and the unit tests of all five experiments
# Submit from the SpatiaQ folder after `source activate_env.sh`:
#     sbatch check_env_gpu.sh                 (add -A <account> -p <gpu partition> for your cluster)
# The log ends with SPATIAQ_ENV_OK when everything passed.

set -o pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
source ./activate_env.sh || exit 2
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
echo "node: $(hostname)   job: ${SLURM_JOB_ID:-none}   $(date)"

echo "== 1. imports"
for m in numpy scipy pandas sklearn matplotlib.pyplot h5py anndata torch scanpy spatiaq; do
  start=$(date +%s)
  timeout 900 "$PYTHON_BIN" -c "import faulthandler; faulthandler.dump_traceback_later(600, exit=True); import $m" \
    || { echo "IMPORT FAILED OR TIMED OUT: $m"; exit 3; }
  echo "   import $m: $(( $(date +%s) - start )) s"
done

echo "== 2. torch + GPU"
"$PYTHON_BIN" - <<'PY' || exit 4
import sys, torch
print("   python", sys.version.split()[0], "| torch", torch.__version__, "| CUDA build", torch.version.cuda)
print("   CUDA available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "torch does not see a GPU"
print("   GPU:", torch.cuda.get_device_name(0))
x = torch.randn(2048, 2048, device="cuda")
torch.cuda.synchronize()
print("   matmul on GPU ok, trace =", float(torch.trace(x @ x.T)))
PY

echo "== 3. spatiaq info + package tests"
"$PYTHON_BIN" -m spatiaq info || exit 5
"$PYTHON_BIN" -m unittest discover -s tests || exit 6

echo "== 4. experiment unit tests"
fail=0
for d in PRAD_QAOA_MetricsSpatial BreastXenium_QAOA_v2_metrics Slice_SEAAD Donor_SEAAD spatialLIBD_LOSO_HVG3000; do
  echo "-- $d"
  (cd "experiments/$d" && "$PYTHON_BIN" -m unittest discover -s tests -t .) || { echo "FAILED: $d"; fail=1; }
done
[[ $fail == 0 ]] || exit 7

echo "SPATIAQ_ENV_OK"
