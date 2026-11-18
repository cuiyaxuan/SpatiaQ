#!/usr/bin/env bash
#SBATCH -p general
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --job-name=spatiaq-setup
#SBATCH --output=logs/spatiaq-setup-%j.log
#SBATCH --error=logs/spatiaq-setup-%j.log

# Slurm partition above (-p general) is the CPU partition on IU Quartz: change it, or pass -p <partition>.
#
# Create the Python environment for SpatiaQ and all five experiments in ./.venv (installs only; it imports
# nothing heavy, so it is fine on a login node).  The checks run on a GPU node: sbatch check_env_gpu.sh.
#
# Usage, from this folder (needs internet; IU login nodes have it):
#     bash setup_env.sh                 # on the login node
#     sbatch setup_env.sh               # or as a CPU job, if your compute nodes can reach pypi.org
#
# Settings (environment variables, all optional):
#     PY_MODULE        Lmod module that provides Python >= 3.9, loaded before the venv is created
#                      (e.g. PY_MODULE=python/gpu/3.11.5 on IU Quartz). Default: none, use python3 on PATH.
#     BASE_PYTHON      interpreter used to create the venv (default: python3 after the module is loaded)
#     VENV_DIR         where to create the environment (default: .venv in this folder)
#     TORCH_SPEC       what to pip-install for PyTorch (default: torch; e.g. "torch==2.4.1")
#     TORCH_INDEX_URL  optional PyTorch wheel index, e.g. https://download.pytorch.org/whl/cu121
#
# Afterwards, in every new shell (and before every sbatch):   source activate_env.sh

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
ROOT=$(pwd)
mkdir -p logs

PY_MODULE="${PY_MODULE:-}"
VENV_DIR="${VENV_DIR:-.venv}"
TORCH_SPEC="${TORCH_SPEC:-torch}"
[[ "$VENV_DIR" = /* ]] || VENV_DIR="$ROOT/$VENV_DIR"

# 1. Base Python from the cluster module system (only needed to create the venv)
if [[ -n "$PY_MODULE" && ! -x "$VENV_DIR/bin/python" ]]; then
  if ! type module >/dev/null 2>&1; then
    for init in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh "${LMOD_PKG:-/nonexistent}/init/bash"; do
      [[ -f "$init" ]] && { source "$init"; break; }
    done
  fi
  if type module >/dev/null 2>&1; then
    echo "== module load $PY_MODULE"
    module load "$PY_MODULE" || { echo "module load $PY_MODULE failed; run 'module avail python' and set PY_MODULE" >&2; exit 1; }
  else
    echo "== no module command found; using the python3 on PATH"
  fi
fi
unset PYTHONPATH

# 2. Virtual environment (reused if it already exists)
if [[ -x "$VENV_DIR/bin/python" ]]; then
  echo "== reusing existing $VENV_DIR"
else
  BASE_PYTHON="${BASE_PYTHON:-python3}"
  command -v "$BASE_PYTHON" >/dev/null 2>&1 || { echo "Python not found: $BASE_PYTHON" >&2; exit 1; }
  "$BASE_PYTHON" - <<'PY' || { echo "Python >= 3.9 is required (spatialLIBD needs pandas>=2 / scanpy>=1.10)" >&2; exit 1; }
import sys
print("base python:", sys.executable, sys.version.split()[0])
sys.exit(0 if sys.version_info >= (3, 9) else 1)
PY
  echo "== creating $VENV_DIR"
  "$BASE_PYTHON" -m venv "$VENV_DIR"
fi

# From here on use exactly the environment that activate_env.sh gives the jobs: the base interpreter's lib/
# only, without the module's CUDA 11.8 / NCCL libraries (they break `import torch` from pip).
HOME_BIN="$(sed -n 's/^home *= *//p' "$VENV_DIR/pyvenv.cfg")"
export LD_LIBRARY_PATH="$(cd "$HOME_BIN/.." && pwd)/lib"
PY="$VENV_DIR/bin/python"
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' || {
  echo "$VENV_DIR uses Python $("$PY" -c 'import sys; print(sys.version.split()[0])'), but >= 3.9 is required." >&2
  echo "Remove it and run this script again:  deactivate 2>/dev/null; rm -rf $VENV_DIR; bash setup_env.sh" >&2
  exit 1
}

# 3. Packages: PyTorch first, then SpatiaQ with the experiment dependencies (anndata, scanpy, h5py)
"$PY" -m pip install --upgrade pip
echo "== installing $TORCH_SPEC"
if [[ -n "${TORCH_INDEX_URL:-}" ]]; then
  "$PY" -m pip install $TORCH_SPEC --index-url "$TORCH_INDEX_URL"
else
  "$PY" -m pip install $TORCH_SPEC
fi
echo "== installing SpatiaQ[experiments]"
"$PY" -m pip install ".[experiments]"

# 4. Light check only (package metadata; nothing is imported): which versions were installed
echo "== installed versions"
"$PY" -m pip list 2>/dev/null | grep -iE "^(torch|numpy|scipy|pandas|scikit-learn|matplotlib|anndata|scanpy|h5py|spatiaq) " || true

cat <<EOF

Installation finished: $PY
Next (from $ROOT):
  source activate_env.sh          # every new shell, and before every sbatch
  sbatch check_env_gpu.sh         # imports, GPU and all unit tests on a GPU node; log ends with SPATIAQ_ENV_OK
EOF
