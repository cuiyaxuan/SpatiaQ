#!/usr/bin/env bash
set -euo pipefail

# Slurm copies the submitted script into /var/spool.  Every job therefore uses
# SLURM_SUBMIT_DIR, then sources this real project-local file.
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}"
cd "$PROJECT_DIR"
# PYTHON_BIN: explicit value > this folder's .venv (made by setup_env.sh) > python on PATH
if [[ -z "${PYTHON_BIN:-}" && -x "$PROJECT_DIR/.venv/bin/python" ]]; then PYTHON_BIN="$PROJECT_DIR/.venv/bin/python"; fi
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_DIR:?export DATA_DIR=/path/to/the spatialLIBD h5ad folder (see the Data section of the top-level README)}"
DONOR_MAP="${DONOR_MAP:-$PROJECT_DIR/donor_map.json}"

command -v "$PYTHON_BIN" >/dev/null 2>&1 || {
  echo "Python environment not found: $PYTHON_BIN" >&2
  echo "Run bash setup_env.sh or export PYTHON_BIN=/path/to/python" >&2
  exit 2
}
mkdir -p logs .matplotlib-cache .numba-cache
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PROJECT_DIR/.matplotlib-cache}"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$PROJECT_DIR/.numba-cache}"

