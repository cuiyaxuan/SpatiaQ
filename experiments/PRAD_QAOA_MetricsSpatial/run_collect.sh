#!/bin/bash
#SBATCH -p general
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --job-name=prad-collect
#SBATCH --output=logs/prad-collect-%j.log
#SBATCH --error=logs/prad-collect-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

PYTHON_BIN="${PYTHON_BIN:-python}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python environment is missing or not executable: ${PYTHON_BIN}" >&2
  exit 1
fi
"$PYTHON_BIN" -u collect_qaoa_results.py
