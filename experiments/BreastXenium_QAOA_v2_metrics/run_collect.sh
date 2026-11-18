#!/bin/bash
#SBATCH -p general
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --job-name=bx-collect
#SBATCH --output=logs/bx-collect-%j.log
#SBATCH --error=logs/bx-collect-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
command -v "$PYTHON_BIN" >/dev/null 2>&1 || {
  echo "Python not found: $PYTHON_BIN (export PYTHON_BIN=/path/to/the/python that has spatiaq installed)" >&2
  exit 2
}
"$PYTHON_BIN" -u step4_collect.py
