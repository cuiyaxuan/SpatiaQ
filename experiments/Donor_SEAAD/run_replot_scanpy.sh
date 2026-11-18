#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
command -v "$PYTHON_BIN" >/dev/null 2>&1 || {
  echo "Python not found: $PYTHON_BIN (export PYTHON_BIN=/path/to/the/python that has spatiaq installed)" >&2
  exit 2
}

mkdir -p "$PROJECT_DIR/.matplotlib-cache" "$PROJECT_DIR/.numba-cache"
export MPLCONFIGDIR="$PROJECT_DIR/.matplotlib-cache"
export NUMBA_CACHE_DIR="$PROJECT_DIR/.numba-cache"

exec "$PYTHON_BIN" -u "$PROJECT_DIR/replot_spatial_scanpy.py" \
    --input "$PROJECT_DIR/results/final/QuantumReuploadST_v11_consensus.h5ad" \
    --output-dir "$PROJECT_DIR/results/final/spatial_png_scanpy_framed" \
    "$@"
