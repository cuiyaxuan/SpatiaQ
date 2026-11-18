#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON_BIN:-python}"
command -v "$PYTHON_BIN" >/dev/null 2>&1 || {
  echo "Python not found: $PYTHON_BIN (export PYTHON_BIN=/path/to/the/python that has spatiaq installed)" >&2
  exit 2
}

"$PYTHON_BIN" - <<'PY'
import anndata, h5py, matplotlib, numpy, pandas, scanpy, scipy, sklearn, torch, spatiaq
print("torch", torch.__version__, "CUDA build", torch.version.cuda)
import spatiaq.hybrid.model, spatiaq.hybrid.qaoa_core
print("spatiaq", spatiaq.__version__, "OK")
PY
"$PYTHON_BIN" -m unittest discover -s tests -v
echo "environment OK: $(command -v "$PYTHON_BIN")"
