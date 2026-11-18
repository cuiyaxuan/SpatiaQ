# Activate the SpatiaQ environment in the current shell.  SOURCE this file, do not run it:
#
#     source activate_env.sh
#
# Slurm jobs submitted afterwards from this shell inherit the environment (PYTHON_BIN, LD_LIBRARY_PATH, ...).
#
# Why this file exists: the venv's python is a link to the interpreter it was created from (on IU Quartz the
# python/gpu/3.11.5 module).  That interpreter needs only its own lib/ directory (libpython3.11.so).  The module
# also puts CUDA 11.8, NCCL and cupti on LD_LIBRARY_PATH; those shadow the CUDA 12 libraries that pip installed
# together with torch, and `import torch` then hangs.  So LD_LIBRARY_PATH is reset to the interpreter's lib/ only.

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "Use:  source ${BASH_SOURCE[0]}   (running it with bash cannot change the current shell)" >&2
  exit 1
fi

_SQ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_SQ_VENV="${VENV_DIR:-.venv}"
[[ "$_SQ_VENV" = /* ]] || _SQ_VENV="$_SQ_ROOT/$_SQ_VENV"

if [[ ! -x "$_SQ_VENV/bin/python" || ! -f "$_SQ_VENV/pyvenv.cfg" ]]; then
  echo "No environment at $_SQ_VENV - run setup_env.sh first." >&2
  return 1
fi

unset PYTHONPATH
_SQ_HOME="$(sed -n 's/^home *= *//p' "$_SQ_VENV/pyvenv.cfg")"
export LD_LIBRARY_PATH="$(cd "$_SQ_HOME/.." && pwd)/lib"

source "$_SQ_VENV/bin/activate"
export PYTHON_BIN="$_SQ_VENV/bin/python"
export MPLCONFIGDIR="$_SQ_ROOT/.matplotlib-cache" NUMBA_CACHE_DIR="$_SQ_ROOT/.numba-cache"
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$_SQ_ROOT/logs"

if "$PYTHON_BIN" -c "import sys" 2>/dev/null; then
  echo "SpatiaQ environment active: PYTHON_BIN=$PYTHON_BIN"
  echo "  LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
else
  echo "Warning: $PYTHON_BIN does not start with LD_LIBRARY_PATH=$LD_LIBRARY_PATH" >&2
fi
unset _SQ_ROOT _SQ_VENV _SQ_HOME
