#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PROJECT_DIR="$PWD"
source "$PROJECT_DIR/common.sh"
FOLDS=$("$PYTHON_BIN" folds.py --donor-map "$DONOR_MAP" --count)
TASKS=$((FOLDS * 3))
LAST=$((TASKS - 1))
SMOKE=$(sbatch --parsable run_smoke.sh)
TRAIN=$(sbatch --parsable --array="0-${LAST}%3" --dependency="afterok:$SMOKE" run_train.sh)
QAOA=$(sbatch --parsable --array="0-${LAST}%3" --dependency="aftercorr:$TRAIN" run_qaoa.sh)
COLLECT=$(sbatch --parsable --dependency="afterok:$QAOA" run_collect.sh)
echo "smoke=$SMOKE train=$TRAIN qaoa=$QAOA collect=$COLLECT folds=$FOLDS tasks=$TASKS" | tee submitted_jobs.txt
echo "Production starts only after the smoke test succeeds."
squeue -u "$USER"

