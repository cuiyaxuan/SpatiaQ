#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PROJECT_DIR="$PWD"
source "$PROJECT_DIR/common.sh"
FOLDS=$("$PYTHON_BIN" folds.py --donor-map "$DONOR_MAP" --count)
TASKS=$((FOLDS * 3))
LAST=$((TASKS - 1))
TRAIN=$(sbatch --parsable --array="0-${LAST}%3" run_train.sh)
QAOA=$(sbatch --parsable --array="0-${LAST}%3" --dependency="aftercorr:$TRAIN" run_qaoa.sh)
COLLECT=$(sbatch --parsable --dependency="afterok:$QAOA" run_collect.sh)
echo "train=$TRAIN qaoa=$QAOA collect=$COLLECT folds=$FOLDS tasks=$TASKS" | tee submitted_jobs.txt
squeue -u "$USER"

