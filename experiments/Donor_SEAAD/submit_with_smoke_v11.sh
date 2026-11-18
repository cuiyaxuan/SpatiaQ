#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p logs

SMOKE=$(sbatch --parsable run_smoke_v11.sh)
TRAIN=$(sbatch --parsable --array=0-2 --dependency="afterok:$SMOKE" run_train_v11.sh)
QAOA=$(sbatch --parsable --array=0-2 --dependency="aftercorr:$TRAIN" run_qaoa_v11.sh)
COLLECT=$(sbatch --parsable --dependency="afterok:$QAOA" run_collect_v11.sh)

echo "smoke=$SMOKE train=$TRAIN qaoa=$QAOA collect=$COLLECT" \
  | tee submitted_jobs_v11.txt
echo "Production starts only if smoke exits successfully."
squeue -u "$USER"
