#!/bin/bash
set -e
mkdir -p logs
TRAIN=$(sbatch --parsable --array=0-2 run_train_v11.sh)
QAOA=$(sbatch --parsable --array=0-2 --dependency=aftercorr:$TRAIN run_qaoa_v11.sh)
COLLECT=$(sbatch --parsable --dependency=afterok:$QAOA run_collect_v11.sh)
echo "train=$TRAIN qaoa=$QAOA collect=$COLLECT" | tee submitted_jobs_v11.txt
squeue -u "$USER"
