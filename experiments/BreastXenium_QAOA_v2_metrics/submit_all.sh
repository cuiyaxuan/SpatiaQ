#!/bin/bash
set -euo pipefail
mkdir -p logs
TRAIN=$(sbatch --parsable --array=0-8 run_train.sh)
LAMBDA=$(sbatch --parsable --array=0-2 --dependency=afterok:$TRAIN run_lambda.sh)
QAOA=$(sbatch --parsable --array=0-2 --dependency=aftercorr:$LAMBDA run_qaoa.sh)
COLLECT=$(sbatch --parsable --dependency=afterok:$QAOA run_collect.sh)
EXPORT=$(sbatch --parsable --dependency=afterok:$COLLECT run_export_h5ad.sh)
PLOT=$(sbatch --parsable --dependency=afterok:$EXPORT run_visualize.sh)
echo "train=$TRAIN lambda=$LAMBDA qaoa=$QAOA collect=$COLLECT export=$EXPORT plot=$PLOT" | tee submitted_jobs.txt
squeue -u "$USER"
