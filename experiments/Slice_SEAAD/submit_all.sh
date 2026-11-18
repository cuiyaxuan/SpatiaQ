#!/bin/bash
# Submit the whole pipeline with dependencies (run inside the QuantumReuploadST_v11 folder):
#   bash submit_all.sh
# Array tasks 0-20 = 3 seeds x 7 train fractions; task i of each step waits only for task i of the step before.
# train (GPU) -> lambda (CPU) -> QAOA smoothing (CPU) -> h5ad + metrics -> figures
set -e
mkdir -p logs
TRAIN=$(sbatch --parsable --array=0-20 run_train.sh)
LAMBDA=$(sbatch --parsable --array=0-20 --dependency=aftercorr:$TRAIN run_lambda.sh)
QAOA=$(sbatch --parsable --array=0-20 --dependency=aftercorr:$LAMBDA run_qaoa.sh)
EXPORT=$(sbatch --parsable --dependency=afterany:$QAOA run_export.sh)
PLOTS=$(sbatch --parsable --dependency=afterok:$EXPORT run_plots.sh)
echo "train=$TRAIN lambda=$LAMBDA qaoa=$QAOA export=$EXPORT plots=$PLOTS" | tee submitted_jobs_v11.txt
squeue -u "$USER"
