#!/bin/bash
set -euo pipefail
mkdir -p logs
TRAIN_JOB=$(sbatch --parsable --array=0-17 run_train_test.sh)
SELECT_JOB=$(sbatch --parsable --array=0-17 --dependency=aftercorr:${TRAIN_JOB} run_select_qubo.sh)
QAOA_JOB=$(sbatch --parsable --array=0-17 --dependency=aftercorr:${SELECT_JOB} run_qaoa.sh)
COLLECT_JOB=$(sbatch --parsable --dependency=afterok:${QAOA_JOB} run_collect.sh)
echo "train=${TRAIN_JOB} select=${SELECT_JOB} qaoa=${QAOA_JOB} collect=${COLLECT_JOB}" | tee submitted_jobs.txt
squeue -u "$USER"
