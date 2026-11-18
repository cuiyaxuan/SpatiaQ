#!/usr/bin/env bash
#SBATCH -p h100-single
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=36:00:00
#SBATCH --job-name=v12replot
#SBATCH --output=logs/v12replot-%j.log

set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT_DIR"
mkdir -p logs

bash "$PROJECT_DIR/run_replot_scanpy.sh" "$@"
