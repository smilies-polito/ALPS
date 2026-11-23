#!/bin/bash
#SBATCH --job-name=alps
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=%x_%j.out
# Runs one stage: sbatch --export=ALL,STAGE=04_features [resources] workflow/slurm/stage.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export JOBS="${SLURM_CPUS_PER_TASK:-1}" THREADS="${SLURM_CPUS_PER_TASK:-1}"
echo "host=$(hostname) stage=${STAGE} cpus=${JOBS} start=$(date -Is)"
bash "workflow/${STAGE}.sh"
echo "STAGE_DONE ${STAGE} $(date -Is)"
