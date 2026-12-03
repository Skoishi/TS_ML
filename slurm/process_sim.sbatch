#!/bin/bash
#SBATCH --export=NONE
#SBATCH --job-name=rnog_ml_sim
#SBATCH --account=PAS2608
#SBATCH --partition=cpu
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=logs/sim_%A_%a.out
#SBATCH --error=logs/sim_%A_%a.err

# set -euo pipefail

set +u
source ~/.bashrc
set -u

cd /users/PAS2608/youwei/RNO_G/Deep_learning_RNOG/TS_ML

workon ts_ml

SIM_LIST=${SIM_LIST:-slurm/lists/nc_cr_proxy_nur_new_sim_full.txt}
SIM_FILES_PER_TASK=${SIM_FILES_PER_TASK:-1}
START_LINE=$((SLURM_ARRAY_TASK_ID * SIM_FILES_PER_TASK + 1))
END_LINE=$((START_LINE + SIM_FILES_PER_TASK - 1))
SIM_FILES=$(sed -n "${START_LINE},${END_LINE}p" "${SIM_LIST}")
if [[ -z "${SIM_FILES}" ]]; then
  echo "No simulation files on lines ${START_LINE}-${END_LINE} of ${SIM_LIST}; exiting."
  exit 0
fi

echo "Processing simulation files on lines ${START_LINE}-${END_LINE} of ${SIM_LIST}"

while IFS= read -r SIM_FILE; do
  if [[ -z "${SIM_FILE}" ]]; then
    continue
  fi
  echo "Processing simulation file ${SIM_FILE}"
  which python
  python --version
  python scripts/build_ml_run_h5.py \
    --config configs/my_config_sim.yaml \
    --input-file "${SIM_FILE}"
done <<< "${SIM_FILES}"
