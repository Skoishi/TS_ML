#!/bin/bash
#SBATCH --job-name=rnog_ml_data
#SBATCH --account=PAS2608
#SBATCH --partition=cpu
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --output=logs/data_%A_%a.out
#SBATCH --error=logs/data_%A_%a.err


set +u
source ~/.bashrc
set -u

cd /users/PAS2608/youwei/RNO_G/Deep_learning_RNOG/TS_ML

workon ts_ml

if [[ -n "${RUN_LIST:-}" ]]; then
  RUN_LIST_LINE=$((SLURM_ARRAY_TASK_ID + 1))
  RUN_NUMBER=$(sed -n "${RUN_LIST_LINE}p" "${RUN_LIST}")
  if [[ -z "${RUN_NUMBER}" ]]; then
    echo "No run number on line ${RUN_LIST_LINE} of ${RUN_LIST}; exiting."
    exit 0
  fi
else
  : "${RUN_START:?Set RUN_START or RUN_LIST. Example: sbatch --array=0-99 --export=ALL,RUN_START=1000 slurm/process_data.sbatch}"
  RUN_NUMBER=$((RUN_START + SLURM_ARRAY_TASK_ID))
  if [[ -n "${RUN_END:-}" ]] && (( RUN_NUMBER > RUN_END )); then
    echo "RUN_NUMBER=${RUN_NUMBER} is larger than RUN_END=${RUN_END}; exiting."
    exit 0
  fi
fi

echo "Processing station 23 run ${RUN_NUMBER}"

python scripts/build_ml_run_h5.py \
  --config configs/my_config_run_LT.yaml \
  --run "${RUN_NUMBER}"
