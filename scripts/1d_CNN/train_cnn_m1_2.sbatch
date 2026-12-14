#!/bin/bash
#SBATCH --job-name=cnn_m1_train
#SBATCH --account=PAS2608
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=logs/cnn_m1_%j.out
#SBATCH --error=logs/cnn_m1_%j.err

# GPU training of the CNN M1 model. Requires the cache from build_cnn_cache.sbatch
# (and models/split_table.csv.gz from the BDT notebook).
#
# All scripts live in /users/PAS2608/youwei/RNO_G/Deep_learning_RNOG/TS_ML/scripts/1d_CNN/
# Submit from that directory (run "mkdir -p logs" there once, SBATCH log paths are relative).
#
# Submit (full trace):  sbatch train_cnn_m1.sbatch
# Noise only (0-500):   sbatch --export=ALL,TRAIN_ARGS="--sample-start 0 --sample-end 500" train_cnn_m1.sbatch
# Late window:          sbatch --export=ALL,TRAIN_ARGS="--sample-start 1000 --sample-end 2000" train_cnn_m1.sbatch
# After a timeout:      same command as the original run, with --resume appended to TRAIN_ARGS
#                       (the window selects the output dir, so use the same window to resume).
# Quick check:          sbatch --time=00:30:00 --export=ALL,TRAIN_ARGS="--debug" train_cnn_m1.sbatch
# Chain after cache:    CACHE=$(sbatch --parsable build_cnn_cache.sbatch)
#                       sbatch --dependency=afterok:$CACHE train_cnn_m1.sbatch
# The cache stores the full trace, so changing the window needs no cache rebuild.
#
# If your cluster rejects --gpus-per-node, use "#SBATCH --gres=gpu:1" instead,
# and check the partition name with: sinfo -s

set +u
source ~/.bashrc
set -u

SCRIPT_DIR=/users/PAS2608/youwei/RNO_G/Deep_learning_RNOG/TS_ML/scripts/1d_CNN
cd /users/PAS2608/youwei/RNO_G/Deep_learning_RNOG/TS_ML

workon ts_ml

set -eo pipefail
export PYTHONUNBUFFERED=1

echo "host: $(hostname) | job: ${SLURM_JOB_ID} | cpus: ${SLURM_CPUS_PER_TASK} | start: $(date)"
nvidia-smi || echo "nvidia-smi not available"

python - <<'PYCHECK'
import torch
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "No CUDA device visible: check the partition / GPU request and that ts_ml has a CUDA build of torch"
PYCHECK

python -u "$SCRIPT_DIR/train_cnn_m1_coral.py" --stage train ${TRAIN_ARGS:-}

echo "finished: $(date)"
