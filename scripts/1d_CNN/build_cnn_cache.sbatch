#!/bin/bash
#SBATCH --job-name=cnn_m1_cache
#SBATCH --account=PAS2608
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/cnn_cache_%j.out
#SBATCH --error=logs/cnn_cache_%j.err

# CPU job: extract the 4 phased-array channels from the HDF5 shards into a float16 memmap cache,
# then write the pre-flight checks (noise level by class, example traces) to models/cnn_m1/.
# Run this once; training reuses the cache. Needs models/split_table.csv.gz from the BDT notebook.
#
# Submit (from scripts/1d_CNN/, after "mkdir -p logs"):  sbatch build_cnn_cache.sbatch
# Rebuild: sbatch --export=ALL,CACHE_ARGS="--rebuild-cache" build_cnn_cache.sbatch
# Cache size is about 16 KB per event (1M events ~ 16 GB). To keep it out of your home directory,
# pass e.g. CACHE_ARGS="--cache-dir /fs/ess/PAS2608/youwei/pa4" here AND in the training job.

set +u
source ~/.bashrc
set -u

SCRIPT_DIR=/users/PAS2608/youwei/RNO_G/Deep_learning_RNOG/TS_ML/scripts/1d_CNN
cd /users/PAS2608/youwei/RNO_G/Deep_learning_RNOG/TS_ML

workon ts_ml

set -eo pipefail
export PYTHONUNBUFFERED=1

echo "host: $(hostname) | job: ${SLURM_JOB_ID} | cpus: ${SLURM_CPUS_PER_TASK} | start: $(date)"

python -u "$SCRIPT_DIR/train_cnn_m1.py" --stage cache ${CACHE_ARGS:-}

echo "finished: $(date)"
