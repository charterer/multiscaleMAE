#!/usr/bin/env bash
# Portable embedding and clustering template. Required variables:
# MODEL_PATH, DATA_PATH, and SAVE_PATH.

#SBATCH --time=0-08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --job-name=multiscale_mae_infer
#SBATCH --output=%x_%j.log

set -euo pipefail
: "${NORMALIZATION_PATH:?Set NORMALIZATION_PATH to the training normalization JSON}"

: "${MODEL_PATH:?Set MODEL_PATH to a trained checkpoint}"
: "${DATA_PATH:?Set DATA_PATH to the preprocessed tile directory}"
: "${SAVE_PATH:?Set SAVE_PATH to the embedding output directory}"

PIPELINE="${PIPELINE:-LTME}"
if [[ "${PIPELINE}" == "LTME" ]]; then
  TILE_SIZE="${TILE_SIZE:-64}"
  N_CLUSTERS="${N_CLUSTERS:-40}"
else
  TILE_SIZE="${TILE_SIZE:-16}"
  N_CLUSTERS="${N_CLUSTERS:-50}"
fi

BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-8}"
CHANNEL_NAMES_PATH="${CHANNEL_NAMES_PATH:-${DATA_PATH}/common_channels.txt}"
CHANNEL_MAP_PATH="${CHANNEL_MAP_PATH:-${DATA_PATH}/channels.csv}"

mkdir -p "${SAVE_PATH}"
export PYTHONPATH="$(pwd)/src${PYTHONPATH:+:$PYTHONPATH}"

python -m inference.canvas_base \
  --pipeline "${PIPELINE}" \
  --model_path "${MODEL_PATH}" \
  --data_path "${DATA_PATH}" \
  --save_path "${SAVE_PATH}" \
  --tile_size "${TILE_SIZE}" \
  --n_clusters "${N_CLUSTERS}" \
  --batch_size "${BATCH_SIZE}" \
  --num_workers "${NUM_WORKERS}" \
  --channel_names_path "${CHANNEL_NAMES_PATH}" \
  --normalization_path "${NORMALIZATION_PATH}" \
  --channel_map_path "${CHANNEL_MAP_PATH}"
