#!/usr/bin/env bash
# Portable multi-GPU training template. Submit with sbatch or run in an
# allocated GPU session. Required variables: DATA_PATH and OUTPUT_DIR.

#SBATCH --time=3-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:4
#SBATCH --mem=160G
#SBATCH --job-name=multiscale_mae_train
#SBATCH --output=%x_%j.log

set -euo pipefail
: "${NORMALIZATION_PATH:?Set NORMALIZATION_PATH to the training normalization JSON}"

: "${DATA_PATH:?Set DATA_PATH to the preprocessed tile directory}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to the checkpoint directory}"

PIPELINE="${PIPELINE:-LTME}"
if [[ "${PIPELINE}" == "LTME" ]]; then
  TILE_SIZE="${TILE_SIZE:-128}"
else
  TILE_SIZE="${TILE_SIZE:-20}"
fi

EPOCHS="${EPOCHS:-550}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
NUM_WORKERS="${NUM_WORKERS:-8}"
LOG_DIR="${LOG_DIR:-${OUTPUT_DIR}/tensorboard}"
CHANNEL_NAMES_PATH="${CHANNEL_NAMES_PATH:-${DATA_PATH}/common_channels.txt}"
CHANNEL_MAP_PATH="${CHANNEL_MAP_PATH:-${DATA_PATH}/channels.csv}"

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"
export PYTHONPATH="$(pwd)/src${PYTHONPATH:+:$PYTHONPATH}"

torchrun \
  --standalone \
  --nnodes=1 \
  --nproc_per_node="${NPROC_PER_NODE}" \
  -m model.main_pretrain \
  --pipeline "${PIPELINE}" \
  --epochs "${EPOCHS}" \
  --augmentation "${AUGMENTATION:-historical}" \
  --batch_size "${BATCH_SIZE}" \
  --tile_size "${TILE_SIZE}" \
  --num_workers "${NUM_WORKERS}" \
  --data_path "${DATA_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --log_dir "${LOG_DIR}" \
  --channel_names_path "${CHANNEL_NAMES_PATH}" \
  --normalization_path "${NORMALIZATION_PATH}" \
  --channel_map_path "${CHANNEL_MAP_PATH}"
