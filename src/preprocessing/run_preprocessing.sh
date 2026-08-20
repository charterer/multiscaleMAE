#!/usr/bin/env bash
# Portable preprocessing template. Required variables: INPUT_TIFF_DIR and
# OUTPUT_DIR. SCME additionally requires CELL_ANNOTATION_DIR.

#SBATCH --time=0-12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=50G
#SBATCH --job-name=multiscale_mae_preprocess
#SBATCH --output=%x_%j.log

set -euo pipefail

: "${INPUT_TIFF_DIR:?Set INPUT_TIFF_DIR to the multiplex TIFF directory}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to the preprocessed output directory}"

PIPELINE="${PIPELINE:-LTME}"
if [[ "${PIPELINE}" == "LTME" ]]; then
  TILE_SIZE="${TILE_SIZE:-64}"
else
  TILE_SIZE="${TILE_SIZE:-16}"
  : "${CELL_ANNOTATION_DIR:?SCME requires CELL_ANNOTATION_DIR}"
fi
MODE="${MODE:-full}"

mkdir -p "${OUTPUT_DIR}"
export PYTHONPATH="$(pwd)/src${PYTHONPATH:+:$PYTHONPATH}"

command=(
  python -m preprocessing.preprocess
  --input-dir "${INPUT_TIFF_DIR}"
  --output-dir "${OUTPUT_DIR}"
  --tile-size "${TILE_SIZE}"
  --mode "${MODE}"
  --pipeline "${PIPELINE}"
)
if [[ "${PIPELINE}" == "SCME" ]]; then
  command+=(--cell-annotation-dir "${CELL_ANNOTATION_DIR}")
fi
"${command[@]}"
