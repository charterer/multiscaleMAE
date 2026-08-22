#!/usr/bin/env bash
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=external_validation_repro
#SBATCH --output=%x_%j.log

set -euo pipefail
REPOSITORY_ROOT="${REPOSITORY_ROOT:-$(pwd)}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPOSITORY_ROOT}/outputs/external_validation}"
PYTHON="${PYTHON:-python}"
mkdir -p "${OUTPUT_DIR}"

"${PYTHON}" "${REPOSITORY_ROOT}/external_validation/analyze_cd20_cd8_spatial_survival.py" \
  --input "${REPOSITORY_ROOT}/external_validation/source_data/cd20_cd8_spatial_survival_input.csv" \
  --output-dir "${OUTPUT_DIR}" \
  --expected "${REPOSITORY_ROOT}/external_validation/source_data/expected_cd20_cd8_spatial_result.json"
