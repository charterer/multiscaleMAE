#!/usr/bin/env bash
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=external_validation_repro
#SBATCH --output=%x_%j.log

set -euo pipefail
REPOSITORY_ROOT="${REPOSITORY_ROOT:-$(pwd)}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPOSITORY_ROOT}/outputs/current_uva_64um}"
PYTHON="${PYTHON:-python}"
: "${FEATURES_CSV:?Set FEATURES_CSV to the current patient feature table}"
: "${CLINICAL_CSV:?Set CLINICAL_CSV to the authorized clinical input}"
mkdir -p "${OUTPUT_DIR}"

"${PYTHON}" "${REPOSITORY_ROOT}/external_validation/analyze_local_proximity.py" \
  --features "${FEATURES_CSV}" \
  --clinical "${CLINICAL_CSV}" \
  --output-dir "${OUTPUT_DIR}" \
  --expected "${REPOSITORY_ROOT}/external_validation/source_data/expected_local_proximity_64um.csv"
