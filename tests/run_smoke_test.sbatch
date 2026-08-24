#!/usr/bin/env bash
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=multiscale_mae_smoke
#SBATCH --output=%x_%j.log

set -euo pipefail
REPOSITORY_ROOT="${REPOSITORY_ROOT:-$(pwd)}"
PYTHON="${PYTHON:-python}"
export PYTHONPATH="${REPOSITORY_ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"

"${PYTHON}" "${REPOSITORY_ROOT}/tests/smoke_test.py"
"${PYTHON}" "${REPOSITORY_ROOT}/tests/cd20_cd8_spatial_survival_smoke_test.py"
"${PYTHON}" "${REPOSITORY_ROOT}/external_validation/audit_event_status_sensitivity.py" \
  --input "${REPOSITORY_ROOT}/external_validation/source_data/cd20_cd8_spatial_survival_input.csv" \
  >/dev/null
"${PYTHON}" -m model.main_pretrain --help >/dev/null
"${PYTHON}" -m model.main_infer --help >/dev/null
"${PYTHON}" -m inference.canvas_base --help >/dev/null
