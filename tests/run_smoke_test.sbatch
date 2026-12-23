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
"${PYTHON}" -m model.pretrain_uva --help >/dev/null
"${PYTHON}" -m model.main_pretrain --help >/dev/null
"${PYTHON}" -m model.main_infer --help >/dev/null
"${PYTHON}" -m inference.canvas_base --help >/dev/null

# Statistical tests run in the separate survival analysis environment.
if [[ -n "${VALIDATION_PYTHON:-}" ]]; then
  "${VALIDATION_PYTHON}" "${REPOSITORY_ROOT}/tests/local_proximity_test.py"
  "${VALIDATION_PYTHON}" "${REPOSITORY_ROOT}/tests/cd20_cd8_spatial_survival_smoke_test.py"
fi
