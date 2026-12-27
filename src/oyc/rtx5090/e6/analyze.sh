#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
out=runs/e6_gain_kl
.venv/bin/python -u -m e6.report_full
.venv/bin/python -u -m e6.cases_full
echo ANALYSIS_COMPLETE
