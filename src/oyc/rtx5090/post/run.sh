#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
.venv/bin/python -u -m post.gate
.venv/bin/python -u -m post.evaluate
echo COMPLETE
