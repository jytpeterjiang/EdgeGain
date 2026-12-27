#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
out=runs/e6_gain_kl
python=.venv/bin/python
"$python" -u -m e6.evaluate --split edge_dev --n 0 --out "$out/dev150"
"$python" -u -m e6.evaluate --split val --n 0 --out "$out/val500"
echo COMPLETE
