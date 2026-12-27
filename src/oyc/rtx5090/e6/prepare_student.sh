#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
out=runs/e6_gain_kl
for step in {1..180}; do
    if test -f weights/PIDNet_L_Cityscapes_val.pt; then break; fi
    sleep 5
done
test -f weights/PIDNet_L_Cityscapes_val.pt
.venv/bin/python -u -m e6.distill --smoke --out "$out/check_l"
.venv/bin/python -u -m e6.distill --out "$out/student"
