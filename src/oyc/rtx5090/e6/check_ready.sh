#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=runs/e6_gain_kl
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
for i in {1..300}; do
    if test -f "$out/student/epoch4.pt"; then break; fi
    if grep -q Traceback "$out/train.log"; then exit 1; fi
    sleep 4
done
test -f "$out/student/epoch4.pt"
if ! test -s "$out/G5/gain.joblib"; then
    bash e6/fit_one.sh G5 > "$out/G5.log" 2>&1
fi
.venv/bin/python -u -m e6.evaluate --out "$out/dev30"
