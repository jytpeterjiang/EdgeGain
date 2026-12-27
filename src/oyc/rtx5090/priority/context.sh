#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=4
out=runs/context42
py=.venv/bin/python
edge=runs/heads/native_2_ep4.pt
ctx() { "$py" -u -m priority.local_context "$@" --edge "$edge" --models E6A E6B --seed 42; }
ctx smoke
ctx train --batch 2 --n 2 --epochs 1 --out "$out/smoke2"
ctx eval --ckpt "$out/smoke2/epoch1.pt" --n 2 --out "$out/smoke2_dev"
ctx train --batch 2 --n 500 --epochs 4 --out "$out/context500"
ctx eval --ckpt "$out/context500/epoch4.pt" --split edge_dev --out "$out/context500_dev"
"$py" -u priority/priority_compare.py "$out"
"$py" -u edge_residual.py eval --edge "$edge" --ckpt "$out/expand500/epoch4.pt" --split val --models E2 E3 --out "$out/expand500_val"
ctx eval --ckpt "$out/context500/epoch4.pt" --split val --out "$out/context500_val"
"$py" -u priority/priority_compare.py "$out" --val
echo COMPLETE
