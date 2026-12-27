#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=4
out=runs/priority42
py=.venv/bin/python
edge=runs/heads/native_2_ep4.pt
old=runs/res42/train100/epoch4.pt
"$py" -u -m priority.diagnose --ckpt "$old" --edge "$edge" --out "$out/diag"
"$py" -u -m priority.verify
for plan in 'repeat100 100 20' 'expand500 500 4'; do
    read -r name n epochs <<< "$plan"
    "$py" -u edge_residual.py train --edge "$edge" --seed 42 --batch 2 --n "$n" --epochs "$epochs" --models E2 E3 --out "$out/$name"
    "$py" -u edge_residual.py eval --edge "$edge" --ckpt "$out/$name/epoch$epochs.pt" --split edge_dev --models E2 E3 --out "$out/${name}_dev"
done
"$py" -u priority/priority_compare.py "$out"
echo COMPLETE
