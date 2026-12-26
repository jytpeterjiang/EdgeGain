#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=4
p=.venv/bin/python
out="${1:-runs/pilot42}"
edge="${2:-runs/heads/native_2_ep4.pt}"
if [[ -e "$out" ]]; then echo "Choose a new output directory"; exit 1; fi
if [[ ! -f "$edge" ]]; then
    echo "Missing $edge. Run .venv/bin/python train_heads.py --workers 8 --out runs/heads or supply the checkpoint as argument 2."
    exit 1
fi
mkdir -p "$(dirname "$out")"
exec > >(tee "$out.log") 2>&1
"$p" -u pilot_route.py "$out"
"$p" -u pilot_train.py "$out"
"$p" -u pilot_eval.py "$out" --edge "$edge"
"$p" -u pilot_cases.py "$out"
"$p" pilot_verify.py "$out"
